"""Phase 2 GPU-Batched Trainer for Universal Zero-Shot Trick-Taking Card-Transformer (UTT v2).

Designed for Colab Pro (L4 / A100 / T4) and local Apple Silicon (MPS) smoke tests:
  - Round 0: Multi-core CPU rollout bootstrap (`c_utt_generate_data`, `allow_teams=True`)
  - Rounds 1..R: Continuous-refill `VecUTTSelfPlayPool` (B=512 concurrent C trees feeding
    batched GPU bf16/fp16 inference for V & P, with dynamic Q-scale PUCT + Max^n@9!)
  - Compact float16 replay window (`--window 4`) so 80k+ hands fit comfortably in RAM.
  - Crash-proof checkpointing after every round + seamless `--resume`.
  - Strictly read-only Zero-Shot Probes logged after every round (NEVER trained on!):
      1. Standard Hearts (120 L6-v3 hands via `utt/probe_hearts_readonly.npz`)
      2. 2v2 Spades      (120 MCTS hands  via `utt/probe_spades2v2_readonly.npz`)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utt.build_probes import replay_probe_tensors
from utt.c_backend import VecUTTSelfPlayPool, c_utt_generate_data
from utt.rules import HEARTS_RULES, SPADES_RULES, sample_training_rules
from utt.transformer import (
    UTTTransformerConfig,
    UTTTransformerP,
    UTTTransformerV,
    count_parameters,
    make_gpu_eval_fns,
    save_utt_transformer_ckpt,
)


def _r0_cpu_worker(args):
    n_hands, allow_teams, full_it, fast_it, full_p, c_puct, dir_eps, pw, eg_trick, seed = args
    rng = np.random.default_rng(seed)
    rules_list = [sample_training_rules(rng, allow_teams=allow_teams) for _ in range(n_hands)]
    return c_utt_generate_data(
        rules_list,
        full_iters=full_it,
        fast_iters=fast_it,
        full_prob=full_p,
        wv=None,
        wp=None,
        c_puct=c_puct,
        dirichlet_eps=dir_eps,
        pass_worlds=pw,
        endgame_trick=eg_trick,
        seed=seed ^ 0x517CC1B727220A95,
    )


def gen_r0_cpu_parallel(
    n_hands: int,
    *,
    allow_teams: bool,
    full_iters: int,
    fast_iters: int,
    full_prob: float,
    c_puct: float,
    dir_eps: float,
    eg_trick: int,
    seed: int,
    workers: int,
):
    rng = np.random.default_rng(seed)
    per_w = max(1, n_hands // workers)
    tasks = []
    for i in range(workers):
        nh = per_w if i < workers - 1 else (n_hands - per_w * (workers - 1))
        if nh <= 0:
            continue
        tasks.append((
            nh, allow_teams, full_iters, fast_iters, full_prob,
            c_puct, dir_eps, 4, eg_trick, int(rng.integers(1, 1 << 60)),
        ))

    if workers <= 1 or len(tasks) == 1:
        res = [_r0_cpu_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            res = list(ex.map(_r0_cpu_worker, tasks))

    vc = np.concatenate([r[0].astype(np.float16) for r in res], axis=0)
    vs = np.concatenate([r[1].astype(np.float16) for r in res], axis=0)
    vg = np.concatenate([r[2].astype(np.float16) for r in res], axis=0)
    vy = np.concatenate([r[3] for r in res], axis=0)
    vaux = np.concatenate([r[4] for r in res], axis=0)
    pc = np.concatenate([r[5].astype(np.float16) for r in res if len(r[5]) > 0], axis=0)
    ps = np.concatenate([r[6].astype(np.float16) for r in res if len(r[6]) > 0], axis=0)
    pg = np.concatenate([r[7].astype(np.float16) for r in res if len(r[7]) > 0], axis=0)
    pm = np.concatenate([r[8] for r in res if len(r[8]) > 0], axis=0)
    ppi = np.concatenate([r[9] for r in res if len(r[9]) > 0], axis=0)
    return vc, vs, vg, vy, vaux, pc, ps, pg, pm, ppi


def gen_gpu_round_chunked(
    pool: VecUTTSelfPlayPool,
    n_hands: int,
    chunk_hands: int,
    *,
    allow_teams: bool,
    eval_v_fn,
    eval_p_fn,
    seed: int,
    round_label: str = "",
):
    """Generate `n_hands` via GPU-batched C self-play in memory-safe chunks, storing features in fp16."""
    rng = np.random.default_rng(seed)
    vc_l, vs_l, vg_l, vy_l, vaux_l = [], [], [], [], []
    pc_l, ps_l, pg_l, pm_l, ppi_l = [], [], [], [], []
    tot_v_evals = 0
    tot_p_evals = 0
    tot_steps = 0
    rem = n_hands
    done_hands = 0
    n_chunks = (n_hands + chunk_hands - 1) // chunk_hands
    c_idx = 0

    while rem > 0:
        c_idx += 1
        nh = min(rem, chunk_hands)
        t_c0 = time.perf_counter()
        rules_list = [sample_training_rules(rng, allow_teams=allow_teams) for _ in range(nh)]
        vc, vs, vg, vy, vaux, pc, ps, pg, pm, ppi, st = pool.generate_round(rules_list, eval_v_fn, eval_p_fn)
        t_c = time.perf_counter() - t_c0
        vc_l.append(vc.astype(np.float16))
        vs_l.append(vs.astype(np.float16))
        vg_l.append(vg.astype(np.float16))
        vy_l.append(vy)
        vaux_l.append(vaux)
        if len(pc) > 0:
            pc_l.append(pc.astype(np.float16))
            ps_l.append(ps.astype(np.float16))
            pg_l.append(pg.astype(np.float16))
            pm_l.append(pm)
            ppi_l.append(ppi)
        tot_v_evals += st["v_evals"]
        tot_p_evals += st["p_evals"]
        tot_steps += st["gpu_steps"]
        done_hands += nh
        rem -= nh
        if n_chunks > 1:
            c_evps = (st["v_evals"] + st["p_evals"]) / max(t_c, 1e-6)
            print(
                f"  [{round_label} chunk {c_idx}/{n_chunks}] {done_hands}/{n_hands} hands | "
                f"{t_c:.1f}s ({nh/max(t_c,1e-6):.1f} h/s, {c_evps/1e3:.1f}k ev/s, steps={st['gpu_steps']})",
                flush=True,
            )

    return (
        np.concatenate(vc_l, axis=0),
        np.concatenate(vs_l, axis=0),
        np.concatenate(vg_l, axis=0),
        np.concatenate(vy_l, axis=0),
        np.concatenate(vaux_l, axis=0),
        np.concatenate(pc_l, axis=0),
        np.concatenate(ps_l, axis=0),
        np.concatenate(pg_l, axis=0),
        np.concatenate(pm_l, axis=0),
        np.concatenate(ppi_l, axis=0),
        {"v_evals": tot_v_evals, "p_evals": tot_p_evals, "gpu_steps": tot_steps},
    )


@torch.no_grad()
def evaluate_readonly_probe(
    v_net: nn.Module,
    p_net: nn.Module,
    probe: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, float]:
    v_net.eval()
    p_net.eval()
    bs = 512

    preds_v = []
    for s in range(0, len(probe["vc"]), bs):
        e = min(len(probe["vc"]), s + bs)
        vc = torch.from_numpy(probe["vc"][s:e]).to(device)
        vs = torch.from_numpy(probe["vs"][s:e]).to(device)
        vg = torch.from_numpy(probe["vg"][s:e]).to(device)
        val, _, _ = v_net(vc, vs, vg)
        preds_v.append(val.float().clamp(-1.0, 1.0).cpu().numpy())
    pv = np.concatenate(preds_v, axis=0)
    vy = probe["vy"]
    v_mse = float(np.mean((pv - vy) ** 2))
    v_corr = float(np.corrcoef(pv.ravel(), vy.ravel())[0, 1]) if pv.std() > 1e-8 else 0.0

    ce_sum = 0.0
    hits = 0
    total_p = len(probe["pc"])
    for s in range(0, total_p, bs):
        e = min(total_p, s + bs)
        pc = torch.from_numpy(probe["pc"][s:e]).to(device)
        ps = torch.from_numpy(probe["ps"][s:e]).to(device)
        pg = torch.from_numpy(probe["pg"][s:e]).to(device)
        pm = torch.from_numpy(probe["pm"][s:e] > 0).to(device)
        pa = torch.from_numpy(probe["pa"][s:e]).to(device)
        logits = p_net(pc, ps, pg).float().masked_fill(~pm, -1e9)
        logp = F.log_softmax(logits, dim=-1)
        ce_sum += float(-logp[torch.arange(len(pa), device=device), pa].sum().item())
        hits += int((logits.argmax(dim=-1) == pa).sum().item())

    return {
        "v_mse": v_mse,
        "v_corr": v_corr,
        "p_ce": ce_sum / max(1, total_p),
        "p_top1": hits / max(1, total_p),
    }


def _train_v_epoch_loop(
    v_net: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    vc: np.ndarray,
    vs: np.ndarray,
    vg: np.ndarray,
    vy: np.ndarray,
    vaux: np.ndarray,
    *,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> float:
    n = len(vc)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(256, min(16384, n // 20))
    val_i = perm[:n_val]
    trn_i = perm[n_val:]

    for pg in opt.param_groups:
        pg["lr"] = lr
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * ((len(trn_i) + batch_size - 1) // batch_size)), eta_min=lr * 0.15
    )

    dev_type = device.type
    for ep in range(epochs):
        v_net.train()
        order = trn_i[rng.permutation(len(trn_i))]
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            xb_c = torch.from_numpy(vc[idx]).to(device, dtype=torch.float32, non_blocking=True)
            xb_s = torch.from_numpy(vs[idx]).to(device, dtype=torch.float32, non_blocking=True)
            xb_g = torch.from_numpy(vg[idx]).to(device, dtype=torch.float32, non_blocking=True)
            yb = torch.from_numpy(vy[idx]).to(device, non_blocking=True)
            ab = torch.from_numpy(vaux[idx]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    val, moon_l, tr_p = v_net(xb_c, xb_s, xb_g)
                    loss = (
                        F.mse_loss(val, yb)
                        + 0.15 * F.binary_cross_entropy_with_logits(moon_l, ab[:, :4])
                        + 0.15 * F.mse_loss(tr_p, ab[:, 4:])
                    )
            else:
                val, moon_l, tr_p = v_net(xb_c, xb_s, xb_g)
                loss = (
                    F.mse_loss(val, yb)
                    + 0.15 * F.binary_cross_entropy_with_logits(moon_l, ab[:, :4])
                    + 0.15 * F.mse_loss(tr_p, ab[:, 4:])
                )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(v_net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(v_net.parameters(), 1.0)
                opt.step()
            sched.step()

    v_net.eval()
    mse_sum = 0.0
    with torch.inference_mode():
        for s in range(0, len(val_i), 1024):
            idx = val_i[s : s + 1024]
            xb_c = torch.from_numpy(vc[idx]).to(device, dtype=torch.float32)
            xb_s = torch.from_numpy(vs[idx]).to(device, dtype=torch.float32)
            xb_g = torch.from_numpy(vg[idx]).to(device, dtype=torch.float32)
            yb = torch.from_numpy(vy[idx]).to(device)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    val, _, _ = v_net(xb_c, xb_s, xb_g)
            else:
                val, _, _ = v_net(xb_c, xb_s, xb_g)
            mse_sum += float(((val.float().clamp(-1.0, 1.0) - yb) ** 2).mean(dim=1).sum().item())
    return mse_sum / max(1, len(val_i))


def _train_p_epoch_loop(
    p_net: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    pc: np.ndarray,
    ps: np.ndarray,
    pg: np.ndarray,
    pm: np.ndarray,
    ppi: np.ndarray,
    *,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[float, float]:
    n = len(pc)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(256, min(16384, n // 20))
    val_i = perm[:n_val]
    trn_i = perm[n_val:]

    for pg_opt in opt.param_groups:
        pg_opt["lr"] = lr
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * ((len(trn_i) + batch_size - 1) // batch_size)), eta_min=lr * 0.15
    )

    dev_type = device.type
    for ep in range(epochs):
        p_net.train()
        order = trn_i[rng.permutation(len(trn_i))]
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            xb_c = torch.from_numpy(pc[idx]).to(device, dtype=torch.float32, non_blocking=True)
            xb_s = torch.from_numpy(ps[idx]).to(device, dtype=torch.float32, non_blocking=True)
            xb_g = torch.from_numpy(pg[idx]).to(device, dtype=torch.float32, non_blocking=True)
            mb = torch.from_numpy(pm[idx] > 0).to(device, non_blocking=True)
            pib = torch.from_numpy(ppi[idx]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    logits = p_net(xb_c, xb_s, xb_g)
                logits_f = logits.float().masked_fill(~mb, -1e9)
            else:
                logits_f = p_net(xb_c, xb_s, xb_g).masked_fill(~mb, -1e9)
            logp = F.log_softmax(logits_f, dim=-1)
            loss = -(pib * logp).sum(dim=-1).mean()

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(p_net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(p_net.parameters(), 1.0)
                opt.step()
            sched.step()

    p_net.eval()
    ce_sum = 0.0
    hits = 0
    with torch.inference_mode():
        for s in range(0, len(val_i), 1024):
            idx = val_i[s : s + 1024]
            xb_c = torch.from_numpy(pc[idx]).to(device, dtype=torch.float32)
            xb_s = torch.from_numpy(ps[idx]).to(device, dtype=torch.float32)
            xb_g = torch.from_numpy(pg[idx]).to(device, dtype=torch.float32)
            mb = torch.from_numpy(pm[idx] > 0).to(device)
            pib = torch.from_numpy(ppi[idx]).to(device)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    logits = p_net(xb_c, xb_s, xb_g)
                logits_f = logits.float().masked_fill(~mb, -1e9)
            else:
                logits_f = p_net(xb_c, xb_s, xb_g).masked_fill(~mb, -1e9)
            logp = F.log_softmax(logits_f, dim=-1)
            ce_sum += float(-(pib * logp).sum(dim=-1).sum().item())
            hits += int((logits_f.argmax(dim=-1) == pib.argmax(dim=-1)).sum().item())
    return ce_sum / max(1, len(val_i)), hits / max(1, len(val_i))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 GPU-Batched UTT Card-Transformer Trainer")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--allow-teams", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--ffn-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--batch-envs", type=int, default=512)
    parser.add_argument("--r0-hands", type=int, default=24000)
    parser.add_argument("--hands", type=int, default=10000)
    parser.add_argument("--gen-chunk", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--window", type=int, default=6)
    parser.add_argument("--full-iters", type=int, default=140)
    parser.add_argument("--fast-iters", type=int, default=28)
    parser.add_argument("--full-prob", type=float, default=0.25)
    parser.add_argument("--c-puct", type=float, default=1.25)
    parser.add_argument("--fpu", type=float, default=0.08)
    parser.add_argument("--dir-eps", type=float, default=0.20)
    parser.add_argument("--pass-cands", type=int, default=24)
    parser.add_argument("--endgame-trick", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epochs-v", type=int, default=2)
    parser.add_argument("--epochs-p", type=int, default=2)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--save-dir", type=str, default="models/utt_v2")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=9001)
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    use_amp_train = device.type == "cuda"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_scaler = amp_dtype == torch.float16
        gpu_name = torch.cuda.get_device_name(0)
    else:
        amp_dtype = torch.float32
        use_scaler = False
        gpu_name = device.type

    workers = args.workers if args.workers > 0 else min(12, os.cpu_count() or 1)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_path = save_dir / "utt_v2_latest.pt"
    log_path = save_dir / "train_log.jsonl"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = UTTTransformerConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        ffn_dim=args.ffn_dim,
        dropout=args.dropout,
    )
    v_net = UTTTransformerV(cfg).to(device)
    p_net = UTTTransformerP(cfg).to(device)
    opt_v = torch.optim.AdamW(v_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    opt_p = torch.optim.AdamW(p_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler_v = torch.amp.GradScaler("cuda") if use_scaler else None
    scaler_p = torch.amp.GradScaler("cuda") if use_scaler else None

    start_round = 0
    history: list[dict[str, Any]] = []

    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        cfg = UTTTransformerConfig(**ckpt["cfg"])
        v_net = UTTTransformerV(cfg).to(device)
        p_net = UTTTransformerP(cfg).to(device)
        v_net.load_state_dict(ckpt["v_state_dict"])
        p_net.load_state_dict(ckpt["p_state_dict"])
        opt_v = torch.optim.AdamW(v_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        opt_p = torch.optim.AdamW(p_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        if "opt_v" in ckpt:
            opt_v.load_state_dict(ckpt["opt_v"])
        if "opt_p" in ckpt:
            opt_p.load_state_dict(ckpt["opt_p"])
        start_round = int(ckpt.get("round", -1)) + 1
        history = list(ckpt.get("history", []))
        print(f"Resumed from {latest_path} -> starting at Round {start_round:02d}/{args.rounds:02d}", flush=True)

    print(
        f"UTT Phase 2 GPU Trainer | device={device} ({gpu_name}) | amp={amp_dtype if use_amp_train else 'fp32'} | "
        f"allow_teams={args.allow_teams} | batch_envs={args.batch_envs} | "
        f"params: V={count_parameters(v_net):,}, P={count_parameters(p_net):,}",
        flush=True,
    )

    if args.compile and device.type == "cuda":
        print("Compiling V & P Card-Transformers with torch.compile(dynamic=True)...", flush=True)
        v_run = torch.compile(v_net, dynamic=True)
        p_run = torch.compile(p_net, dynamic=True)
    else:
        v_run = v_net
        p_run = p_net

    # Load strictly read-only Zero-Shot Probes (~15 KB transcripts replayed in ~0.2s!)
    hearts_probe_p = ROOT_DIR / "utt" / "probe_hearts_readonly.npz"
    spades_probe_p = ROOT_DIR / "utt" / "probe_spades2v2_readonly.npz"
    hearts_probe = replay_probe_tensors(hearts_probe_p, HEARTS_RULES, has_pass=True) if hearts_probe_p.exists() else None
    spades_probe = replay_probe_tensors(spades_probe_p, SPADES_RULES, has_pass=False) if spades_probe_p.exists() else None
    if hearts_probe is not None:
        print(f"Read-only Zero-Shot Hearts probe ready: V={len(hearts_probe['vc'])}, P={len(hearts_probe['pc'])}", flush=True)
    if spades_probe is not None:
        print(f"Read-only Zero-Shot 2v2 Spades probe ready: V={len(spades_probe['vc'])}, P={len(spades_probe['pc'])}", flush=True)

    if start_round == 0:
        hp0 = evaluate_readonly_probe(v_run, p_run, hearts_probe, device) if hearts_probe else {}
        sp0 = evaluate_readonly_probe(v_run, p_run, spades_probe, device) if spades_probe else {}
        print(
            f"[Init]  ZS-HEARTS: V_mse={hp0.get('v_mse', 0):.4f} P_ce={hp0.get('p_ce', 0):.3f} top1={hp0.get('p_top1', 0)*100:.1f}% | "
            f"ZS-SPADES2v2: V_mse={sp0.get('v_mse', 0):.4f} R={sp0.get('v_corr', 0):+.3f} top1={sp0.get('p_top1', 0)*100:.1f}%",
            flush=True,
        )

    v_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=args.window)
    p_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=args.window)

    sp_pool = VecUTTSelfPlayPool(
        batch_size=args.batch_envs,
        full_iters=args.full_iters,
        fast_iters=args.fast_iters,
        full_prob=args.full_prob,
        c_puct=args.c_puct,
        fpu_reduction=args.fpu,
        dirichlet_eps=args.dir_eps,
        pass_cands=args.pass_cands,
        endgame_trick=args.endgame_trick,
        seed=args.seed + 101,
    )

    t_all = time.perf_counter()
    try:
        for rd in range(start_round, args.rounds + 1):
            t_gen0 = time.perf_counter()
            if rd == 0:
                vc, vs, vg, vy, vaux, pc, ps, pg, pm, ppi = gen_r0_cpu_parallel(
                    args.r0_hands,
                    allow_teams=args.allow_teams,
                    full_iters=min(120, args.full_iters),
                    fast_iters=min(24, args.fast_iters),
                    full_prob=args.full_prob,
                    c_puct=args.c_puct,
                    dir_eps=args.dir_eps,
                    eg_trick=args.endgame_trick,
                    seed=args.seed + rd * 1009,
                    workers=workers,
                )
                gen_hands = args.r0_hands
                gen_stats = {"v_evals": 0, "p_evals": 0, "gpu_steps": 0}
            else:
                v_run.eval()
                p_run.eval()
                eval_v_fn, eval_p_fn = make_gpu_eval_fns(
                    v_run, p_run, device, use_amp=(device.type in ("cuda", "mps"))
                )
                vc, vs, vg, vy, vaux, pc, ps, pg, pm, ppi, gen_stats = gen_gpu_round_chunked(
                    sp_pool,
                    args.hands,
                    args.gen_chunk,
                    allow_teams=args.allow_teams,
                    eval_v_fn=eval_v_fn,
                    eval_p_fn=eval_p_fn,
                    seed=args.seed + rd * 1009,
                    round_label=f"R{rd:02d}",
                )
                gen_hands = args.hands
            t_gen = time.perf_counter() - t_gen0

            v_buf.append((vc, vs, vg, vy, vaux))
            p_buf.append((pc, ps, pg, pm, ppi))

            all_vc = np.concatenate([x[0] for x in v_buf], axis=0)
            all_vs = np.concatenate([x[1] for x in v_buf], axis=0)
            all_vg = np.concatenate([x[2] for x in v_buf], axis=0)
            all_vy = np.concatenate([x[3] for x in v_buf], axis=0)
            all_vaux = np.concatenate([x[4] for x in v_buf], axis=0)

            all_pc = np.concatenate([x[0] for x in p_buf], axis=0)
            all_ps = np.concatenate([x[1] for x in p_buf], axis=0)
            all_pg = np.concatenate([x[2] for x in p_buf], axis=0)
            all_pm = np.concatenate([x[3] for x in p_buf], axis=0)
            all_ppi = np.concatenate([x[4] for x in p_buf], axis=0)

            # Gentle LR decay across rounds
            round_lr = args.lr * (0.45 + 0.55 * max(0.0, 1.0 - rd / max(1, args.rounds)))

            t_trn0 = time.perf_counter()
            v_val_mse = _train_v_epoch_loop(
                v_run, opt_v, scaler_v, all_vc, all_vs, all_vg, all_vy, all_vaux,
                device=device, use_amp=use_amp_train, amp_dtype=amp_dtype,
                epochs=args.epochs_v, batch_size=args.batch_size, lr=round_lr, seed=args.seed + rd * 31,
            )
            p_val_ce, p_val_top1 = _train_p_epoch_loop(
                p_run, opt_p, scaler_p, all_pc, all_ps, all_pg, all_pm, all_ppi,
                device=device, use_amp=use_amp_train, amp_dtype=amp_dtype,
                epochs=args.epochs_p, batch_size=args.batch_size, lr=round_lr, seed=args.seed + rd * 37,
            )
            t_trn = time.perf_counter() - t_trn0

            hp = evaluate_readonly_probe(v_run, p_run, hearts_probe, device) if hearts_probe else {}
            sp = evaluate_readonly_probe(v_run, p_run, spades_probe, device) if spades_probe else {}

            hps = gen_hands / max(t_gen, 1e-6)
            evps = (gen_stats["v_evals"] + gen_stats["p_evals"]) / max(t_gen, 1e-6)
            row = {
                "round": rd,
                "gen_s": round(t_gen, 1),
                "train_s": round(t_trn, 1),
                "hands_per_s": round(hps, 1),
                "evals_per_s": round(evps, 0),
                "train_v_rows": int(len(all_vc)),
                "train_v_mse": round(v_val_mse, 5),
                "train_p_rows": int(len(all_pc)),
                "train_p_ce": round(p_val_ce, 4),
                "train_p_top1": round(p_val_top1, 4),
                "zs_hearts": {k: round(v, 5) for k, v in hp.items()},
                "zs_spades2v2": {k: round(v, 5) for k, v in sp.items()},
            }
            history.append(row)

            extra = {
                "round": rd,
                "allow_teams": args.allow_teams,
                "history": history,
                "opt_v": opt_v.state_dict(),
                "opt_p": opt_p.state_dict(),
            }
            save_utt_transformer_ckpt(save_dir / f"utt_v2_r{rd:02d}.pt", v_net, p_net, extra=extra)
            save_utt_transformer_ckpt(latest_path, v_net, p_net, extra=extra)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            print(
                f"[R{rd:02d}/{args.rounds:02d}] gen={t_gen:.1f}s ({hps:.1f} h/s, {evps/1e3:.1f}k ev/s) train={t_trn:.1f}s | "
                f"Trn: V_mse={v_val_mse:.4f} P_ce={p_val_ce:.3f} top1={p_val_top1*100:.1f}% | "
                f"ZS-HEARTS: V_mse={hp.get('v_mse', 0):.4f} P_ce={hp.get('p_ce', 0):.3f} top1={hp.get('p_top1', 0)*100:.1f}% | "
                f"ZS-SP2v2: R={sp.get('v_corr', 0):+.3f} top1={sp.get('p_top1', 0)*100:.1f}%",
                flush=True,
            )
    finally:
        sp_pool.close()

    print(f"UTT Phase 2 complete in {(time.perf_counter() - t_all) / 60.0:.2f} min -> {latest_path}", flush=True)


if __name__ == "__main__":
    main()
