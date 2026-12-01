"""Phase 1 PoC Trainer for Universal Trick-Taking (UTT) DeepSets V + P.

Trains ONE suit- & rank-power-equivariant neural network across thousands of
procedurally sampled non-Hearts trick-taking games (strictly holding out
Standard Hearts, Omnibus Hearts, Spades, and Whist via `is_held_out_rule()`).

Includes a strictly read-only Zero-Shot Hearts Probe (`torch.no_grad()`, zero
gradients ever touch Hearts!) so we can watch zero-shot generalization on unseen
Standard Hearts evolve after every round.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from hearts_ai.agents import NNUEPV3Agent
from hearts_ai.engine import HeartsEngine
from utt.c_backend import VecUTTEnv, c_utt_generate_data
from utt.models import UTTPolicyNet, UTTValueNet, save_utt_checkpoint
from utt.rules import HEARTS_RULES, TrickRules, is_held_out_rule, sample_training_rules


class UTTVAuxHead(nn.Module):
    """Training-only aux head on UTTValueNet's 64-dim trunk (moon + tricks_won)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc_moon = nn.Linear(64, 4)
        self.fc_tricks = nn.Linear(64, 4)

    def forward(self, h2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.fc_moon(h2), self.fc_tricks(h2)


def _utt_gen_worker(args):
    (
        n_hands,
        allow_teams,
        full_it,
        fast_it,
        full_p,
        wv,
        wp,
        c_puct,
        dir_eps,
        pw,
        eg_trick,
        seed,
    ) = args
    rng = np.random.default_rng(seed)
    rules_list = [sample_training_rules(rng, allow_teams=allow_teams) for _ in range(n_hands)]
    for r in rules_list:
        assert not is_held_out_rule(r), f"Holdout leak detected: {r.name}"
    return c_utt_generate_data(
        rules_list,
        full_iters=full_it,
        fast_iters=fast_it,
        full_prob=full_p,
        wv=wv,
        wp=wp,
        c_puct=c_puct,
        dirichlet_eps=dir_eps,
        pass_worlds=pw,
        endgame_trick=eg_trick,
        seed=seed ^ 0x517CC1B727220A95,
    )


def gen_utt_parallel(
    n_hands: int,
    *,
    allow_teams: bool,
    full_iters: int,
    fast_iters: int,
    full_prob: float,
    wv: np.ndarray | None,
    wp: np.ndarray | None,
    c_puct: float,
    dir_eps: float,
    pass_worlds: int,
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
            nh,
            allow_teams,
            full_iters,
            fast_iters,
            full_prob,
            wv,
            wp,
            c_puct,
            dir_eps,
            pass_worlds,
            eg_trick,
            int(rng.integers(1, 1 << 60)),
        ))

    if workers <= 1 or len(tasks) == 1:
        res = [_utt_gen_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_utt_gen_worker, tasks))

    vc = np.concatenate([r[0] for r in res], axis=0)
    vs = np.concatenate([r[1] for r in res], axis=0)
    vg = np.concatenate([r[2] for r in res], axis=0)
    vy = np.concatenate([r[3] for r in res], axis=0)
    vaux = np.concatenate([r[4] for r in res], axis=0)
    pc = np.concatenate([r[5] for r in res if len(r[5]) > 0], axis=0)
    ps = np.concatenate([r[6] for r in res if len(r[6]) > 0], axis=0)
    pg = np.concatenate([r[7] for r in res if len(r[7]) > 0], axis=0)
    pm = np.concatenate([r[8] for r in res if len(r[8]) > 0], axis=0)
    ppi = np.concatenate([r[9] for r in res if len(r[9]) > 0], axis=0)
    return vc, vs, vg, vy, vaux, pc, ps, pg, pm, ppi


def build_readonly_hearts_probe(n_hands: int = 120, seed: int = 7777) -> dict[str, np.ndarray]:
    """Generate a fixed, strictly read-only Standard Hearts eval probe using L6-v3(N=250).

    NEVER used for training or early stopping — purely an x-ray monitor of zero-shot transfer.
    """
    ckpt = torch.load(ROOT_DIR / "models" / "l6_v3.pt", map_location="cpu", weights_only=False)
    agents = [
        NNUEPV3Agent(ckpt["v_bytes"], ckpt["p_bytes"], ckpt["pass_flat"], num_iterations=200, pass_worlds=16)
        for _ in range(4)
    ]
    rng = random.Random(seed)
    env = VecUTTEnv(1)

    vc_l, vs_l, vg_l, vy_l = [], [], [], []
    pc_l, ps_l, pg_l, pm_l, pa_l = [], [], [], [], []

    for h in range(n_hands):
        pd = h & 3
        st = HeartsEngine.reset(rng=rng, pass_direction=pd)
        rules = HEARTS_RULES.with_pass_dir(pd)
        env.reset_from_hands(rules, [st.hands], starters=[0])

        h_vc, h_vs, h_vg, h_vref = [], [], [], []
        while not st.done:
            p = st.current_player
            legal = HeartsEngine.legal_cards(st)
            lm = [False] * 52
            for c in legal:
                lm[c] = True
            mv = agents[p].act(HeartsEngine.observe(st, p), lm, rng)

            if st.phase == "play":
                if len(legal) > 1:
                    pc1, ps1, pg1, pm1 = env.encode_p()
                    pc_l.append(pc1[0])
                    ps_l.append(ps1[0])
                    pg_l.append(pg1[0])
                    pm_l.append(pm1[0])
                    pa_l.append(mv)
                if st.trick_index % 2 == 0 and len(st.current_trick) == 0:
                    vc1, vs1, vg1 = env.encode_v()
                    h_vc.append(vc1[0])
                    h_vs.append(vs1[0])
                    h_vg.append(vg1[0])
                    h_vref.append(p)

            HeartsEngine.step(st, mv)
            env.step([mv])

        final_rew = [-sc / 26.0 for sc in st.scores]
        for vc1, vs1, vg1, ref in zip(h_vc, h_vs, h_vg, h_vref):
            vc_l.append(vc1)
            vs_l.append(vs1)
            vg_l.append(vg1)
            vy_l.append([final_rew[(ref + off) & 3] for off in range(4)])

    return {
        "vc": np.asarray(vc_l, dtype=np.float32),
        "vs": np.asarray(vs_l, dtype=np.float32),
        "vg": np.asarray(vg_l, dtype=np.float32),
        "vy": np.asarray(vy_l, dtype=np.float32),
        "pc": np.asarray(pc_l, dtype=np.float32),
        "ps": np.asarray(ps_l, dtype=np.float32),
        "pg": np.asarray(pg_l, dtype=np.float32),
        "pm": np.asarray(pm_l, dtype=np.uint8),
        "pa": np.asarray(pa_l, dtype=np.int64),
    }


@torch.no_grad()
def eval_hearts_probe(
    v_net: UTTValueNet, p_net: UTTPolicyNet, probe: dict[str, np.ndarray], device: torch.device
) -> tuple[float, float, float]:
    v_net.to(device).eval()
    p_net.to(device).eval()
    vc = torch.from_numpy(probe["vc"]).to(device)
    vs = torch.from_numpy(probe["vs"]).to(device)
    vg = torch.from_numpy(probe["vg"]).to(device)
    vy = torch.from_numpy(probe["vy"]).to(device)
    v_pred = v_net(vc, vs, vg).clamp(-1.0, 1.0)
    v_mse = float(F.mse_loss(v_pred, vy).item())

    pc = torch.from_numpy(probe["pc"]).to(device)
    ps = torch.from_numpy(probe["ps"]).to(device)
    pg = torch.from_numpy(probe["pg"]).to(device)
    pm = torch.from_numpy(probe["pm"].astype(np.bool_)).to(device)
    pa = torch.from_numpy(probe["pa"]).to(device)

    ce_sum = 0.0
    top1_sum = 0.0
    cnt = 0
    for s in range(0, len(pa), 2048):
        logits = p_net(pc[s : s + 2048], ps[s : s + 2048], pg[s : s + 2048]).masked_fill(~pm[s : s + 2048], -1e9)
        ta = pa[s : s + 2048]
        bs = ta.shape[0]
        ce_sum += float(F.cross_entropy(logits, ta, reduction="sum").item())
        top1_sum += float((logits.argmax(dim=-1) == ta).float().sum().item())
        cnt += bs
    v_net.cpu()
    p_net.cpu()
    return v_mse, ce_sum / cnt, top1_sum / cnt


def fit_utt_v(
    v_net: UTTValueNet,
    v_aux_head: UTTVAuxHead,
    vc: np.ndarray,
    vs: np.ndarray,
    vg: np.ndarray,
    vy: np.ndarray,
    vaux: np.ndarray,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> float:
    v_net.to(device).train()
    v_aux_head.to(device).train()
    rng = np.random.default_rng(seed)
    n = len(vy)
    perm_all = rng.permutation(n)
    n_val = min(max(2000, n // 25), 25000)
    val_i, tr_i = perm_all[:n_val], perm_all[n_val:]

    vc_tr = torch.from_numpy(vc[tr_i])
    vs_tr = torch.from_numpy(vs[tr_i])
    vg_tr = torch.from_numpy(vg[tr_i])
    vy_tr = torch.from_numpy(vy[tr_i])
    va_tr = torch.from_numpy(vaux[tr_i])

    params = list(v_net.parameters()) + list(v_aux_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    n_tr = len(tr_i)
    for _ in range(epochs):
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            bc = vc_tr[idx].to(device, non_blocking=True)
            bs = vs_tr[idx].to(device, non_blocking=True)
            bg = vg_tr[idx].to(device, non_blocking=True)
            by = vy_tr[idx].to(device, non_blocking=True)
            ba = va_tr[idx].to(device, non_blocking=True)

            h2 = v_net.trunk(bc, bs, bg)
            pred = v_net.head_val(h2)
            m_lg, tr_pr = v_aux_head(h2)
            loss = (
                F.mse_loss(pred, by)
                + 0.05 * F.binary_cross_entropy_with_logits(m_lg, ba[:, :4])
                + 0.05 * F.mse_loss(tr_pr, ba[:, 4:])
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

    v_net.eval()
    with torch.no_grad():
        val_sum = 0.0
        cnt = 0
        for s in range(0, len(val_i), 4096):
            idx = val_i[s : s + 4096]
            bc = torch.from_numpy(vc[idx]).to(device)
            bs = torch.from_numpy(vs[idx]).to(device)
            bg = torch.from_numpy(vg[idx]).to(device)
            by = torch.from_numpy(vy[idx]).to(device)
            pr = v_net(bc, bs, bg).clamp(-1.0, 1.0)
            val_sum += float(F.mse_loss(pr, by).item()) * len(idx)
            cnt += len(idx)
    v_net.cpu()
    v_aux_head.cpu()
    return val_sum / cnt


def fit_utt_p(
    p_net: UTTPolicyNet,
    pc: np.ndarray,
    ps: np.ndarray,
    pg: np.ndarray,
    pm: np.ndarray,
    ppi: np.ndarray,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[float, float]:
    p_net.to(device).train()
    rng = np.random.default_rng(seed)
    n = len(pm)
    perm_all = rng.permutation(n)
    n_val = min(max(1500, n // 25), 20000)
    val_i, tr_i = perm_all[:n_val], perm_all[n_val:]

    pc_tr = torch.from_numpy(pc[tr_i])
    ps_tr = torch.from_numpy(ps[tr_i])
    pg_tr = torch.from_numpy(pg[tr_i])
    pm_tr = torch.from_numpy(pm[tr_i].astype(np.bool_))
    ppi_tr = torch.from_numpy(ppi[tr_i])

    opt = torch.optim.AdamW(p_net.parameters(), lr=lr, weight_decay=2e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    n_tr = len(tr_i)
    for _ in range(epochs):
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            bc = pc_tr[idx].to(device, non_blocking=True)
            bs = ps_tr[idx].to(device, non_blocking=True)
            bg = pg_tr[idx].to(device, non_blocking=True)
            bm = pm_tr[idx].to(device, non_blocking=True)
            bpi = ppi_tr[idx].to(device, non_blocking=True)

            logits = p_net(bc, bs, bg).masked_fill(~bm, -1e9)
            log_p = F.log_softmax(logits, dim=-1)
            loss = -(bpi * log_p.clamp(min=-30.0)).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(p_net.parameters(), 5.0)
            opt.step()
        sched.step()

    p_net.eval()
    with torch.no_grad():
        ce_sum = 0.0
        top1_sum = 0.0
        cnt = 0
        for s in range(0, len(val_i), 4096):
            idx = val_i[s : s + 4096]
            bc = torch.from_numpy(pc[idx]).to(device)
            bs = torch.from_numpy(ps[idx]).to(device)
            bg = torch.from_numpy(pg[idx]).to(device)
            bm = torch.from_numpy(pm[idx].astype(np.bool_)).to(device)
            bpi = torch.from_numpy(ppi[idx]).to(device)
            logits = p_net(bc, bs, bg).masked_fill(~bm, -1e9)
            log_p = F.log_softmax(logits, dim=-1)
            ce_sum += float((-(bpi * log_p.clamp(min=-30.0)).sum(dim=-1)).sum().item())
            top1_sum += float((logits.argmax(dim=-1) == bpi.argmax(dim=-1)).float().sum().item())
            cnt += len(idx)
    p_net.cpu()
    return ce_sum / cnt, top1_sum / cnt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Universal Trick-Taking (UTT) Phase 1 PoC")
    parser.add_argument("--r0-hands", type=int, default=12000, help="Round 0 rollout bootstrap hands")
    parser.add_argument("--hands", type=int, default=5000, help="Self-play hands per RL round")
    parser.add_argument("--rounds", type=int, default=6, help="Number of RL rounds after R0")
    parser.add_argument("--full-iters", type=int, default=200)
    parser.add_argument("--fast-iters", type=int, default=40)
    parser.add_argument("--full-prob", type=float, default=0.25)
    parser.add_argument("--allow-teams", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=str, default="models/utt_v1.pt")
    parser.add_argument("--probe-hands", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7001)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(
        f"UTT Phase 1 PoC Trainer | device={device} | workers={args.workers} | allow_teams={args.allow_teams}",
        flush=True,
    )

    t_all = time.perf_counter()
    print(f"Building strictly read-only Zero-Shot Hearts probe ({args.probe_hands} L6-v3 hands)...", flush=True)
    probe = build_readonly_hearts_probe(n_hands=args.probe_hands, seed=7777)
    print(
        f"  Probe ready: V={len(probe['vy']):,}, P={len(probe['pa']):,} (NEVER trained on!)",
        flush=True,
    )

    v_net = UTTValueNet()
    p_net = UTTPolicyNet()
    v_aux = UTTVAuxHead()

    hv0, hpce0, htop0 = eval_hearts_probe(v_net, p_net, probe, device)
    print(f"[Init]  ZERO-SHOT HEARTS: V_mse={hv0:.4f} P_ce={hpce0:.3f} top1_vs_v3={htop0*100:.1f}%", flush=True)

    v_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=4)
    p_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=4)

    for rnd in range(0, args.rounds + 1):
        t0 = time.perf_counter()
        if rnd == 0:
            n_h = args.r0_hands
            fi, fa, fp = 48, 16, 0.30
            wv_now, wp_now = None, None
            pw = 0
        else:
            n_h = args.hands
            fi, fa, fp = args.full_iters, args.fast_iters, args.full_prob
            wv_now = v_net.export_flat_weights()
            wp_now = p_net.export_flat_weights()
            pw = 10

        vc, vs, vg, vy, va, pc, ps, pg, pm, ppi = gen_utt_parallel(
            n_h,
            allow_teams=args.allow_teams,
            full_iters=fi,
            fast_iters=fa,
            full_prob=fp,
            wv=wv_now,
            wp=wp_now,
            c_puct=1.25,
            dir_eps=0.20,
            pass_worlds=pw,
            eg_trick=9,
            seed=args.seed + rnd * 1009,
            workers=args.workers,
        )
        gen_s = time.perf_counter() - t0

        v_buf.append((vc, vs, vg, vy, va))
        p_buf.append((pc, ps, pg, pm, ppi))

        all_vc = np.concatenate([b[0] for b in v_buf], axis=0)
        all_vs = np.concatenate([b[1] for b in v_buf], axis=0)
        all_vg = np.concatenate([b[2] for b in v_buf], axis=0)
        all_vy = np.concatenate([b[3] for b in v_buf], axis=0)
        all_va = np.concatenate([b[4] for b in v_buf], axis=0)

        all_pc = np.concatenate([b[0] for b in p_buf], axis=0)
        all_ps = np.concatenate([b[1] for b in p_buf], axis=0)
        all_pg = np.concatenate([b[2] for b in p_buf], axis=0)
        all_pm = np.concatenate([b[3] for b in p_buf], axis=0)
        all_ppi = np.concatenate([b[4] for b in p_buf], axis=0)

        t1 = time.perf_counter()
        if rnd == 0:
            lr_now = 2.5e-3
            vep, pep = 10, 10
        else:
            lr_now = 1.2e-3 * (0.88 ** (rnd - 1))
            vep, pep = 6, 6

        v_mse = fit_utt_v(
            v_net, v_aux, all_vc, all_vs, all_vg, all_vy, all_va,
            device=device, epochs=vep, batch_size=2048, lr=lr_now, seed=args.seed + rnd * 17,
        )
        p_ce, p_top1 = fit_utt_p(
            p_net, all_pc, all_ps, all_pg, all_pm, all_ppi,
            device=device, epochs=pep, batch_size=1024, lr=lr_now, seed=args.seed + rnd * 29,
        )
        tr_s = time.perf_counter() - t1

        hv, hpce, htop = eval_hearts_probe(v_net, p_net, probe, device)
        rnd_path = Path(args.out).with_name(f"utt_v1_r{rnd:02d}.pt")
        meta = {
            "round": rnd,
            "allow_teams": args.allow_teams,
            "hearts_probe_v_mse": hv,
            "hearts_probe_p_ce": hpce,
            "hearts_probe_top1_vs_v3": htop,
            "total_sec": time.perf_counter() - t_all,
        }
        save_utt_checkpoint(rnd_path, v_net, p_net, extra=meta)
        save_utt_checkpoint(args.out, v_net, p_net, extra=meta)

        print(
            f"[R{rnd:02d}/{args.rounds:02d}] gen={gen_s:.1f}s train={tr_s:.1f}s | "
            f"Train(non-Hearts): V={len(all_vy):,} mse={v_mse:.4f} P={len(all_pm):,} ce={p_ce:.3f} top1={p_top1*100:.1f}% | "
            f"ZERO-SHOT HEARTS: V_mse={hv:.4f} P_ce={hpce:.3f} top1_vs_v3={htop*100:.1f}%",
            flush=True,
        )

    print(f"UTT Phase 1 PoC complete in {(time.perf_counter()-t_all)/60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
