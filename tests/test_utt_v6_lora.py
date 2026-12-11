"""Unit tests for UTT v6.1 LoRA cartridge system, merge parity, moon-keep pass candidate, and Hearts H2H."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from utt_v4.c_backend import UTT4_CL_DIM, UTT4_MAX_CLAUSES, UTT4_PC_DIM, UTT4_PG_DIM, UTT4_PS_DIM, UTT4_VC_DIM, UTT4_VG_DIM, UTT4_VS_DIM, VecUTT4Env
from utt_v4.rules import HEARTS_V4, STANDARD_POWER, TrickRulesV4
from utt_v4.transformer import ModelEMA, UTT4BackboneConfig
from utt_v6.archs import TransformerVContender
from utt_v6.c_teacher import VecUTT6SelfPlayPool, solve_exact_state_margin_raw
from utt_v6.lora import (
    LoRALinear,
    inject_lora_v6,
    load_utt6_with_lora,
    save_lora_cartridge,
    sync_lora_to_plain_model,
)
from utt_v6.train_hearts_lora import eval_n0_hearts_vs_base, sample_pure_hearts_rules
from utt_v6.v6_pair import UTT6TransformerP, make_gpu_eval_fns_v6, save_utt6_ckpt


def _tiny_cfg() -> UTT4BackboneConfig:
    return UTT4BackboneConfig(d_model=64, n_heads=4, n_layers=2, dropout=0.0)


def _rand_v_inputs(B: int = 4) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(42)
    return (
        torch.randn(B, 52, UTT4_VC_DIM, generator=g),
        torch.randn(B, 4, UTT4_VS_DIM, generator=g),
        torch.randn(B, UTT4_VG_DIM, generator=g),
        torch.randn(B, UTT4_MAX_CLAUSES, UTT4_CL_DIM, generator=g),
    )


def _rand_p_inputs(B: int = 4) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(43)
    return (
        torch.randn(B, 52, UTT4_PC_DIM, generator=g),
        torch.randn(B, 4, UTT4_PS_DIM, generator=g),
        torch.randn(B, UTT4_PG_DIM, generator=g),
        torch.randn(B, UTT4_MAX_CLAUSES, UTT4_CL_DIM, generator=g),
    )


def test_lora_step0_exact_identity_merge_and_cartridge_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    v_base = TransformerVContender(cfg).eval()
    p_base = UTT6TransformerP(cfg).eval()

    base_ckpt = tmp_path / "base.pt"
    save_utt6_ckpt(base_ckpt, v_base, p_base)

    xv = _rand_v_inputs()
    xp = _rand_p_inputs()
    with torch.no_grad():
        v_ref = v_base(*xv)[0]
        p_ref = p_base(*xp)[0]

    v_lora = copy.deepcopy(v_base)
    p_lora = copy.deepcopy(p_base)
    vs = inject_lora_v6(v_lora, rank=8, alpha=16.0, dropout=0.0)
    ps = inject_lora_v6(p_lora, rank=8, alpha=16.0, dropout=0.0)
    assert vs["replaced"] > 0 and ps["replaced"] > 0
    assert 0 < vs["trainable"] < vs["total"]
    assert 0 < ps["trainable"] < ps["total"]

    # Step 0 must be exact bit-for-bit identity (zero-init lora_B)
    v_lora.eval()
    p_lora.eval()
    with torch.no_grad():
        assert torch.allclose(v_lora(*xv)[0], v_ref, atol=1e-6)
        assert torch.allclose(p_lora(*xp)[0], p_ref, atol=1e-6)

    # Run 2 gradient steps on LoRA + heads ONLY (verify frozen base weights never change!)
    base_w0 = next(
        m.base.weight.detach().clone() for m in v_lora.modules() if isinstance(m, LoRALinear)
    )
    opt_v = torch.optim.AdamW([p for p in v_lora.parameters() if p.requires_grad], lr=5e-3)
    opt_p = torch.optim.AdamW([p for p in p_lora.parameters() if p.requires_grad], lr=5e-3)
    v_ema = ModelEMA(v_lora, decay=0.5)
    p_ema = ModelEMA(p_lora, decay=0.5)
    v_lora.train()
    p_lora.train()
    for _ in range(2):
        opt_v.zero_grad()
        v_lora(*xv)[0].pow(2).mean().backward()
        opt_v.step()
        v_ema.update(v_lora)

        opt_p.zero_grad()
        p_lora(*xp)[0].pow(2).mean().backward()
        opt_p.step()
        p_ema.update(p_lora)

    base_w1 = next(m.base.weight.detach() for m in v_lora.modules() if isinstance(m, LoRALinear))
    assert torch.equal(base_w0, base_w1), "Frozen base weight mutated during LoRA step!"

    # Verify in-place merge parity into plain models
    v_lora.eval()
    p_lora.eval()
    v_plain = TransformerVContender(cfg).eval()
    p_plain = UTT6TransformerP(cfg).eval()
    sync_lora_to_plain_model(v_ema.ema, v_plain)
    sync_lora_to_plain_model(p_ema.ema, p_plain)
    with torch.no_grad():
        assert torch.allclose(v_plain(*xv)[0], v_ema.ema(*xv)[0], atol=1e-5)
        assert torch.allclose(p_plain(*xp)[0], p_ema.ema(*xp)[0], atol=1e-5)

    # Verify tiny cartridge save & load_utt6_with_lora(merge=True) round-trip
    cart_path = tmp_path / "hearts_lora.pt"
    save_lora_cartridge(
        cart_path, v_lora, p_lora, v_ema, p_ema,
        lora_cfg={"rank": 8, "alpha": 16.0, "dropout": 0.0, "unfreeze_heads": True, "unfreeze_rel_bias": True},
        base_ckpt_name="base.pt",
    )
    assert cart_path.stat().st_size < base_ckpt.stat().st_size * 1.5
    v_loaded, p_loaded, meta = load_utt6_with_lora(base_ckpt, cart_path, device="cpu", use_ema=True, merge=True)
    assert meta["format"] == "utt_v6_lora_cartridge"
    assert not any(isinstance(m, LoRALinear) for m in v_loaded.modules())
    assert not any(isinstance(m, LoRALinear) for m in p_loaded.modules())
    with torch.no_grad():
        assert torch.allclose(v_loaded(*xv)[0], v_ema.ema(*xv)[0], atol=1e-5)
        assert torch.allclose(p_loaded(*xp)[0], p_ema.ema(*xp)[0], atol=1e-5)


def test_lora_rank0_full_finetune_toggle() -> None:
    cfg = _tiny_cfg()
    v = TransformerVContender(cfg)
    st = inject_lora_v6(v, rank=0)
    assert st["replaced"] == 0
    assert st["trainable"] == st["total"]
    assert all(p.requires_grad for p in v.parameters())
    assert not any(isinstance(m, LoRALinear) for m in v.modules())


def test_moon_keep_pass_candidate_and_n0_hearts_h2h() -> None:
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    v = TransformerVContender(cfg).eval()
    p = UTT6TransformerP(cfg).eval()

    # 1. Run Hearts through VecUTT6SelfPlayPool with smart_pass_bid=True (exercises C moon-keep pass candidate!)
    ev_fn, ep_fn, epass_fn, ebid_fn = make_gpu_eval_fns_v6(
        v, p, torch.device("cpu"), use_amp=False, return_belief=True, compile_cuda=False
    )
    rng = np.random.default_rng(123)
    rules = [HEARTS_V4.with_pass_dir(1).normalized() for _ in range(4)]
    pool = VecUTT6SelfPlayPool(
        batch_size=4, full_iters=16, fast_iters=8, full_prob=0.5,
        pass_cands=6, endgame_tricks_left=4, eg_worlds=2, eg_budget=15_000,
        use_belief=True, smart_pass_bid=True, pass_worlds=2, bid_worlds=2, bid_max_cands=4,
        seed=777,
    )
    try:
        res = pool.generate_round(rules, ev_fn, ep_fn, eval_pass_fn=epass_fn, eval_bid_fn=ebid_fn, progress_every=0)
    finally:
        pool.close()
    assert len(res["vy"]) > 0
    assert len(res["ppi"]) > 0
    assert len(res["pass_tgt"]) == 4  # 1 smart-evaluated seat per hand (4 hands)!

    # 2. Verify live N=0 duplicate Hearts H2H against itself across ALL 4 pass directions {1,2,3,0}
    #    gives exact 0.000 diff AND exact Hearts penalty conservation (mean == 6.50 + 13.0 * moon_rate)!
    h2h = eval_n0_hearts_vs_base(p, p, torch.device("cpu"), use_amp=False, amp_dtype=torch.float32, num_deals=8, seed=99)
    assert abs(h2h["pen_diff"]) < 1e-6
    assert abs(h2h["cand_pen"] - h2h["base_pen"]) < 1e-6
    total_moons = h2h["cand_moons"] + round(h2h["base_moons_per_seat"] * 3)
    expected_mean = 6.5 + 13.0 * (total_moons / (8 * 4))
    assert abs(h2h["cand_pen"] - expected_mean) < 1e-2, f"Expected {expected_mean}, got {h2h['cand_pen']}"

    # 3. Verify pure Hearts rule sampler produces all 4 pass directions
    rs = sample_pure_hearts_rules(40, np.random.default_rng(5))
    assert {int(r.pass_direction) for r in rs} == {0, 1, 2, 3}


def test_margin_mode_maxn_prefers_moon_over_duck_and_selfplay_margin() -> None:
    """Prove mathematically: on a 2-trick Hearts endgame where Seat 0 can EITHER duck for 0 pts
    (raw=[0, -0.5, 0, -0.5], margin=+0.333) OR shoot the moon (raw=[0, -1, -1, -1], margin=+1.0):
      - RAW mode (margin_mode=False) picks the 2C duck (bit 0 hits raw UB=0.0 immediately!).
      - MARGIN mode (margin_mode=True) strictly picks AC shooting the moon, AND still returns exact raw [0, -1, -1, -1]!
    """
    cv = [0.0] * 52
    cv[39 + 12] = -1.0  # A♥
    cv[39 + 11] = -1.0  # K♥
    rule = TrickRulesV4(
        card_val=tuple(cv), trick_val=0.0, reward_scale=2.0,
        card_power=STANDARD_POWER, trump_suit=-1, broken_suit=-1,
        forced_opening_card=-1, num_players=4, hand_size=2,
        first_trick_no_penalty=False, team_mode=False, moon_mode=True,
        pass_count=0, pass_direction=0, name="mini_hearts_moon_test",
    ).normalized()
    # Suit offsets: C=0, D=13, S=26, H=39; rank 0=2 .. 12=A
    hands = [
        [0 + 0, 0 + 12],       # Seat 0: 2♣, A♣
        [39 + 12, 13 + 12],    # Seat 1: A♥, A♦ (void in clubs!)
        [0 + 2, 39 + 11],      # Seat 2: 4♣, K♥
        [0 + 3, 13 + 1],       # Seat 3: 5♣, 3♦
    ]
    env = VecUTT4Env(1)
    env.reset_from_hands([rule], [hands], starters=[0])

    ptr0 = int(env._ptr)
    v_raw, ok_raw, _ = solve_exact_state_margin_raw(ptr0, margin_mode=False)
    v_mar, ok_mar, _ = solve_exact_state_margin_raw(ptr0, margin_mode=True)
    assert ok_raw and ok_mar
    # RAW mode stops at 2♣ duck (0.0 == 0.0 tie!)
    assert np.allclose(v_raw, np.array([0.0, -0.5, 0.0, -0.5], dtype=np.float32), atol=1e-5), f"v_raw={v_raw}"
    # MARGIN mode strictly prefers A♣ moon shoot (+1.0 > +0.333) AND returns exact raw 4p scores [0, -1, -1, -1]!
    assert np.allclose(v_mar, np.array([0.0, -1.0, -1.0, -1.0], dtype=np.float32), atol=1e-5), f"v_mar={v_mar}"

    # Verify VecUTT6SelfPlayPool runs cleanly with margin_mode=True and keeps V targets strictly in raw [-1, 0]
    cfg = _tiny_cfg()
    v = TransformerVContender(cfg).eval()
    p = UTT6TransformerP(cfg).eval()
    ev_fn, ep_fn, epass_fn, ebid_fn = make_gpu_eval_fns_v6(
        v, p, torch.device("cpu"), use_amp=False, return_belief=True, compile_cuda=False
    )
    pool = VecUTT6SelfPlayPool(
        batch_size=4, full_iters=16, fast_iters=8, full_prob=0.5, c_puct=2.5,
        pass_cands=6, endgame_tricks_left=4, eg_worlds=2, eg_budget=15_000,
        use_belief=True, smart_pass_bid=True, pass_worlds=2, bid_worlds=2, bid_max_cands=4,
        margin_mode=True, seed=999,
    )
    try:
        res = pool.generate_round(
            [HEARTS_V4.with_pass_dir(1).normalized() for _ in range(4)],
            ev_fn, ep_fn, eval_pass_fn=epass_fn, eval_bid_fn=ebid_fn, progress_every=0,
        )
    finally:
        pool.close()
    assert len(res["vy"]) > 0 and len(res["ppi"]) > 0 and len(res["pass_tgt"]) == 4
    # In margin_mode, PUCT Q_root (vq_valid == 1.0) is suppressed so V never mixes margin & raw units!
    assert not np.any((res["vq_valid"] > 0.5) & (res["vq_valid"] < 1.5))
    assert float(res["vy"].min()) >= -1.001 and float(res["vy"].max()) <= 0.001
    ex_mask = res["vq_valid"] >= 1.5
    if ex_mask.any():
        assert float(res["vq"][ex_mask].min()) >= -1.001 and float(res["vq"][ex_mask].max()) <= 0.001

