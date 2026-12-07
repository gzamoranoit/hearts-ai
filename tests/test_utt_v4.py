"""Comprehensive unit tests for UTT v4 (C ABI, chrono features, 4!*(13!)^4 invariance, 0% leakage, Q_root, BidHead, PassHead, HL-Gauss)."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utt_v4.c_backend import (
    UTT4_PC_DIM,
    UTT4_VAUX_DIM,
    UTT4_VC_DIM,
    VecUTT4Env,
    VecUTT4PuctBatch,
    VecUTT4SelfPlayPool,
    get_utt4_lib,
    plan_bid_v4_gpu,
    plan_pass_v4_gpu,
)
from utt_v4.rules import (
    ALL_HELDOUT_V4,
    CUSTOM_COMBO_PARITY_V4,
    HEARTS_V4,
    OH_HELL_H7_V4,
    SPADES_2V2_BID_NIL_V4,
    is_held_out_v4,
    sample_training_rules_v4,
)
from utt_v4.transformer import (
    UTT4BackboneConfig,
    UTT4TransformerP,
    UTT4TransformerV,
    hl_gauss_target,
    make_gpu_eval_fns_v4,
)


def test_c_abi_and_chrono_features() -> None:
    lib = get_utt4_lib()
    assert lib.c_utt4_state_sizeof() > 0
    env = VecUTT4Env(2)
    env.reset_random(HEARTS_V4.with_pass_dir(0), seed=42)
    # Step 5 plies (>1 complete trick) and confirm chronological dims populate cleanly!
    for _ in range(5):
        m, _, _, dn, _, _ = env.get_meta()
        acts = [int(np.flatnonzero(m[i])[0]) for i in range(2)]
        env.step(acts)
    vc, _, _, _ = env.encode_v()
    pc, _, _, _, _, _ = env.encode_p()
    assert vc.shape == (2, 52, UTT4_VC_DIM)
    assert pc.shape == (2, 52, UTT4_PC_DIM)
    # At least 5 played cards must have trick_played_frac > 0 and >=1 lead & >=1 trick winner!
    assert (pc[0, :, 28] > 0).sum() == 5
    assert (pc[0, :, 29] > 0.5).sum() >= 2  # at least 2 leads (trick 0 + trick 1)
    assert (pc[0, :, 31] > 0.5).sum() == 1  # exactly 1 completed trick winner
    # Verify obs round-trip preserves chronological features
    obs0 = env.get_obs(0, int(env.get_meta()[1][0]))
    assert sum(1 for c in range(52) if obs0.card_trick_idx[c] > 0) == 5


def test_zero_holdout_leakage_5000() -> None:
    rng = np.random.default_rng(999)
    # All 10 held-out benchmarks MUST be rejected under suit permutations
    for r in ALL_HELDOUT_V4:
        assert is_held_out_v4(r), f"Held-out game not rejected: {r.name}"
        assert is_held_out_v4(r.permute_suits((2, 0, 3, 1))), f"Permuted held-out not rejected: {r.name}"
    # 5,000 sampled training rules MUST have 0.0% leakage
    for _ in range(5000):
        r = sample_training_rules_v4(rng)
        assert not is_held_out_v4(r), f"Leakage detected: {r.name}"


def test_suit_permutation_equivariance_v4() -> None:
    """Verify exact suit-permutation invariance on BOTH UTT4TransformerV (HL-Gauss + Trick + Clause) and UTT4TransformerP (Act + Pass + Bid + Belief)."""
    torch.manual_seed(7)
    v_cfg = UTT4BackboneConfig(d_model=64, n_heads=4, n_layers=2, ffn_dim=128, dropout=0.0)
    p_cfg = UTT4BackboneConfig(d_model=64, n_heads=4, n_layers=2, ffn_dim=128, dropout=0.0)
    v_net = UTT4TransformerV(v_cfg).eval()
    p_net = UTT4TransformerP(p_cfg).eval()

    perm = (2, 3, 0, 1)
    r_a = CUSTOM_COMBO_PARITY_V4.with_pass_dir(0)
    r_b = r_a.permute_suits(perm)

    rng = np.random.default_rng(123)
    deck = rng.permutation(52)
    deal_a = [sorted(int(c) for c in deck[p * 10 : (p + 1) * 10]) for p in range(4)]
    deal_b = [sorted(perm[c // 13] * 13 + (c % 13) for c in h) for h in deal_a]

    ea, eb = VecUTT4Env(1), VecUTT4Env(1)
    ea.reset_from_hands(r_a, [deal_a], starters=[0])
    eb.reset_from_hands(r_b, [deal_b], starters=[0])
    for _ in range(6):
        ma, _, _, _, _, _ = ea.get_meta()
        ca = int(np.flatnonzero(ma[0])[0])
        cb = perm[ca // 13] * 13 + (ca % 13)
        ea.step([ca])
        eb.step([cb])

    vca, vsa, vga, vcla = ea.encode_v()
    vcb, vsb, vgb, vclb = eb.encode_v()
    pca, psa, pga, pcla, _, _ = ea.encode_p()
    pcb, psb, pgb, pclb, _, _ = eb.encode_p()

    with torch.inference_mode():
        va_exp, va_log, ta_log, ca_log, ma_log = v_net(torch.from_numpy(vca), torch.from_numpy(vsa), torch.from_numpy(vga), torch.from_numpy(vcla))
        vb_exp, vb_log, tb_log, cb_log, mb_log = v_net(torch.from_numpy(vcb), torch.from_numpy(vsb), torch.from_numpy(vgb), torch.from_numpy(vclb))
        assert torch.allclose(va_exp, vb_exp, atol=1e-5), f"V exp drift: {(va_exp - vb_exp).abs().max()}"
        assert torch.allclose(ta_log, tb_log, atol=1e-5), f"Trick logits drift: {(ta_log - tb_log).abs().max()}"
        assert torch.allclose(ca_log, cb_log, atol=1e-5), f"Clause logits drift: {(ca_log - cb_log).abs().max()}"

        aa, psa_l, bida, bela = p_net(torch.from_numpy(pca), torch.from_numpy(psa), torch.from_numpy(pga), torch.from_numpy(pcla))
        ab, psb_l, bidb, belb = p_net(torch.from_numpy(pcb), torch.from_numpy(psb), torch.from_numpy(pgb), torch.from_numpy(pclb))
        # Bid logits must be strictly invariant
        assert torch.allclose(bida, bidb, atol=1e-5), f"BidHead drift: {(bida - bidb).abs().max()}"
        # Card logits must permute identically with `perm`
        card_map = torch.tensor([perm[c // 13] * 13 + (c % 13) for c in range(52)], dtype=torch.long)
        assert torch.allclose(aa[:, :], ab[:, card_map], atol=1e-5), "ActionHead equivariance failed!"
        assert torch.allclose(psa_l[:, :], psb_l[:, card_map], atol=1e-5), "PassHead equivariance failed!"
        assert torch.allclose(bela[:, :, :], belb[:, card_map, :], atol=1e-5), "BeliefHead equivariance failed!"


def test_hl_gauss_and_selfplay_qroot_bid_pass() -> None:
    edges = torch.linspace(-1.05, 1.05, 22)
    centers = torch.linspace(-1.0, 1.0, 21)
    y = torch.tensor([[-0.9, -0.25, 0.0, 0.85]])
    probs = hl_gauss_target(y, edges, sigma=0.075)
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(y), atol=1e-5)
    exp = (probs * centers).sum(dim=-1)
    assert (exp - y).abs().max().item() < 0.06

    # Run 24 GPU-like self-play hands (tiny CPU net) verifying Q_root, 26-dim vaux, PassHead, and BidHead outputs!
    dev = torch.device("cpu")
    v_cfg = UTT4BackboneConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, dropout=0.0)
    p_cfg = UTT4BackboneConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, dropout=0.0)
    v_net = UTT4TransformerV(v_cfg).to(dev).eval()
    p_net = UTT4TransformerP(p_cfg).to(dev).eval()
    ev, ep, epass, ebid = make_gpu_eval_fns_v4(v_net, p_net, dev, use_amp=False, return_belief=True)

    rules = [HEARTS_V4, OH_HELL_H7_V4, SPADES_2V2_BID_NIL_V4, CUSTOM_COMBO_PARITY_V4] * 3
    pool = VecUTT4SelfPlayPool(batch_size=12, full_iters=40, fast_iters=16, full_prob=0.5, pass_cands=8, endgame_tricks_left=2, seed=7)
    res = pool.generate_round(rules, ev, ep)
    pool.close()

    assert res["completed_hands"] == 12
    assert res["vaux"].shape[1] == UTT4_VAUX_DIM
    assert res["vq"].shape == res["vy"].shape
    assert float(res["vq_valid"].sum()) > 0, "Expected KataGo Q_root valid flags on full-search plies!"
    assert len(res["pass_pc"]) > 0, "Expected PassHead samples!"
    assert len(res["bid_pc"]) > 0, "Expected BidHead samples!"
    assert (res["bid_tgt"] >= 0).all() and (res["bid_tgt"] <= 13).all()

    # Verify plan_pass_v4_gpu & plan_bid_v4_gpu (with BidHead ON!)
    env = VecUTT4Env(1)
    env.reset_random(HEARTS_V4, seed=11)
    obs_h = env.get_obs(0, 0)
    picked = plan_pass_v4_gpu(obs_h, ev, epass, num_worlds=4, seed=11)
    assert len(picked) == 3 and len(set(picked)) == 3

    env.reset_random(OH_HELL_H7_V4, seed=12)
    obs_o = env.get_obs(0, 0)
    bid = plan_bid_v4_gpu(obs_o, ev, ebid, num_worlds=6, seed=12)
    assert 0 <= bid <= 7

    # Verify VecUTT4PuctBatch search
    env.reset_random(HEARTS_V4.with_pass_dir(0), seed=13)
    m, pl, _, _, _, _ = env.get_meta()
    env.step([int(np.flatnonzero(m[0])[0])])
    m, pl, _, _, _, _ = env.get_meta()
    pb = VecUTT4PuctBatch(1, max_iters=32, exact=False, use_belief=True)
    mvs, pis = pb.search([env.get_obs(0, int(pl[0]))], ev, ep, iters=32, seed=13)
    pb.close()
    assert m[0, int(mvs[0])] == 1


def test_hearts_engine_bridge() -> None:
    try:
        from hearts_ai.engine import HeartsEngine
        from utt_v4.c_backend import hearts_obs_to_utt4_obs
    except ImportError:
        return  # Standalone Colab branch without hearts_ai/
    import random
    st = HeartsEngine.reset(rng=random.Random(42), pass_direction=0)
    for _ in range(5):
        mask = HeartsEngine.legal_actions(st)
        mv = next(c for c, ok in enumerate(mask) if ok)
        HeartsEngine.step(st, mv)
    obs = HeartsEngine.observe(st)
    u = hearts_obs_to_utt4_obs(obs, HEARTS_V4)
    assert sum(1 for c in range(52) if u.card_trick_idx[c] > 0) == 5
    assert sum(1 for c in range(52) if (u.card_flags[c] & 4)) == 1
