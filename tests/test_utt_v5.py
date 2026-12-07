"""Unit tests for UTT v5: 51-bin unbiased HL-Gauss V, distillation, Plackett-Luce, Twin-Deal GRPO,
preserved C pass/pin memory, PPO-R-NaD update, checkpoint round-trip, and MCTS compatibility.
"""

from __future__ import annotations

import copy
from pathlib import Path
import numpy as np
import pytest
import torch

from utt_v4.c_backend import TrickRulesV4C, VecUTT4Env, VecUTT4PuctBatch
from utt_v4.rules import HEARTS_V4, OH_HELL_H7_V4, SPADES_2V2_V4
from utt_v4.transformer import ModelEMA, UTT4BackboneConfig, UTT4TransformerP, UTT4TransformerV
from utt_v5.model import (
    HL51_EDGE_BOUND,
    HL51_NUM_BINS,
    HL51_SIGMA,
    UTT5TransformerV,
    distill_v21_to_v51,
    hl_gauss_target_v5,
    load_utt5_ckpt,
    make_gpu_eval_fns_v5,
    save_utt5_ckpt,
)
from utt_v5.train_utt_v5_ptie import (
    collect_twin_ptie_rollout,
    normalize_bid_advantages_by_contract,
    plackett_luce_logprob_torch,
    ptie_all_actions_update,
    sample_plackett_luce_np,
)


def _tiny_cfgs():
    vc = UTT4BackboneConfig(d_model=32, n_heads=4, n_layers=2, ffn_dim=64, dropout=0.0, qk_norm=True)
    pc = UTT4BackboneConfig(d_model=32, n_heads=4, n_layers=2, ffn_dim=64, dropout=0.0, qk_norm=True)
    return vc, pc


def test_hl51_unbiased_extremes():
    """51-bin HL-Gauss on [-1.08, +1.08] with sigma=0.030 must have near-zero bias even at y=+/-1.0."""
    v = UTT5TransformerV(cfg=_tiny_cfgs()[0])
    assert v.n_bins == HL51_NUM_BINS == 51
    assert abs(v.edge_bound - HL51_EDGE_BOUND) < 1e-6
    ys = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]], dtype=torch.float32)
    probs = hl_gauss_target_v5(ys, v.bin_edges, sigma=HL51_SIGMA)
    exp_y = (probs * v.bin_centers).sum(dim=-1)
    max_err = float((exp_y - ys).abs().max().item())
    assert max_err < 0.002, f"Expected near-zero boundary bias at y=+/-1.0, got max_err={max_err:.6f}"


def test_plackett_luce_np_torch_exact_parity():
    """Numpy sequential Plackett-Luce sampler and Torch differentiable log-prob must match to <1e-5."""
    rng = np.random.default_rng(77)
    B = 16
    logits_np = rng.normal(0.0, 1.5, size=(B, 52)).astype(np.float32)
    hm_np = np.zeros((B, 52), dtype=np.uint8)
    chosen_np = np.zeros((B, 4), dtype=np.int64)
    kp_np = np.zeros(B, dtype=np.int64)
    old_lp_np = np.zeros(B, dtype=np.float32)
    temp = 0.75

    for i in range(B):
        cards = rng.choice(52, size=10, replace=False)
        hm_np[i, cards] = 1
        k = int(rng.integers(1, 5))
        chosen, lp = sample_plackett_luce_np(logits_np[i], hm_np[i], k, temp, rng)
        assert len(chosen) == k and len(set(chosen)) == k
        assert all(hm_np[i, c] == 1 for c in chosen)
        chosen_np[i, :k] = chosen
        kp_np[i] = k
        old_lp_np[i] = lp

    logits_t = torch.from_numpy(logits_np).requires_grad_(True)
    lp_t = plackett_luce_logprob_torch(
        logits_t,
        torch.from_numpy(hm_np > 0),
        torch.from_numpy(chosen_np),
        torch.from_numpy(kp_np),
        temp,
    )
    diff = float((lp_t.detach().numpy() - old_lp_np).max())
    assert abs(diff) < 1e-5, f"Plackett-Luce mismatch: {diff}"
    lp_t.sum().backward()
    assert logits_t.grad is not None and torch.isfinite(logits_t.grad).all()


def test_distill_v21_to_v51_accuracy():
    """Analytical 21-bin -> 51-bin transfer must preserve E[V] tightly across arbitrary states."""
    vc, _ = _tiny_cfgs()
    torch.manual_seed(42)
    v21 = UTT4TransformerV(vc, n_bins=21).eval()
    v51, stats = distill_v21_to_v51(v21, torch.device("cpu"))
    assert v51.n_bins == 51
    assert stats["rmse"] < 0.025, f"Analytical transfer RMSE too high: {stats}"

    # Verify backbone weights copied identically
    for (k1, p1), (k2, p2) in zip(v21.backbone.state_dict().items(), v51.backbone.state_dict().items()):
        assert k1 == k2 and torch.equal(p1, p2)


def test_pass_memory_and_bid_patching_preserved():
    """Copying post-pass C UTT4State bytes & patching TrickRulesV4C.bids must preserve pass/pin masks."""
    env = VecUTT4Env(1)
    env.reset_random(HEARTS_V4, seed=123)
    # Run passing in separate ep, copy bytes back
    ep = VecUTT4Env(1)
    ep._buf[:] = env._buf[:]
    while True:
        masks, _, phases, _, _, _ = ep.get_meta()
        if phases[0] == 0:
            break
        leg = np.flatnonzero(masks[0])
        ep.step(np.array([int(leg[0])], dtype=np.int32))
    env._buf[:] = ep._buf[:]

    o0 = env.get_obs(0, 0)
    assert o0.phase == 0
    assert bin(int(o0.passed_mask)).count("1") == 3
    assert bin(int(o0.received_mask)).count("1") == 3
    assert int(o0.pinned_mask) == int(o0.passed_mask)

    # Patch bids via TrickRulesV4C.from_buffer and confirm pass masks remain untouched
    rc = TrickRulesV4C.from_buffer(env._buf, 0)
    for s in range(4):
        rc.bids[s] = s + 1
    o0_after = env.get_obs(0, 0)
    assert [int(o0_after.rules.bids[s]) for s in range(4)] == [1, 2, 3, 4]
    assert int(o0_after.passed_mask) == int(o0.passed_mask)
    assert int(o0_after.received_mask) == int(o0.received_mask)
    assert int(o0_after.pinned_mask) == int(o0.pinned_mask)


def test_twin_rollout_and_all_actions_ptie_step():
    """End-to-end test of All-Actions PTIE rollout + joint Play/Pass/Bid/V update."""
    vc, pc = _tiny_cfgs()
    dev = torch.device("cpu")
    torch.manual_seed(7)
    v_net = UTT5TransformerV(vc).to(dev)
    p_net = UTT4TransformerP(pc).to(dev)
    v_ema = ModelEMA(v_net, decay=0.99)
    p_ema = ModelEMA(p_net, decay=0.99)
    p_reg = copy.deepcopy(p_net).to(dev).eval()
    p_hist = [copy.deepcopy(p_net).to(dev).eval()]

    opt_v = torch.optim.AdamW(v_net.parameters(), lr=1e-3)
    opt_p = torch.optim.AdamW(p_net.parameters(), lr=1e-3)
    rng = np.random.default_rng(1234)

    data = collect_twin_ptie_rollout(
        64, p_net, p_hist, v_ema.ema, dev, rng,
        batch_hands=32, hist_prob=0.25, play_temp=0.75, pass_temp=0.75, bid_temp=0.75,
    )
    assert data["n_hands"] == 64
    assert data["n_p"] > 0 and data["n_v"] > 0 and data["n_children"] > data["n_p"]
    assert data["p_qall"].shape == (data["n_p"], 52)
    assert np.isfinite(data["p_qall"]).all()
    # Non-legal card slots in p_qall must be 0.0
    assert float(np.abs(data["p_qall"][data["p_pm"] == 0]).max()) == 0.0
    assert data["n_pass"] > 0 and (data["n_pass"] % 2 == 0)
    assert data["n_bid"] > 0 and (data["n_bid"] % 2 == 0)
    assert abs(float(data["pa_adv"].mean())) < 1e-6
    assert abs(float(data["bi_adv"].mean())) < 1e-6

    stats = ptie_all_actions_update(
        p_net, p_ema, p_reg, opt_p, v_net, v_ema, opt_v, data, dev, rng,
        bs=64, aux_bs=32, play_epochs=1, v_epochs=1,
    )
    for k, val in stats.items():
        assert np.isfinite(val), f"Non-finite stat {k}={val}"


def test_per_contract_bid_advantage_normalization():
    """CONTRACT_EXACT and CONTRACT_MIN must each normalize to unit std independently."""
    raw = np.array([1.0, -1.0, 2.0, -2.0, 0.1, -0.1, 0.2, -0.2], dtype=np.float32)
    is_exact = np.array([False, False, False, False, True, True, True, True], dtype=bool)
    normed = normalize_bid_advantages_by_contract(raw, is_exact)
    assert abs(float(normed[is_exact].std()) - 1.0) < 1e-4
    assert abs(float(normed[~is_exact].std()) - 1.0) < 1e-4
    assert abs(float(normed[is_exact].mean())) < 1e-5
    assert abs(float(normed[~is_exact].mean())) < 1e-5


def test_ckpt_roundtrip_and_mcts_compat(tmp_path: Path):
    """UTT v5 checkpoints must round-trip cleanly AND plug directly into VecUTT4PuctBatch."""
    vc, pc = _tiny_cfgs()
    v_net = UTT5TransformerV(vc).eval()
    p_net = UTT4TransformerP(pc).eval()
    v_ema = ModelEMA(v_net, decay=0.99)
    p_ema = ModelEMA(p_net, decay=0.99)
    p_reg = copy.deepcopy(p_net).eval()

    ckpt_path = tmp_path / "utt_v5_test.pt"
    save_utt5_ckpt(ckpt_path, v_net, p_net, v_ema=v_ema, p_ema=p_ema, p_reg=p_reg, extra={"total_hands": 4096})
    v2, p2, meta = load_utt5_ckpt(ckpt_path, device="cpu", use_ema=True)
    assert isinstance(v2, UTT5TransformerV)
    assert v2.n_bins == 51
    assert meta["total_hands"] == 4096

    eval_v, eval_p, _, _ = make_gpu_eval_fns_v5(v2, p2, torch.device("cpu"), use_amp=False)
    env = VecUTT4Env(2)
    env.reset_random([SPADES_2V2_V4, OH_HELL_H7_V4], seed=55)
    masks, players, _, _, _, _ = env.get_meta()
    obs_list = [env.get_obs(0, int(players[0])), env.get_obs(1, int(players[1]))]
    puct = VecUTT4PuctBatch(2, max_iters=16)
    try:
        actions, pis = puct.search(obs_list, eval_v, eval_p, iters=16, dirichlet_eps=0.1, seed=11)
    finally:
        puct.close()
    assert actions.shape == (2,)
    assert masks[0, int(actions[0])] == 1 and masks[1, int(actions[1])] == 1
    assert pis.shape == (2, 52) and np.allclose(pis.sum(axis=-1), 1.0, atol=1e-4)


def test_bidding_with_forced_opening_card_encodes_correct_seat():
    """Regression test: contract game + forced_opening_card >= 0 must encode b_seat (seat 0), never another seat."""
    from dataclasses import replace
    r_forced = replace(OH_HELL_H7_V4, forced_opening_card=0).normalized()
    env = VecUTT4Env(1)
    # Give card 0 (2C) explicitly to seat 2 (NOT seat 0!)
    deals = [[list(range(1, 8)), list(range(8, 15)), [0] + list(range(15, 21)), list(range(21, 28))]]
    # Clearing forced_opening_card=-1 (as train_utt_v5_ptie.py does in e_tmp) must force current_player == 0
    env.reset_from_hands([replace(r_forced, forced_opening_card=-1).normalized()], deals, starters=[0])
    _, players, _, _, _, _ = env.get_meta()
    assert int(players[0]) == 0
    # Whereas keeping forced_opening_card=0 would have flipped current_player to seat 2!
    env.reset_from_hands([r_forced], deals, starters=[0])
    _, players_raw, _, _, _, _ = env.get_meta()
    assert int(players_raw[0]) == 2


def test_bid_rollout_encodes_all_relative_trick0_leaders():
    """Verify BidHead rollout features populate all 4 relative Trick-0 leader slots pg[:, 59:63]."""
    vc, pc = _tiny_cfgs()
    dev = torch.device("cpu")
    v_net = UTT5TransformerV(vc).to(dev)
    p_net = UTT4TransformerP(pc).to(dev)
    rng = np.random.default_rng(2026)
    data = collect_twin_ptie_rollout(
        96, p_net, [copy.deepcopy(p_net)], v_net, dev, rng,
        batch_hands=48, hist_prob=0.25,
    )
    assert data["n_bid"] > 0
    leader_oh = data["bi_pg"][:, 59:63].astype(np.float32)
    assert np.allclose(leader_oh.sum(axis=-1), 1.0)
    # Must NOT be stuck at [1, 0, 0, 0] — non-leader seats (rel 1, 2, 3) must appear!
    assert (leader_oh[:, 1:].sum() > 0), "All bidding samples wrongly had cp_rel==0!"
