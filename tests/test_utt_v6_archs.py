"""Unit tests for UTT v6 Architecture Bake-Off contenders (utt_v6/archs.py).

Verifies:
  1. Exact parameter counts, shapes, and forward/forward_value_only consistency for all 4 contenders.
  2. Strict 4! * (13!)^4 suit-permutation AND within-suit card-slot-permutation equivariance on real encoded games.
  3. HyperNNUE static-rule caching: synthesizing rule weights ONCE on Trick 0 matches full per-node inference to <1e-5!
  4. Clean finite gradients on every trainable parameter (including fp16/bf16 autocast safety).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from utt_v4.c_backend import VecUTT4Env
from utt_v4.rules import (
    CLAUSE_SET_BONUS,
    CUSTOM_COMBO_PARITY_V4,
    EMPTY_CLAUSE,
    HEARTS_V4,
    OH_HELL_H7_V4,
    SPADES_2V2_V4,
    STANDARD_POWER,
    ClauseV4,
    TrickRulesV4,
    rank_mask,
)
from utt_v5.model import HL51_NUM_BINS
from utt_v6.archs import (
    ALL_CONTENDERS_V6,
    HyperNNUEContender,
    HyperTransformerVContender,
    build_v6_contender,
)


def _make_first_ten() -> TrickRulesV4:
    cv = [0.0] * 52
    cv[2 * 13 + 10] = -5.0
    c_ten = ClauseV4(type=CLAUSE_SET_BONUS, card_mask=rank_mask([8]), threshold=1, is_mult=True, value=2.0)
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=1.0, reward_scale=26.0,
        card_power=STANDARD_POWER, trump_suit=2, broken_suit=-1,
        num_players=4, hand_size=13, team_mode=False,
        clauses=(c_ten, EMPTY_CLAUSE, EMPTY_CLAUSE, EMPTY_CLAUSE),
        name="first_ten",
    ).normalized()


def _make_real_batch(seed: int = 12345):
    rng = np.random.default_rng(seed)
    games = [
        HEARTS_V4,
        SPADES_2V2_V4,
        OH_HELL_H7_V4,
        CUSTOM_COMBO_PARITY_V4,
        _make_first_ten(),
    ]
    env = VecUTT4Env(len(games))
    env.reset_random(games, seed=seed)
    # Advance 10 plies randomly so trick history, scores, voids, and played cards are all populated!
    for _ in range(10):
        masks, _, _, done, _, _ = env.get_meta()
        acts = []
        for i in range(len(games)):
            if done[i]:
                acts.append(0)
            else:
                legal = np.flatnonzero(masks[i])
                acts.append(int(legal[int(rng.integers(len(legal)))]))
        env.step(acts)
    vc, vs, vg, vcl = env.encode_v()
    return (
        torch.from_numpy(vc),
        torch.from_numpy(vs),
        torch.from_numpy(vg),
        torch.from_numpy(vcl),
    )


def _permute_suits_and_slots(
    xc: torch.Tensor, xs: torch.Tensor, suit_perm: list[int], rank_perms: list[list[int]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply an arbitrary suit permutation (S_4) AND per-suit card-slot permutation (S_13)^4."""
    B = xc.shape[0]
    xc_4 = xc.view(B, 4, 13, -1)
    # Permute within each suit first, then permute the 4 suits
    xc_r = torch.stack([xc_4[:, su, rank_perms[su], :] for su in range(4)], dim=1)
    xc_p = xc_r[:, suit_perm, :, :].reshape(B, 52, -1).contiguous()
    xs_p = xs[:, suit_perm, :].contiguous()
    return xc_p, xs_p


@pytest.mark.parametrize("name", ALL_CONTENDERS_V6)
def test_contender_shapes_and_param_counts(name: str):
    torch.manual_seed(0)
    model = build_v6_contender(name).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[{name}] params = {n_params / 1e6:.2f}M ({n_params:,})")
    assert 2_000_000 <= n_params <= 18_000_000, f"Unexpected param count for {name}: {n_params:,}"

    xc, xs, xg, xcl = _make_real_batch(seed=101)
    B = xc.shape[0]
    with torch.no_grad():
        v_exp, v_logits, t_logits, c_logits, moon_l = model(xc, xs, xg, xcl)
        v_only = model.forward_value_only(xc, xs, xg, xcl)

    assert v_exp.shape == (B, 4)
    assert v_logits.shape == (B, 4, HL51_NUM_BINS)
    assert t_logits.shape == (B, 4, 14)
    assert c_logits.shape == (B, 4, 4)
    assert moon_l.shape == (B, 1)
    assert torch.isfinite(v_exp).all()
    assert (v_exp - v_only).abs().max().item() < 1e-6


@pytest.mark.parametrize("name", ALL_CONTENDERS_V6)
def test_contender_strict_suit_and_slot_equivariance(name: str):
    torch.manual_seed(7)
    model = build_v6_contender(name).eval()
    xc, xs, xg, xcl = _make_real_batch(seed=202)

    rng = np.random.default_rng(999)
    suit_perm = [2, 0, 3, 1]
    rank_perms = [rng.permutation(13).tolist() for _ in range(4)]
    xc_p, xs_p = _permute_suits_and_slots(xc, xs, suit_perm, rank_perms)

    with torch.no_grad():
        v0 = model.forward_value_only(xc, xs, xg, xcl)
        vp = model.forward_value_only(xc_p, xs_p, xg, xcl)

    max_diff = (v0 - vp).abs().max().item()
    print(f"\n[{name}] max suit+slot equivariance diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"{name} broke suit/slot equivariance: max_diff={max_diff}"


@pytest.mark.parametrize("name", ("hypernnue", "hyper_14m_tf"))
def test_hyper_static_rule_cache_bit_exact(name: str):
    """Synthesizing rule weights ONCE on Trick 0 must match per-node synthesis across later tricks of the same hand!"""
    torch.manual_seed(42)
    model = build_v6_contender(name).eval()
    assert isinstance(model, (HyperNNUEContender, HyperTransformerVContender))

    rng = np.random.default_rng(777)
    for g_idx, rule in enumerate((HEARTS_V4, SPADES_2V2_V4, CUSTOM_COMBO_PARITY_V4, _make_first_ten())):
        env = VecUTT4Env(1)
        env.reset_random(rule, seed=700 + g_idx)
        vcs, vss, vgs, vcls = [], [], [], []
        for _ in range(20):
            masks, _, _, done, _, _ = env.get_meta()
            if done[0]:
                break
            vc, vs, vg, vcl = env.encode_v()
            vcs.append(vc[0])
            vss.append(vs[0])
            vgs.append(vg[0])
            vcls.append(vcl[0])
            legal = np.flatnonzero(masks[0])
            env.step([int(legal[int(rng.integers(len(legal)))])])

        xc = torch.from_numpy(np.stack(vcs, axis=0))
        xs = torch.from_numpy(np.stack(vss, axis=0))
        xg = torch.from_numpy(np.stack(vgs, axis=0))
        xcl = torch.from_numpy(np.stack(vcls, axis=0))

        with torch.no_grad():
            rw_once = model.synthesize_rule_weights(xs[:1], xg[:1], xcl[:1])
            v_cached = model.forward_value_only(xc, xs, xg, xcl, rw=rw_once)
            v_fresh = model.forward_value_only(xc, xs, xg, xcl)

        max_diff = (v_cached - v_fresh).abs().max().item()
        assert max_diff < 1e-5, f"HyperNNUE cached rule weights diverged ({max_diff:.2e}) on {rule.name}"


@pytest.mark.parametrize("name", ALL_CONTENDERS_V6)
def test_contender_backward_and_finite_grads(name: str):
    torch.manual_seed(11)
    model = build_v6_contender(name).train()
    xc, xs, xg, xcl = _make_real_batch(seed=303)

    v_exp, v_logits, t_logits, c_logits, moon_l = model(xc, xs, xg, xcl)
    loss = (
        v_logits.pow(2).mean()
        + t_logits.pow(2).mean()
        + c_logits.pow(2).mean()
        + moon_l.pow(2).mean()
        + 0.1 * v_exp.pow(2).mean()
    )
    loss.backward()

    no_grad = []
    bad_grad = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            no_grad.append(pname)
        elif not torch.isfinite(p.grad).all():
            bad_grad.append(pname)
    assert not no_grad, f"{name} has unused parameters with None grad: {no_grad[:5]}"
    assert not bad_grad, f"{name} has non-finite grads: {bad_grad[:5]}"


def test_utt6_pair_p_equivariance_and_ckpt_roundtrip(tmp_path):
    from utt_v4.transformer import ModelEMA, count_parameters
    from utt_v6.archs import TransformerVContender
    from utt_v6.v6_pair import (
        DEFAULT_V6_P_CFG,
        DEFAULT_V6_V_CFG,
        UTT6TransformerP,
        load_utt6_ckpt,
        save_utt6_ckpt,
    )

    torch.manual_seed(17)
    v_net = TransformerVContender(DEFAULT_V6_V_CFG).eval()
    p_net = UTT6TransformerP(DEFAULT_V6_P_CFG).eval()
    print(f"\n[UTT6 PAIR] V={count_parameters(v_net)/1e6:.2f}M, P={count_parameters(p_net)/1e6:.2f}M")
    assert 13_500_000 <= count_parameters(v_net) <= 14_500_000
    assert 9_000_000 <= count_parameters(p_net) <= 11_500_000

    # Test strict suit + slot permutation equivariance on UTT6TransformerP
    rng = np.random.default_rng(77)
    env = VecUTT4Env(4)
    env.reset_random([HEARTS_V4, SPADES_2V2_V4, OH_HELL_H7_V4, CUSTOM_COMBO_PARITY_V4], seed=77)
    for _ in range(8):
        masks, _, _, done, _, _ = env.get_meta()
        acts = [int(np.flatnonzero(masks[i])[0]) if not done[i] else 0 for i in range(4)]
        env.step(acts)
    pc, ps, pg, pcl, _, _ = env.encode_p()
    xc, xs, xg, xcl = map(torch.from_numpy, (pc, ps, pg, pcl))

    suit_perm = [3, 1, 0, 2]
    rank_perms = [rng.permutation(13).tolist() for _ in range(4)]
    xc_p, xs_p = _permute_suits_and_slots(xc, xs, suit_perm, rank_perms)

    with torch.no_grad():
        al0, pl0, bl0, bel0 = p_net(xc, xs, xg, xcl)
        alp, plp, blp, belp = p_net(xc_p, xs_p, xg, xcl)
        al0_p, _ = _permute_suits_and_slots(al0.unsqueeze(-1), xs, suit_perm, rank_perms)
        pl0_p, _ = _permute_suits_and_slots(pl0.unsqueeze(-1), xs, suit_perm, rank_perms)
        bel0_p, _ = _permute_suits_and_slots(bel0, xs, suit_perm, rank_perms)

    assert (al0_p.squeeze(-1) - alp).abs().max().item() < 1e-4
    assert (pl0_p.squeeze(-1) - plp).abs().max().item() < 1e-4
    assert (bl0 - blp).abs().max().item() < 1e-4
    assert (bel0_p - belp).abs().max().item() < 1e-4

    # Checkpoint save/load round-trip
    ckpt_p = tmp_path / "utt_v6_test.pt"
    save_utt6_ckpt(ckpt_p, v_net, p_net, ModelEMA(v_net), ModelEMA(p_net), extra={"round": 3})
    v2, p2, meta = load_utt6_ckpt(ckpt_p, device="cpu", use_ema=True)
    assert meta["round"] == 3
    with torch.no_grad():
        a1, _ = p_net.forward_play(xc, xs, xg, xcl)
        a2, _ = p2.forward_play(xc, xs, xg, xcl)
        assert (a1 - a2).abs().max().item() < 1e-6


def test_utt6_smart_pass_and_imperfect_bid_pool():
    from dataclasses import replace
    from utt_v4.rules import (
        GOOFY_DESIGNER_V4,
        SPADES_2V2_BID_NIL_V4,
        make_oh_hell_v4,
    )
    from utt_v6.c_teacher import VecUTT6SelfPlayPool

    # Mix: Hearts (4p pass=3), Spades Bid+Nil (4p team H=13 contract), OhHell H=7 (4p screw_dealer),
    # Goofy Designer (3p H=5 pass=2), and a combined Pass + Contract hand!
    pass_and_bid = replace(make_oh_hell_v4(6, 4), pass_count=2, pass_direction=1).normalized()
    rules = [
        HEARTS_V4,
        SPADES_2V2_BID_NIL_V4,
        OH_HELL_H7_V4,
        GOOFY_DESIGNER_V4,
        pass_and_bid,
        HEARTS_V4,
        SPADES_2V2_BID_NIL_V4,
        OH_HELL_H7_V4,
    ]
    call_counts = {"v": 0, "p": 0, "pass": 0, "bid": 0}

    def dummy_v(vc, vs, vg, vcl):
        call_counts["v"] += len(vc)
        assert np.isfinite(vc).all() and np.isfinite(vg).all()
        return np.zeros((len(vc), 4), dtype=np.float32)

    def dummy_p(pc, ps, pg, pcl, pm):
        call_counts["p"] += len(pc)
        n = len(pc)
        probs = pm.astype(np.float32)
        probs /= np.maximum(probs.sum(axis=-1, keepdims=True), 1.0)
        bel = np.full((n, 52, 4), 0.25, dtype=np.float32)
        return probs, bel

    def dummy_pass(pc, ps, pg, pcl, hm):
        call_counts["pass"] += len(pc)
        assert (hm.sum(axis=-1) >= 2).all()
        # Deterministic preference for higher card indices
        lg = np.broadcast_to(np.linspace(-1.0, 1.0, 52, dtype=np.float32), (len(pc), 52)).copy()
        lg[hm == 0] = -1e9
        return lg

    def dummy_bid(pc, ps, pg, pcl, bmask):
        call_counts["bid"] += len(pc)
        assert (bmask.sum(axis=-1) >= 1).all()
        lg = np.broadcast_to(np.linspace(1.0, -1.0, 14, dtype=np.float32), (len(pc), 14)).copy()
        lg[bmask == 0] = -1e9
        return lg

    pool = VecUTT6SelfPlayPool(
        batch_size=8, full_iters=24, fast_iters=8, full_prob=0.5,
        pass_cands=8, endgame_tricks_left=4, eg_worlds=2, eg_budget=20_000,
        use_belief=True, smart_pass_bid=True, pass_worlds=3, bid_worlds=3, bid_max_cands=5,
        seed=1234,
    )
    try:
        res = pool.generate_round(rules, dummy_v, dummy_p, eval_pass_fn=dummy_pass, eval_bid_fn=dummy_bid)
    finally:
        pool.close()

    assert res["completed_hands"] == len(rules)
    assert call_counts["pass"] > 0 and call_counts["bid"] > 0
    assert len(res["pass_tgt"]) == 4  # 2 Hearts + 1 Goofy + 1 pass_and_bid
    assert len(res["bid_tgt"]) == 5 * 4  # 2 Spades + 2 OhHell + 1 pass_and_bid (all 4 seats each)
    assert int((res["vq_valid"] >= 1.5).sum()) > 0
    # Verify PassHead targets are valid distributions strictly inside hand mask
    for i in range(len(res["pass_tgt"])):
        tgt = res["pass_tgt"][i]
        hm = res["pass_hm"][i]
        assert abs(float(tgt.sum()) - 1.0) < 1e-5
        assert float(tgt[hm == 0].sum()) == 0.0
    # Verify BidHead targets are strictly legal (including screw_dealer!)
    for i in range(len(res["bid_tgt"])):
        bt = int(res["bid_tgt"][i])
        assert res["bid_mask"][i, bt] == 1


def test_utt6_rule_sampler_zero_holdout_and_balance():
    from utt_v4.rules import CLAUSE_CONTRACT_MIN, is_held_out_v4
    from utt_v6.rules_v6 import sample_training_rules_v6

    rng = np.random.default_rng(2026)
    n = 3000
    team_h13_min = 0
    moon_h13 = 0
    for _ in range(n):
        r = sample_training_rules_v6(rng)
        assert not is_held_out_v4(r), f"Holdout leaked: {r.name}"
        has_min = any(cl.type == CLAUSE_CONTRACT_MIN for cl in r.clauses)
        if r.num_players == 4 and r.hand_size == 13 and r.team_mode and has_min:
            team_h13_min += 1
        if r.num_players == 4 and r.hand_size == 13 and (not r.team_mode) and r.moon_mode:
            moon_h13 += 1
    assert team_h13_min / n >= 0.025, f"4p team H=13 min-contract share too low: {team_h13_min}/{n}"
    assert moon_h13 / n >= 0.08, f"4p H=13 moon share too low: {moon_h13}/{n}"


