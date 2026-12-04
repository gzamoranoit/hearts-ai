"""Comprehensive verification suite for Phase 3 (UTT v3)."""

from __future__ import annotations

import random
import numpy as np
import torch

try:
    from hearts_ai.engine import HeartsEngine, pass_direction_for_hand
except ImportError:
    HeartsEngine = None  # type: ignore[assignment]
    pass_direction_for_hand = None  # type: ignore[assignment]
from utt_v3.c_backend import (
    VecUTT3Env,
    VecUTT3PuctBatch,
    VecUTT3SelfPlayPool,
    c_utt3_pimc_maxn_act,
    c_utt3_rollout_puct_act,
    hearts_obs_to_utt3_obs,
    plan_bid_v3_gpu,
    plan_pass_v3_gpu,
)
from utt_v3.rules import (
    ALL_HELDOUT_V3,
    CLAUSE_CONTRACT_EXACT,
    CLAUSE_CONTRACT_MIN,
    CLAUSE_LAST_TRICK,
    CLAUSE_SET_BONUS,
    CLAUSE_TRICK_PARITY,
    CUSTOM_COMBO_PARITY_V3,
    EMPTY_CLAUSE,
    GOOFY_DESIGNER_V3,
    HEARTS_V3,
    OH_HELL_H7_V3,
    SPADES_2V2_BID_NIL_V3,
    ClauseV3,
    TrickRulesV3,
    is_held_out_v3,
    rank_mask,
    sample_training_rules_v3,
)
from utt_v3.transformer import (
    ModelEMA,
    UTT3TransformerP,
    UTT3TransformerV,
    count_parameters,
    load_utt3_ckpt,
    make_gpu_eval_fns_v3,
    save_utt3_ckpt,
)


def test_asymmetric_param_counts():
    v = UTT3TransformerV()
    p = UTT3TransformerP()
    nv, np_ = count_parameters(v), count_parameters(p)
    assert 600_000 < nv < 900_000, f"Unexpected V params: {nv}"
    assert 1_000_000 < np_ < 1_600_000, f"Unexpected P params: {np_}"


def test_exact_suit_and_rank_power_permutation_invariance():
    """Verify exact <1e-5 invariance of V and all 3 P heads under random 4! * (13!)^4 permutations
    with 3 players, H=7 (undealt stub), SET_BONUS, TRICK_PARITY, and CONTRACT_EXACT active!"""
    torch.manual_seed(7)
    v_net = UTT3TransformerV().eval()
    p_net = UTT3TransformerP().eval()

    rng = np.random.default_rng(2026)
    r_base = TrickRulesV3(
        card_val=tuple(float(rng.choice([-2.0, 0.0, 0.0, 0.0, 3.0])) for _ in range(52)),
        trick_val=1.0,
        card_power=tuple(int(x) for _ in range(4) for x in rng.permutation(13)),
        trump_suit=2,
        num_players=3,
        hand_size=7,
        bids=(3, 2, 1, -1),
        clauses=(
            ClauseV3(type=CLAUSE_SET_BONUS, card_mask=rank_mask([8, 11], [0, 2]), threshold=3, is_mult=True, value=2.0),
            ClauseV3(type=CLAUSE_TRICK_PARITY, threshold=1, is_mult=False, value=4.0),
            ClauseV3(type=CLAUSE_CONTRACT_EXACT, value=10.0, per_trick=2.0, penalty_per_off=2.0),
            EMPTY_CLAUSE,
        ),
    ).normalized()

    # Build a random 3p x 7-card deal and play 5 cards
    deck = rng.permutation(52).tolist()
    deal = [sorted(deck[0:7]), sorted(deck[7:14]), sorted(deck[14:21]), []]
    e1 = VecUTT3Env(1)
    e1.reset_from_hands(r_base, [deal], starters=[0])
    moves = []
    for _ in range(5):
        m, _, _, done, _, _ = e1.get_meta()
        assert not done[0]
        mv = int(np.flatnonzero(m[0])[0])
        moves.append(mv)
        e1.step([mv])

    # Apply random 4! suit permutation AND 4 independent 13! within-suit card index permutations!
    s_perm = [int(x) for x in rng.permutation(4)]
    r_perms = [[int(x) for x in rng.permutation(13)] for _ in range(4)]
    card_map = [s_perm[c // 13] * 13 + r_perms[c // 13][c % 13] for c in range(52)]

    cv2 = [0.0] * 52
    cp2 = [0] * 52
    for c in range(52):
        cv2[card_map[c]] = r_base.card_val[c]
        cp2[card_map[c]] = r_base.card_power[c]

    def map_mask(m_int: int) -> int:
        out = 0
        for c in range(52):
            if (m_int >> c) & 1:
                out |= 1 << card_map[c]
        return out

    cl2 = tuple(
        ClauseV3(
            type=cl.type,
            card_mask=map_mask(cl.card_mask) if cl.type == CLAUSE_SET_BONUS else 0,
            threshold=cl.threshold,
            is_mult=cl.is_mult,
            value=cl.value,
            per_trick=cl.per_trick,
            penalty_per_off=cl.penalty_per_off,
            bag_or_nil=cl.bag_or_nil,
            bag_penalty=cl.bag_penalty,
        )
        for cl in r_base.clauses
    )
    r_perm = TrickRulesV3(
        card_val=tuple(cv2),
        trick_val=r_base.trick_val,
        reward_scale=r_base.reward_scale,
        card_power=tuple(cp2),
        trump_suit=s_perm[r_base.trump_suit],
        num_players=3,
        hand_size=7,
        bids=r_base.bids,
        clauses=cl2,  # type: ignore[arg-type]
    ).normalized()

    deal2 = [sorted(card_map[c] for c in h) for h in deal]
    e2 = VecUTT3Env(1)
    e2.reset_from_hands(r_perm, [deal2], starters=[0])
    for mv in moves:
        e2.step([card_map[mv]])

    vc1, vs1, vg1, vcl1 = e1.encode_v()
    vc2, vs2, vg2, vcl2 = e2.encode_v()
    pc1, ps1, pg1, pcl1, pm1, _ = e1.encode_p()
    pc2, ps2, pg2, pcl2, pm2, _ = e2.encode_p()

    with torch.no_grad():
        v1, at1, am1 = v_net(torch.from_numpy(vc1), torch.from_numpy(vs1), torch.from_numpy(vg1), torch.from_numpy(vcl1))
        v2, at2, am2 = v_net(torch.from_numpy(vc2), torch.from_numpy(vs2), torch.from_numpy(vg2), torch.from_numpy(vcl2))
        a1, pa1, b1 = p_net(torch.from_numpy(pc1), torch.from_numpy(ps1), torch.from_numpy(pg1), torch.from_numpy(pcl1))
        a2, pa2, b2 = p_net(torch.from_numpy(pc2), torch.from_numpy(ps2), torch.from_numpy(pg2), torch.from_numpy(pcl2))

    assert (v1 - v2).abs().max().item() < 1e-5
    assert (at1 - at2).abs().max().item() < 1e-5
    assert (am1 - am2).abs().max().item() < 1e-5

    idx_t = torch.tensor(card_map, dtype=torch.long)
    assert (a1[0] - a2[0, idx_t]).abs().max().item() < 1e-5
    assert (pa1[0] - pa2[0, idx_t]).abs().max().item() < 1e-5
    assert (b1[0] - b2[0, idx_t]).abs().max().item() < 1e-5


def test_clauses_combos_multipliers_division_and_contracts():
    """Verify exact C scoring for SET_BONUS (add, x2, /2, x-1), TRICK_PARITY, LAST_TRICK, and Spades NIL."""
    # 2-player, H=2 game where seat 0 wins both tricks containing 10C (8) and 10D (21)
    # Base = 2 tricks * (+2) = +4; SET_BONUS(>=2 Tens, x2) -> +8; TRICK_PARITY(even, +3) -> (4+3)*2 = +14; LAST_TRICK(+1) -> (4+3+1)*2 = +16
    r = TrickRulesV3(
        trick_val=2.0,
        reward_scale=20.0,
        num_players=2,
        hand_size=2,
        clauses=(
            ClauseV3(type=CLAUSE_SET_BONUS, card_mask=rank_mask([8]), threshold=2, is_mult=True, value=2.0),
            ClauseV3(type=CLAUSE_TRICK_PARITY, threshold=0, is_mult=False, value=3.0),
            ClauseV3(type=CLAUSE_LAST_TRICK, is_mult=False, value=1.0),
            EMPTY_CLAUSE,
        ),
    ).normalized()
    # Seat 0 has AC (12) and AD (25); Seat 1 has 10C (8) and 10D (21)
    e = VecUTT3Env(1)
    e.reset_from_hands(r, [[[12, 25], [8, 21], [], []]], starters=[0])
    e.step([12]); e.step([8])   # Trick 0: Seat 0 wins (captures 10C)
    e.step([25]); e.step([21])  # Trick 1: Seat 0 wins (captures 10D + last trick!)
    _, _, _, done, _, rew = e.get_meta()
    assert done[0] == 1
    assert abs(float(rew[0, 0]) - 16.0 / 20.0) < 1e-5
    # Seat 1 won 0 tricks (even! -> +3 additive, no mult) -> 3.0 / 20.0
    assert abs(float(rew[0, 1]) - 3.0 / 20.0) < 1e-5
    # Inactive seats 2 & 3 -> 0.0
    assert float(rew[0, 2]) == 0.0 and float(rew[0, 3]) == 0.0

    # Test division (x0.5) + sign-flip (x-1.0) on negative Hearts-like penalty!
    r_div = TrickRulesV3(
        trick_val=-4.0,
        reward_scale=10.0,
        num_players=2,
        hand_size=2,
        clauses=(
            ClauseV3(type=CLAUSE_SET_BONUS, card_mask=(1 << 8), threshold=1, is_mult=True, value=0.5),
            ClauseV3(type=CLAUSE_LAST_TRICK, is_mult=True, value=-1.0),
            EMPTY_CLAUSE,
            EMPTY_CLAUSE,
        ),
    ).normalized()
    e.reset_from_hands(r_div, [[[12, 25], [8, 21], [], []]], starters=[0])
    e.step([12]); e.step([8])
    e.step([25]); e.step([21])
    _, _, _, done, _, rew = e.get_meta()
    # Seat 0 base = -8, mult = 0.5 * (-1.0) = -0.5 -> +4.0 / 10.0 = +0.4!
    assert abs(float(rew[0, 0]) - 0.4) < 1e-5

    # Test 2v2 Spades WITH NIL (Seat 0 bids NIL=0 and takes 0 tricks -> +100; Partner Seat 2 bids 2 and takes 2 -> +20 -> Team 0+2 = +120!)
    r_sp = TrickRulesV3(
        trick_val=0.0,
        reward_scale=150.0,
        num_players=4,
        hand_size=2,
        team_mode=True,
        bids=(0, 1, 2, 1),
        clauses=(
            ClauseV3(type=CLAUSE_CONTRACT_MIN, value=0.0, per_trick=10.0, penalty_per_off=10.0, bag_or_nil=100.0, bag_penalty=1.0),
            EMPTY_CLAUSE, EMPTY_CLAUSE, EMPTY_CLAUSE,
        ),
    ).normalized()
    # Deal 2 clubs to everyone: Seat 2 has KC(11), AC(12) -> wins both tricks; Seat 0 has 2C(0), 3C(1) -> makes NIL!
    e.reset_from_hands(r_sp, [[[0, 1], [2, 3], [11, 12], [4, 5]]], starters=[0])
    for mv in [0, 2, 11, 4, 12, 5, 1, 3]:
        e.step([mv])
    _, _, _, done, _, rew = e.get_meta()
    assert done[0] == 1
    assert abs(float(rew[0, 0]) - 120.0 / 150.0) < 1e-5
    assert abs(float(rew[0, 2]) - 120.0 / 150.0) < 1e-5
    # Team 1+3 bid 2, won 0 -> -20 / 150.0
    assert abs(float(rew[0, 1]) - (-20.0 / 150.0)) < 1e-5


def test_goofy_3card_hand_pass2_and_hearts_parity():
    """Verify goofy H=3, pass=2 left works cleanly AND Standard Hearts matches HeartsEngine bit-for-bit."""
    r_goofy = TrickRulesV3(
        trick_val=1.0, reward_scale=3.0, num_players=3, hand_size=3, pass_count=2, pass_direction=1
    ).normalized()
    e = VecUTT3Env(1)
    e.reset_random(r_goofy, seed=99)
    steps = 0
    while True:
        m, _, ph, done, _, _ = e.get_meta()
        if done[0]:
            break
        leg = np.flatnonzero(m[0])
        assert len(leg) > 0
        e.step([int(leg[0])])
        steps += 1
    assert steps == 3 * 2 + 3 * 3  # 6 pass picks + 9 card plays!

    # Parity vs HeartsEngine across 10 full passing hands (runs locally when hearts_ai is present)
    if HeartsEngine is None or pass_direction_for_hand is None:
        return
    rng = random.Random(42)
    for di in range(10):
        pd = pass_direction_for_hand(di)
        st = HeartsEngine.reset(rng=random.Random(di), pass_direction=pd, hand_index=di)
        init_hands = [list(h) for h in st.hands]
        e.reset_from_hands(HEARTS_V3.with_pass_dir(pd), [init_hands], starters=[0])
        while not st.done:
            mh = HeartsEngine.legal_actions(st)
            mu, pl, ph, done, _, _ = e.get_meta()
            assert not done[0]
            assert int(pl[0]) == st.current_player
            assert [bool(mu[0, c]) for c in range(52)] == mh
            leg = [c for c, ok in enumerate(mh) if ok]
            mv = rng.choice(leg)
            HeartsEngine.step(st, mv)
            e.step([mv])
        _, _, _, done, moon, rew = e.get_meta()
        assert done[0] == 1
        for p in range(4):
            assert abs(float(rew[0, p]) - (-st.scores[p] / 26.0)) < 1e-5


def test_holdout_leakage_zero():
    for r in ALL_HELDOUT_V3:
        assert is_held_out_v3(r), f"Held-out game not rejected: {r.name}"
    rng = np.random.default_rng(777)
    for _ in range(3000):
        r = sample_training_rules_v3(rng)
        assert not is_held_out_v3(r)


def test_batched_puct_pass_bid_and_selfplay_pool(tmp_path):
    """End-to-end test of BeliefHead + PassHead + V-bidding + SelfPlayPool + EMA checkpoint roundtrip."""
    dev = torch.device("cpu")
    v_net = UTT3TransformerV().eval()
    p_net = UTT3TransformerP().eval()
    v_ema = ModelEMA(v_net, decay=0.99)
    v_ema.update(v_net)
    ev, ep, epass = make_gpu_eval_fns_v3(v_net, p_net, dev, use_amp=False, return_belief=True)

    # 1. Test smart PassHead-guided pass planner on goofy 3p H=5 pass=2
    e = VecUTT3Env(1)
    e.reset_random(GOOFY_DESIGNER_V3, seed=11)
    obs_pass = e.get_obs(0, 0)
    picked = plan_pass_v3_gpu(obs_pass, ev, epass, num_worlds=4, seed=12)
    assert len(picked) == 2 and len(set(picked)) == 2

    # 2. Test zero-shot V-guided bidding on Oh Hell H=7 (with screw_dealer)
    e.reset_random(OH_HELL_H7_V3, seed=13)
    obs_bid = e.get_obs(0, 0)
    b = plan_bid_v3_gpu(obs_bid, ev, num_worlds=4, seed=14)
    assert 0 <= b <= 7

    # 3. Test VecUTT3PuctBatch with exact=True and use_belief=True
    pb = VecUTT3PuctBatch(4, max_iters=16, exact=True, use_belief=True)
    mvs, pis = pb.search([obs_bid], ev, ep, iters=16, endgame_tricks_left=0, seed=15)
    assert 0 <= int(mvs[0]) < 52
    pb.close()

    # 4. Test SelfPlayPool across mixed 2p/3p/4p + contracts + combos + passing -> verifies V, P, Belief, Pass rows!
    rng = np.random.default_rng(55)
    rules_batch = [sample_training_rules_v3(rng) for _ in range(24)]
    pool = VecUTT3SelfPlayPool(
        batch_size=8, full_iters=16, fast_iters=6, full_prob=0.5, pass_cands=8,
        endgame_tricks_left=2, use_belief=True, seed=56,
    )
    out = pool.generate_round(rules_batch, ev, ep)
    pool.close()
    assert out["completed_hands"] == 24
    assert len(out["vc"]) > 50 and len(out["pc"]) > 20 and len(out["pass_pc"]) > 0
    assert out["pbel"].shape == (len(out["pc"]), 52)
    # Verify Belief targets only contain {0, 1, 2, 3, 255}
    uniq = set(np.unique(out["pbel"]).tolist())
    assert uniq.issubset({0, 1, 2, 3, 255})

    # 5. Checkpoint save/load roundtrip with EMA
    ck_path = tmp_path / "test_v3.pt"
    save_utt3_ckpt(ck_path, v_net, p_net, v_ema=v_ema, extra={"round": 0})
    v2, p2, meta = load_utt3_ckpt(ck_path, device="cpu", use_ema=True)
    assert meta["round"] == 0 and count_parameters(v2) == count_parameters(v_net)
