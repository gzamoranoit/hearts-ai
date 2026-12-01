"""Step 1 Verification Suite for the Universal Trick-Taking (UTT) C11 Engine.

Verifies:
  1. Bit-for-bit lockstep parity between UTT(HEARTS_RULES) and HeartsEngine over 200 full hands.
  2. Every TrickRules knob: trump, must_trump_if_void, must_overtrump, broken_suit,
     first_trick_no_penalty, 2v2 team_mode, moon_mode (card sweep + Misere trick sweep), pass_count=0/2/3.
  3. Strict suit-permutation-invariant holdout filter (Hearts, Omnibus Hearts, Spades, Whist).
  4. Generalized exact 4-card Max^n endgame solver across both Hearts and Trump/2v2 rules.
  5. Pure-C simulation throughput.
"""

from __future__ import annotations

import random
import time

import numpy as np

from hearts_ai.cards import CLUBS, DIAMONDS, HEARTS, SPADES, make_card
from hearts_ai.engine import HeartsEngine
from utt.c_backend import UTTObsC, VecUTTEnv, c_utt_benchmark_random_hands, c_utt_pimc_maxn_act, rules_to_c
from utt.rules import (
    HEARTS_RULES,
    OMNIBUS_HEARTS_RULES,
    REVERSE_WHIST_RULES,
    SPADES_RULES,
    WHIST_RULES,
    TrickRules,
    is_held_out_rule,
    sample_training_rules,
)


def test_utt_hearts_exact_lockstep_parity_200_hands() -> None:
    """UTT(HEARTS_RULES) must match HeartsEngine bit-for-bit on every ply across 200 hands."""
    rng = random.Random(2026)
    n_hands = 200
    env = VecUTTEnv(1)

    total_plies = 0
    for h in range(n_hands):
        pd = h & 3
        st = HeartsEngine.reset(rng=rng, pass_direction=pd)
        rules = HEARTS_RULES.with_pass_dir(pd)
        env.reset_from_hands(rules, [st.hands], starters=[0])

        while not st.done:
            mask, players, phase, done, moon, _ = env.get_meta()
            dbg = env.get_debug()

            assert int(done[0]) == 0
            assert int(players[0]) == st.current_player
            assert int(phase[0]) == (1 if st.phase == "pass" else 0)
            assert int(dbg["suit_broken"][0]) == (1 if st.hearts_broken else 0)
            assert int(dbg["trick_index"][0]) == st.trick_index
            assert int(dbg["trick_len"][0]) == len(st.current_trick)

            py_legal = sorted(HeartsEngine.legal_cards(st))
            c_legal = np.flatnonzero(mask[0]).tolist()
            assert c_legal == py_legal, (
                f"Hand {h} ply {total_plies} phase={st.phase} tidx={st.trick_index}: "
                f"C legal {c_legal} != Py legal {py_legal}"
            )

            mv = rng.choice(py_legal)
            HeartsEngine.step(st, mv)
            env.step([mv])
            total_plies += 1

        mask, _, _, done, moon, rewards = env.get_meta()
        assert int(done[0]) == 1
        assert int(np.sum(mask[0])) == 0
        py_moon = -1 if st.moon_shooter is None else int(st.moon_shooter)
        assert int(moon[0]) == py_moon
        expected_rew = np.array([-sc / 26.0 for sc in st.scores], dtype=np.float32)
        assert np.allclose(rewards[0], expected_rew, atol=1e-5), (
            f"Hand {h} score mismatch: UTT={rewards[0]} vs Hearts={expected_rew}"
        )

    assert total_plies > 10_000


def test_utt_trump_must_trump_overtrump_and_2v2_teams() -> None:
    """Verify trump trick winning, must_trump_if_void, must_overtrump, and 2v2 team scoring."""
    rules = TrickRules(
        card_val=tuple([0.0] * 52),
        trick_val=1.0,
        trump_suit=SPADES,
        must_trump_if_void=True,
        must_overtrump=True,
        broken_suit=-1,
        team_mode=True,
        moon_mode=False,
        pass_count=0,
        pass_direction=0,
        name="test_trump_2v2",
    ).normalized()

    # Construct a controlled deal where P0 leads Clubs, P1 is void in Clubs and holds 2 Spades,
    # P2 is void in Clubs and holds a higher Spade AND a lower Spade (must overtrump!).
    p0 = [make_card(CLUBS, r) for r in range(13)]
    p1 = [make_card(SPADES, 4), make_card(SPADES, 6)] + [make_card(DIAMONDS, r) for r in range(11)]
    p2 = [make_card(SPADES, 2), make_card(SPADES, 9)] + [make_card(HEARTS, r) for r in range(11)]
    # Give remaining cards to P3
    used = set(p0 + p1 + p2)
    p3 = [c for c in range(52) if c not in used]
    assert len(p0) == len(p1) == len(p2) == len(p3) == 13

    env = VecUTTEnv(1)
    env.reset_from_hands(rules, [[p0, p1, p2, p3]], starters=[0])

    # P0 leads A♣
    env.step([make_card(CLUBS, 12)])

    # P1 is void in Clubs -> must_trump_if_void forces ONLY {6♠, 8♠} (ranks 4, 6)
    mask, players, _, _, _, _ = env.get_meta()
    assert int(players[0]) == 1
    assert np.flatnonzero(mask[0]).tolist() == sorted([make_card(SPADES, 4), make_card(SPADES, 6)])
    env.step([make_card(SPADES, 6)])

    # P2 is void in Clubs and holds {4♠ (rk 2), J♠ (rk 9)} -> must_overtrump forces ONLY J♠ (rk 9)!
    mask, players, _, _, _, _ = env.get_meta()
    assert int(players[0]) == 2
    assert np.flatnonzero(mask[0]).tolist() == [make_card(SPADES, 9)]
    env.step([make_card(SPADES, 9)])

    # P3 plays any legal card (pick highest trump if holding > rk 9, else lowest card)
    mask, players, _, _, _, _ = env.get_meta()
    assert int(players[0]) == 3
    p3_legal = np.flatnonzero(mask[0]).tolist()
    # P3 holds Q♠ (10), K♠ (11), A♠ (12) -> must_overtrump forces ONLY {10, 11, 12} of Spades!
    assert p3_legal == [make_card(SPADES, 10), make_card(SPADES, 11), make_card(SPADES, 12)]
    env.step([make_card(SPADES, 12)])

    # P3 won Trick 0 with A♠ -> team (P1+P3) has +1/13 reward!
    dbg = env.get_debug()
    assert int(dbg["trick_leader"][0]) == 3
    assert int(dbg["tricks_won"][0, 3]) == 1

    # Finish hand with arbitrary legal plays and confirm 2v2 team symmetry: r[0]==r[2], r[1]==r[3], sum==1.0
    rng = random.Random(7)
    while True:
        mask, _, _, done, _, rew = env.get_meta()
        if done[0]:
            assert abs(float(rew[0, 0]) - float(rew[0, 2])) < 1e-6
            assert abs(float(rew[0, 1]) - float(rew[0, 3])) < 1e-6
            assert abs(float(rew[0, 0] + rew[0, 1]) - 1.0) < 1e-5
            break
        leg = np.flatnonzero(mask[0]).tolist()
        env.step([rng.choice(leg)])


def test_utt_moon_sweep_omnibus_and_misere_and_pass2() -> None:
    """Verify general moon_mode on both Omnibus Hearts (keeps +10 J♦) and Misere (13-trick sweep), plus 2-card pass."""
    # 1. Misere (Reverse Whist): P0 holds all 13 Spades with Spades trump -> sweeps all 13 tricks -> moon flip!
    misere_trump = TrickRules(
        card_val=tuple([0.0] * 52),
        trick_val=-1.0,
        trump_suit=SPADES,
        moon_mode=True,
        team_mode=False,
        pass_count=0,
    ).normalized()
    hands = [
        [make_card(SPADES, r) for r in range(13)],
        [make_card(CLUBS, r) for r in range(13)],
        [make_card(DIAMONDS, r) for r in range(13)],
        [make_card(HEARTS, r) for r in range(13)],
    ]
    env = VecUTTEnv(1)
    env.reset_from_hands(misere_trump, [hands], starters=[0])
    for _ in range(52):
        mask, _, _, done, _, _ = env.get_meta()
        assert not done[0]
        env.step([int(np.flatnonzero(mask[0])[0])])
    _, _, _, done, moon, rew = env.get_meta()
    assert int(done[0]) == 1 and int(moon[0]) == 0
    assert np.allclose(rew[0], [0.0, -1.0, -1.0, -1.0], atol=1e-5)

    # 2. Omnibus Hearts: P0 captures ALL Hearts + Q♠ + J♦ -> moon flips -26/36 to opps, P0 keeps +10/36!
    omni = OMNIBUS_HEARTS_RULES.with_pass_dir(0)
    # Give P0 all 13 Hearts? Better: give P0 top cards of every suit (ranks 10,11,12 in C/D/S + high Hearts)
    # Simplest: use trump=SPADES omnibus variant so P0 with 13 Spades sweeps all tricks and every penalty+bonus card!
    omni_tr = TrickRules(
        card_val=OMNIBUS_HEARTS_RULES.card_val,
        trick_val=0.0,
        trump_suit=SPADES,
        moon_mode=True,
        team_mode=False,
        pass_count=0,
    )
    env.reset_from_hands(omni_tr, [hands], starters=[0])
    for _ in range(52):
        mask, _, _, _, _, _ = env.get_meta()
        env.step([int(np.flatnonzero(mask[0])[0])])
    _, _, _, done, moon, rew = env.get_meta()
    assert int(done[0]) == 1 and int(moon[0]) == 0
    assert np.allclose(rew[0], [10.0 / 36.0, -26.0 / 36.0, -26.0 / 36.0, -26.0 / 36.0], atol=1e-5)

    # 3. 2-card passing phase transitions cleanly to play after 8 picks (4 players x 2 cards)
    r_p2 = TrickRules(
        card_val=REVERSE_WHIST_RULES.card_val,
        trick_val=1.0,
        pass_count=2,
        pass_direction=1,
    ).normalized()
    env.reset_random(r_p2, seed=99)
    for step_i in range(8):
        mask, players, phase, _, _, _ = env.get_meta()
        assert int(phase[0]) == 1
        assert int(players[0]) == step_i // 2
        env.step([int(np.flatnonzero(mask[0])[0])])
    _, _, phase, _, _, _ = env.get_meta()
    assert int(phase[0]) == 0


def test_utt_strict_holdout_filter_and_sampler() -> None:
    """Verify Hearts, Omnibus Hearts, Spades, Whist (and all 24 suit perms of Hearts) are strictly held out."""
    assert is_held_out_rule(HEARTS_RULES)
    assert is_held_out_rule(OMNIBUS_HEARTS_RULES)
    assert is_held_out_rule(SPADES_RULES)
    assert is_held_out_rule(WHIST_RULES)
    assert is_held_out_rule(REVERSE_WHIST_RULES)

    # Every suit permutation of Hearts MUST also be caught by is_held_out_rule!
    import itertools

    base_cv = np.asarray(HEARTS_RULES.card_val).reshape(4, 13)
    for perm in itertools.permutations(range(4)):
        perm_cv = tuple(float(x) for x in base_cv[list(perm)].reshape(52))
        r_perm = TrickRules(card_val=perm_cv, trick_val=0.0, moon_mode=True)
        assert is_held_out_rule(r_perm), f"Suit permutation {perm} leaked past holdout filter!"

    # Sample 3,000 procedural training rules and confirm 0% holdout leakage & exact normalization
    rng = np.random.default_rng(42)
    n_trump = 0
    n_moon = 0
    n_pass = 0
    for _ in range(3000):
        r = sample_training_rules(rng, allow_teams=False)
        assert not is_held_out_rule(r)
        assert not r.team_mode
        scale = sum(abs(x) for x in r.card_val) + 13.0 * abs(r.trick_val)
        assert abs(scale - 1.0) < 1e-5
        if r.trump_suit >= 0:
            n_trump += 1
        if r.moon_mode:
            n_moon += 1
        if r.pass_count > 0:
            n_pass += 1

    assert 1200 < n_trump < 1800
    assert n_moon > 400
    assert 1200 < n_pass < 1800


def test_utt_generalized_maxn_endgame_and_speed() -> None:
    """Verify exact Max^n picks the optimal play on a non-Hearts Trump endgame and C engine is fast."""
    # 1-trick endgame (trick_index=12, 1 card left? Make it 2-trick endgame, trick_index=11, 2 cards each!)
    # Rules: Capture A♥ (+1.0), Spades are trump.
    cv = [0.0] * 52
    cv[make_card(HEARTS, 12)] = 1.0  # A♥ worth +1.0!
    rules = TrickRules(card_val=tuple(cv), trick_val=0.0, trump_suit=SPADES, pass_count=0).normalized()

    # Trick 11: P1 led A♥; P2 played 2♥; P3 played 3♥; now it is P0's turn (4th seat).
    # P0 is void in Hearts and holds {2♠ (trump - captures A♥!), 2♣ (loses A♥ to P1!)},
    # plus 1 remaining dummy card for trick 12. Max^n MUST play 2♠!
    obs = UTTObsC()
    obs.rules = rules_to_c(rules)
    c_trump = make_card(SPADES, 0)   # 2♠
    c_trash = make_card(CLUBS, 0)    # 2♣
    c_ah = make_card(HEARTS, 12)     # A♥
    c_2h = make_card(HEARTS, 0)      # 2♥
    c_3h = make_card(HEARTS, 1)      # 3♥

    p0_hand = (1 << c_trump) | (1 << c_trash)
    # 3 other players each have 1 card left (say 4♣, 5♣, 6♣) -> total unplayed = 5 cards
    unplayed_other = (1 << make_card(CLUBS, 2)) | (1 << make_card(CLUBS, 3)) | (1 << make_card(CLUBS, 4))
    all_played = ((1 << 52) - 1) & ~(p0_hand | unplayed_other)

    obs.my_hand = p0_hand
    obs.played = all_played
    obs.hand_sizes[:] = [2, 1, 1, 1]
    obs.trick_players[:] = [1, 2, 3, 0]
    obs.trick_cards[:] = [c_ah, c_2h, c_3h, 0]
    obs.voids[:] = [0, 0, 0, 0]
    obs.player = 0
    obs.trick_leader = 1
    obs.trick_index = 11
    obs.trick_len = 3
    obs.pinned_seat = -1
    obs.phase = 0

    best_mv = c_utt_pimc_maxn_act(obs, num_worlds=8, seed=123)
    assert best_mv == c_trump, f"Expected Max^n to ruff A♥ with 2♠ ({c_trump}), got {best_mv}"

    # Pure-C throughput check
    t0 = time.perf_counter()
    plies = c_utt_benchmark_random_hands(HEARTS_RULES, n_hands=20_000, seed=42)
    dt = time.perf_counter() - t0
    assert plies == 20_000 * 64  # 12 pass picks + 52 play plies
    hands_per_sec = 20_000 / max(dt, 1e-6)
    assert hands_per_sec > 50_000, f"Unexpectedly slow UTT C engine: {hands_per_sec:.0f} hands/s"


def test_utt_deepsets_c_pytorch_parity() -> None:
    """Exact < 1e-5 C vs PyTorch forward parity for UTTValueNet & UTTPolicyNet across 32 random games."""
    import torch

    from utt.models import UTTPolicyNet, UTTValueNet

    torch.manual_seed(123)
    v_net = UTTValueNet().eval()
    p_net = UTTPolicyNet().eval()
    wv = v_net.export_flat_weights()
    wp = p_net.export_flat_weights()

    rng_np = np.random.default_rng(77)
    rules_list = [sample_training_rules(rng_np, allow_teams=True) for _ in range(32)]
    env = VecUTTEnv(32)
    env.reset_random(rules_list, seed=77)

    # Step 26 plies so games are mid-hand (past passing, mid-tricks, voids/scores/broken suits active)
    for _ in range(26):
        mask, _, _, done, _, _ = env.get_meta()
        acts = np.zeros(32, dtype=np.int32)
        for i in range(32):
            if not done[i]:
                leg = np.flatnonzero(mask[i])
                acts[i] = int(leg[rng_np.integers(0, len(leg))])
        env.step(acts)

    vc, vs, vg = env.encode_v()
    pc, ps, pg, pm = env.encode_p()
    v_c = env.eval_v(wv)
    p_c = env.eval_p(wp)

    with torch.no_grad():
        v_py = v_net(torch.from_numpy(vc), torch.from_numpy(vs), torch.from_numpy(vg)).clamp(-1.0, 1.0).numpy()
        p_logits = p_net(torch.from_numpy(pc), torch.from_numpy(ps), torch.from_numpy(pg))
        p_py = torch.softmax(p_logits.masked_fill(~torch.from_numpy(pm.astype(np.bool_)), -1e9), dim=-1).numpy()

    assert np.allclose(v_c, v_py, atol=1e-5), f"V parity max diff: {np.max(np.abs(v_c - v_py))}"
    assert np.allclose(p_c, p_py, atol=1e-5), f"P parity max diff: {np.max(np.abs(p_c - p_py))}"


def test_utt_exact_suit_and_rank_power_invariance() -> None:
    """Simultaneously permuting suits (4!) AND rank IDs (13!, e.g. '7 is highest') leaves V invariant and P equivariant!"""
    import torch

    from utt.models import UTTPolicyNet, UTTValueNet

    torch.manual_seed(99)
    v_net = UTTValueNet().eval()
    p_net = UTTPolicyNet().eval()
    wv = v_net.export_flat_weights()
    wp = p_net.export_flat_weights()

    # Build a rich game where 7 (rank 5) is the highest card (power 12!), Spades are trump, Hearts broken
    rng_np = np.random.default_rng(55)
    base_power = list(range(13))
    base_power[5], base_power[12] = 12, 5  # 7 is highest, Ace has power 5!
    cv_base = [0.0] * 52
    for rk in range(13):
        cv_base[HEARTS * 13 + rk] = -1.0
    cv_base[DIAMONDS * 13 + 5] = 8.0   # 7♦ bonus!
    cv_base[CLUBS * 13 + 10] = -6.0    # Q♣ penalty!
    r1 = TrickRules(
        card_val=tuple(cv_base),
        trick_val=0.5,
        card_power=tuple(base_power * 4),
        trump_suit=SPADES,
        must_trump_if_void=True,
        must_overtrump=True,
        broken_suit=HEARTS,
        first_trick_no_penalty=True,
        forced_opening_card=-1,
        moon_mode=True,
        pass_count=0,
    ).normalized()

    # Random suit perm + random per-suit rank perm -> bijective 52-card map!
    suit_perm = [2, 0, 3, 1]  # ♣->♠, ♦->♣, ♠->♥, ♥->♦
    rank_perms = [rng_np.permutation(13).tolist() for _ in range(4)]
    card_map = [0] * 52
    for su in range(4):
        for rk in range(13):
            c_old = su * 13 + rk
            c_new = suit_perm[su] * 13 + rank_perms[su][rk]
            card_map[c_old] = c_new

    cv_new = [0.0] * 52
    cp_new = [0] * 52
    for c_old in range(52):
        cv_new[card_map[c_old]] = r1.card_val[c_old]
        cp_new[card_map[c_old]] = r1.card_power[c_old]

    r2 = TrickRules(
        card_val=tuple(cv_new),
        trick_val=r1.trick_val,
        card_power=tuple(cp_new),
        trump_suit=suit_perm[r1.trump_suit],
        must_trump_if_void=r1.must_trump_if_void,
        must_overtrump=r1.must_overtrump,
        broken_suit=suit_perm[r1.broken_suit],
        first_trick_no_penalty=r1.first_trick_no_penalty,
        forced_opening_card=-1,
        moon_mode=r1.moon_mode,
        pass_count=0,
    )

    # Deal identical cards (mapped through card_map) and step 19 identical legal plies in lockstep!
    deck = list(range(52))
    random.Random(321).shuffle(deck)
    hands1 = [deck[i * 13 : (i + 1) * 13] for i in range(4)]
    hands2 = [[card_map[c] for c in h] for h in hands1]

    e1 = VecUTTEnv(1)
    e2 = VecUTTEnv(1)
    e1.reset_from_hands(r1, [hands1], starters=[1])
    e2.reset_from_hands(r2, [hands2], starters=[1])

    py_rng = random.Random(321)
    for _ in range(19):
        m1, _, _, _, _, _ = e1.get_meta()
        m2, _, _, _, _, _ = e2.get_meta()
        leg1 = np.flatnonzero(m1[0]).tolist()
        leg2 = np.flatnonzero(m2[0]).tolist()
        assert sorted(card_map[c] for c in leg1) == leg2
        mv1 = py_rng.choice(leg1)
        e1.step([mv1])
        e2.step([card_map[mv1]])

    v1 = e1.eval_v(wv)[0]
    v2 = e2.eval_v(wv)[0]
    p1 = e1.eval_p(wp)[0]
    p2 = e2.eval_p(wp)[0]

    assert np.allclose(v1, v2, atol=1e-5), f"V not invariant under suit+rank perm: {v1} vs {v2}"
    p1_mapped = np.zeros(52, dtype=np.float32)
    for c_old in range(52):
        p1_mapped[card_map[c_old]] = p1[c_old]
    assert np.allclose(p1_mapped, p2, atol=1e-5), (
        f"P not equivariant under suit+rank perm! max diff={np.max(np.abs(p1_mapped - p2))}"
    )


def test_utt_generate_data_and_zero_shot_hearts_match() -> None:
    """Smoke-test multi-game KataGo data generation + full 100-pt zero-shot Hearts match."""
    import torch

    from hearts_ai.agents import DumbHeuristicAgent
    from hearts_ai.eval import play_match
    from utt.c_backend import c_utt_generate_data
    from utt.models import UTTHeartsZeroShotAgent, UTTPolicyNet, UTTValueNet

    torch.manual_seed(11)
    wv = UTTValueNet().eval().export_flat_weights()
    wp = UTTPolicyNet().eval().export_flat_weights()

    rng_np = np.random.default_rng(11)
    rules_batch = [sample_training_rules(rng_np, allow_teams=False) for _ in range(6)]

    # Both Round-0 bootstrap (wv=None, wp=None) and Neural self-play (wv, wp)
    for use_nn in (False, True):
        vc, vs, vg, vy, vaux, pc, ps, pg, pm, ppi = c_utt_generate_data(
            rules_batch,
            full_iters=24,
            fast_iters=8,
            full_prob=0.5,
            wv=wv if use_nn else None,
            wp=wp if use_nn else None,
            pass_worlds=4,
            endgame_trick=9,
            seed=11 + int(use_nn),
        )
        assert vc.shape[0] > 100 and vc.shape[1:] == (52, 20)
        assert pc.shape[0] > 10 and pc.shape[1:] == (52, 24)
        assert np.allclose(ppi.sum(axis=1), 1.0, atol=1e-4)
        assert np.all(ppi[pm == 0] == 0.0)
        assert np.allclose(vaux[:, 4:].sum(axis=1), 1.0, atol=1e-4)

    # Full 100-pt Hearts match with UTTHeartsZeroShotAgent (Search + Solo)
    ag_search = UTTHeartsZeroShotAgent(wv, wp, num_iterations=30, pass_worlds=4)
    ag_solo = UTTHeartsZeroShotAgent(wv, wp, num_iterations=0, pass_worlds=4)
    res = play_match([ag_search, ag_solo, DumbHeuristicAgent(), DumbHeuristicAgent()], seed=7)
    assert max(res.match_scores) >= 100


def test_utt_transformer_exact_suit_and_rank_power_invariance() -> None:
    """UTTTransformerV & UTTTransformerP must be EXACTLY invariant under simultaneous suit + rank-power perms!"""
    import torch

    from utt.transformer import UTTTransformerConfig, UTTTransformerP, UTTTransformerV

    torch.manual_seed(99)
    cfg = UTTTransformerConfig(d_model=64, n_heads=4, n_layers=2, ffn_dim=128)
    v_net = UTTTransformerV(cfg).eval()
    p_net = UTTTransformerP(cfg).eval()

    # Non-zero random rel_bias so we genuinely test the Relational Attention Bias invariance!
    with torch.no_grad():
        for net in (v_net, p_net):
            for blk in net.backbone.blocks:
                blk.rel_bias.normal_(0.0, 0.5)

    suit_perm = [2, 0, 3, 1]
    rank_perms = [
        [5, 0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12],
        [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [3, 7, 1, 12, 0, 5, 9, 2, 11, 4, 8, 6, 10],
        [10, 2, 6, 0, 12, 4, 8, 1, 5, 9, 3, 7, 11],
    ]
    card_map = [0] * 52
    for su in range(4):
        for rk in range(13):
            card_map[su * 13 + rk] = suit_perm[su] * 13 + rank_perms[su][rk]

    rng_np = np.random.default_rng(1234)
    cv1 = rng_np.uniform(-2.0, 2.0, size=52)
    cp1 = [int(rng_np.integers(0, 13)) for _ in range(52)]
    for su in range(4):
        p = rng_np.permutation(13)
        for rk in range(13):
            cp1[su * 13 + rk] = int(p[rk])

    r1 = TrickRules(
        card_val=tuple(float(x) for x in cv1),
        trick_val=0.5,
        card_power=tuple(cp1),
        trump_suit=1,
        must_trump_if_void=True,
        must_overtrump=True,
        broken_suit=3,
        first_trick_no_penalty=True,
        forced_opening_card=17,
        team_mode=True,
        moon_mode=False,
        pass_count=0,
    ).normalized()

    cv2 = [0.0] * 52
    cp2 = [0] * 52
    for c_old in range(52):
        c_new = card_map[c_old]
        cv2[c_new] = r1.card_val[c_old]
        cp2[c_new] = r1.card_power[c_old]

    r2 = TrickRules(
        card_val=tuple(cv2),
        trick_val=r1.trick_val,
        card_power=tuple(cp2),
        trump_suit=suit_perm[r1.trump_suit],
        must_trump_if_void=True,
        must_overtrump=True,
        broken_suit=suit_perm[r1.broken_suit],
        first_trick_no_penalty=True,
        forced_opening_card=card_map[r1.forced_opening_card],
        team_mode=True,
        moon_mode=False,
        pass_count=0,
    )

    deck = list(range(52))
    random.Random(999).shuffle(deck)
    h1 = [sorted(deck[p * 13 : (p + 1) * 13]) for p in range(4)]
    h2 = [sorted(card_map[c] for c in h1[p]) for p in range(4)]

    e1 = VecUTTEnv(1)
    e2 = VecUTTEnv(1)
    e1.reset_from_hands(r1, [h1], starters=[2])
    e2.reset_from_hands(r2, [h2], starters=[2])

    for _ in range(19):
        m1, _, _, _, _, _ = e1.get_meta()
        leg1 = np.flatnonzero(m1[0])
        mv1 = int(leg1[rng_np.integers(0, len(leg1))])
        e1.step([mv1])
        e2.step([card_map[mv1]])

    vc1, vs1, vg1 = e1.encode_v()
    vc2, vs2, vg2 = e2.encode_v()
    pc1, ps1, pg1, pm1 = e1.encode_p()
    pc2, ps2, pg2, pm2 = e2.encode_p()

    with torch.no_grad():
        v1, m1_out, t1 = v_net(torch.from_numpy(vc1), torch.from_numpy(vs1), torch.from_numpy(vg1))
        v2, m2_out, t2 = v_net(torch.from_numpy(vc2), torch.from_numpy(vs2), torch.from_numpy(vg2))
        p1 = p_net(torch.from_numpy(pc1), torch.from_numpy(ps1), torch.from_numpy(pg1))[0].numpy()
        p2 = p_net(torch.from_numpy(pc2), torch.from_numpy(ps2), torch.from_numpy(pg2))[0].numpy()

    assert torch.allclose(v1, v2, atol=1e-5), f"Transformer V not invariant: {v1} vs {v2}"
    assert torch.allclose(m1_out, m2_out, atol=1e-5)
    assert torch.allclose(t1, t2, atol=1e-5)
    p1_mapped = np.zeros(52, dtype=np.float32)
    for c_old in range(52):
        p1_mapped[card_map[c_old]] = p1[c_old]
    assert np.allclose(p1_mapped, p2, atol=1e-5), (
        f"Transformer P not equivariant! max diff={np.max(np.abs(p1_mapped - p2))}"
    )


def test_utt_gpu_batched_selfplay_pool_and_transformer_hearts() -> None:
    """Verify VecUTTSelfPlayPool (FFA + 2v2 + passing) and UTTTransformerHeartsAgent end-to-end."""
    import torch

    from hearts_ai.agents import DumbHeuristicAgent
    from hearts_ai.eval import play_hand
    from utt.c_backend import VecUTTSelfPlayPool
    from utt.transformer import (
        UTTTransformerConfig,
        UTTTransformerHeartsAgent,
        UTTTransformerP,
        UTTTransformerV,
        make_gpu_eval_fns,
    )

    torch.manual_seed(77)
    cfg = UTTTransformerConfig(d_model=64, n_heads=4, n_layers=2, ffn_dim=128)
    v_net = UTTTransformerV(cfg).eval()
    p_net = UTTTransformerP(cfg).eval()
    eval_v, eval_p = make_gpu_eval_fns(v_net, p_net, torch.device("cpu"), use_amp=False)

    rng_np = np.random.default_rng(77)
    rules_batch = [sample_training_rules(rng_np, allow_teams=True) for _ in range(12)]
    assert any(r.team_mode for r in rules_batch)
    assert any(not r.team_mode for r in rules_batch)

    pool = VecUTTSelfPlayPool(
        batch_size=6,
        full_iters=16,
        fast_iters=6,
        full_prob=0.5,
        pass_cands=8,
        endgame_trick=9,
        seed=77,
    )
    vc, vs, vg, vy, vaux, pc, ps, pg, pm, ppi, stats = pool.generate_round(rules_batch, eval_v, eval_p)
    pool.close()

    assert stats["completed_hands"] == 12
    assert vc.shape[0] > 200 and np.all(np.isfinite(vy))
    assert pc.shape[0] > 20 and np.allclose(ppi.sum(axis=1), 1.0, atol=1e-4)
    assert np.all(ppi[pm == 0] == 0.0)
    assert np.allclose(vaux[:, 4:].sum(axis=1), 1.0, atol=1e-4)
    # On every 2v2 row (vg[:, 28] > 0.5), partner seats 0 & 2 and 1 & 3 MUST share identical team rewards!
    t_mask = vg[:, 28] > 0.5
    assert t_mask.any()
    assert np.allclose(vy[t_mask, 0], vy[t_mask, 2], atol=1e-5)
    assert np.allclose(vy[t_mask, 1], vy[t_mask, 3], atol=1e-5)

    # Play a full Standard Hearts hand (pass + play) with UTTTransformerHeartsAgent (search + solo)
    ag_s = UTTTransformerHeartsAgent(v_net, p_net, device="cpu", num_iterations=16, pass_worlds=4)
    ag_0 = UTTTransformerHeartsAgent(v_net, p_net, device="cpu", num_iterations=0, pass_worlds=4)
    from hearts_ai.eval import generate_deals

    deal = generate_deals(1, seed=19)[0]
    scores, _ = play_hand(
        [ag_s, ag_0, DumbHeuristicAgent(), DumbHeuristicAgent()],
        hands=deal,
        seed=19,
        pass_direction=1,
    )
    assert sum(scores) in (26, 78)
