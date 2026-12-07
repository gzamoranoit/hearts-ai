/*
 * utt_v4_core.c — Universal Trick-Taking AI v3 (Phase 3) High-Speed C Engine
 *
 * Supports:
 *  - 2, 3, or 4 players (MAX_PLAYERS = 4, inactive seats masked)
 *  - Variable hand size H in 1..13 (with undealt deck stub & optional face-up trump indicator)
 *  - Variable passing k in 0..min(4, H-1) (Left / Across(4p) / Right / Hold)
 *  - Up to 4 composable UTT4Clause rules:
 *      1 = CLAUSE_SET_BONUS      (capture >= T cards from bitmask -> +/- bonus or *mult/div/sign-flip)
 *      2 = CLAUSE_TRICK_PARITY   (tricks_won % 2 == parity -> +/- bonus or *mult)
 *      3 = CLAUSE_LAST_TRICK     (winner of trick H-1 -> +/- bonus or *mult)
 *      4 = CLAUSE_CONTRACT_EXACT (Oh Hell / Elevator: exact bid bonus, miss penalty)
 *      5 = CLAUSE_CONTRACT_MIN   (Spades + NIL: >= bid bonus - bags, fail penalty, individual NIL +/-)
 *  - Belief-guided SO-ISMCTS determinizer (respecting voids, hand sizes, pinned passes, stub, indicator)
 *  - Exact PIMC Max^n endgame solver (handles arbitrary clauses, contracts, 2-4p, H=1..13)
 *  - Batched multi-tree GPU PUCT (fast training mode with capped missing prior + exact eval mode)
 *  - Continuous-refill GPU self-play pool recording V, P, PassHead, and BeliefHead training targets
 *
 * Compile: clang -O3 -Wall -Werror -shared -fPIC -o libutt_v4_core.dylib utt_v4_core.c -lm
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define UTT4_NUM_CARDS   52
#define UTT4_NUM_SUITS   4
#define UTT4_MAX_PLAYERS 4
#define UTT4_MAX_CLAUSES 4
#define UTT4_FULL_DECK   ((1ULL << 52) - 1ULL)

#define UTT4_CLAUSE_NONE           0
#define UTT4_CLAUSE_SET_BONUS      1
#define UTT4_CLAUSE_TRICK_PARITY   2
#define UTT4_CLAUSE_LAST_TRICK     3
#define UTT4_CLAUSE_CONTRACT_EXACT 4
#define UTT4_CLAUSE_CONTRACT_MIN   5

#define UTT4_VC_DIM   29
#define UTT4_VS_DIM   18
#define UTT4_VG_DIM   64
#define UTT4_CL_DIM   24
#define UTT4_PC_DIM   33
#define UTT4_VAUX_DIM 26
#define UTT4_MAX_BIDS 14
#define UTT4_PS_DIM  16
#define UTT4_PG_DIM  64

static const uint64_t UTT4_SUIT_MASK[4] = {
    0x0000000000001FFFULL,
    0x0000000003FFE000ULL,
    0x0000007FFC000000ULL,
    0x000FFF8000000000ULL
};

/* ---- Fast xoshiro256** PRNG ---- */
typedef struct {
    uint64_t s[4];
} UTT4Rng;

static inline uint64_t utt4_rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t utt4_splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void utt4_rng_seed(UTT4Rng *r, uint64_t seed) {
    uint64_t x = seed ? seed : 0x123456789abcdef0ULL;
    r->s[0] = utt4_splitmix64(&x);
    r->s[1] = utt4_splitmix64(&x);
    r->s[2] = utt4_splitmix64(&x);
    r->s[3] = utt4_splitmix64(&x);
}

static inline uint64_t utt4_rng_next(UTT4Rng *r) {
    const uint64_t result = utt4_rotl(r->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = utt4_rotl(r->s[3], 45);
    return result;
}

static inline uint32_t utt4_rng_bound(UTT4Rng *r, uint32_t bound) {
    if (bound <= 1u) return 0u;
    return (uint32_t)(utt4_rng_next(r) % (uint64_t)bound);
}

static inline double utt4_rng_uniform(UTT4Rng *r) {
    return (double)(utt4_rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int utt4_pick_kth_bit(uint64_t mask, int k) {
    while (mask) {
        int c = __builtin_ctzll(mask);
        if (k == 0) return c;
        mask &= (mask - 1ULL);
        k--;
    }
    return 0;
}

/* ---- Core Rule & State Structs ---- */

typedef struct {
    uint64_t card_mask;       /* SET_BONUS card bitmask */
    float    value;           /* additive bonus (raw scale) OR multiplier (e.g. 2.0, 0.5, 0.0, -1.0) */
    float    per_trick;       /* CONTRACT_EXACT / CONTRACT_MIN per-bid-trick bonus */
    float    penalty_per_off; /* CONTRACT_EXACT miss penalty OR CONTRACT_MIN fail penalty per bid trick */
    float    bag_or_nil;      /* CONTRACT_MIN: NIL bonus/penalty magnitude (if >0) */
    float    bag_penalty;     /* CONTRACT_MIN: overtrick bag penalty per extra trick */
    uint8_t  type;            /* 0..5 */
    uint8_t  threshold;       /* SET_BONUS count threshold OR TRICK_PARITY target (0=even, 1=odd) */
    uint8_t  is_mult;         /* 0=additive, 1=multiplicative */
    uint8_t  pad[5];
} UTT4Clause;

typedef struct {
    float      card_val[52];          /* Raw card point values (pre-normalization) */
    float      trick_val;             /* Raw per-trick point value */
    float      reward_scale;          /* Divisor mapping raw final score into ~[-1, +1] */
    float      neg_mass;              /* Auto-computed sum of raw negative card values */
    float      pos_mass;              /* Auto-computed sum of raw positive card values */
    uint64_t   neg_card_mask;         /* Auto-computed mask of cards with card_val < 0 */
    uint8_t    card_power[52];        /* 0..12 per card within suit (12 = highest) */
    int8_t     trump_suit;            /* -1 = no trump, 0..3 */
    int8_t     broken_suit;           /* -1 = none, 0..3 */
    int8_t     forced_opening_card;   /* -1 = none, 0..51 */
    int8_t     trump_indicator_card;  /* -1 = none, 0..51 (known undealt face-up card) */
    uint8_t    num_players;           /* 2, 3, or 4 */
    uint8_t    hand_size;             /* 1..13 (num_players * hand_size <= 52) */
    uint8_t    must_trump_if_void;    /* 0/1 */
    uint8_t    must_overtrump;        /* 0/1 */
    uint8_t    first_trick_no_penalty;/* 0/1 */
    uint8_t    team_mode;             /* 0=FFA, 1=2v2 (only when num_players==4) */
    uint8_t    moon_mode;             /* 0/1 (only when !team_mode) */
    uint8_t    pass_count;            /* 0..4 (<= hand_size - 1) */
    uint8_t    pass_direction;        /* 0=hold, 1=left, 2=across(4p), 3=right */
    uint8_t    screw_dealer;          /* 0/1 (Oh Hell dealer sum-of-bids != hand_size) */
    uint8_t    has_contract;          /* Auto-computed 0/1 */
    uint8_t    has_combo_or_parity;   /* Auto-computed 0/1 */
    int8_t     bids[4];               /* -1=none/unbid, 0..13 per seat */
    UTT4Clause clauses[UTT4_MAX_CLAUSES];
} TrickRulesV4;

typedef struct {
    TrickRulesV4 rules;
    uint64_t hands[4];
    uint64_t played;
    uint64_t completed_by[4];  /* Cards played BY each seat */
    uint64_t captured_by[4];   /* Cards WON in tricks BY each seat (for SET_BONUS!) */
    uint64_t pending_pass[4];
    uint64_t passed_cards[4];
    uint64_t received_cards[4];
    float    card_score[4];    /* Raw accumulated card_val */
    float    neg_score[4];     /* Raw accumulated negative card_val magnitude */
    float    pos_score[4];     /* Raw accumulated positive card_val */
    uint8_t  tricks_won[4];
    uint8_t  voids[4];
    uint8_t  trick_players[4];
    uint8_t  trick_cards[4];
    uint8_t  trick_len;
    uint8_t  current_player;
    uint8_t  trick_leader;
    uint8_t  starter;          /* Dealer/opener reference seat */
    uint8_t  trick_index;
    uint8_t  suit_broken;
    uint8_t  phase;            /* 0=play, 1=pass */
    uint8_t  done;
    int8_t   moon_shooter;     /* -1 or 0..3 */
    int8_t   last_trick_winner;/* -1 or 0..3 */
    uint8_t  ply;
    uint8_t  hist_player[52];
    uint8_t  hist_card[52];
    uint8_t  card_trick_idx[52];
    uint8_t  card_flags[52];
    float    card_trick_stakes[52];
} UTT4State;

typedef struct {
    TrickRulesV4 rules;
    uint64_t my_hand;
    uint64_t played;
    uint64_t completed_by[4];
    uint64_t captured_by[4];
    uint64_t pending_pass;
    uint64_t passed_mask;
    uint64_t received_mask;
    uint64_t pinned_mask;      /* Unplayed cards known to be held by pinned_seat */
    float    card_score[4];
    float    neg_score[4];
    float    pos_score[4];
    uint8_t  tricks_won[4];
    uint8_t  hand_sizes[4];
    uint8_t  voids[4];
    uint8_t  trick_players[4];
    uint8_t  trick_cards[4];
    uint8_t  trick_len;
    uint8_t  player;
    uint8_t  trick_leader;
    uint8_t  starter;
    uint8_t  trick_index;
    uint8_t  suit_broken;
    uint8_t  phase;
    int8_t   pinned_seat;      /* -1 or 0..3 */
    int8_t   last_trick_winner;
    uint8_t  pad[6];
    uint8_t  card_trick_idx[52];
    uint8_t  card_flags[52];
    float    card_trick_stakes[52];
} UTT4Obs;

int c_utt4_state_sizeof(void) { return (int)sizeof(UTT4State); }
int c_utt4_rules_sizeof(void) { return (int)sizeof(TrickRulesV4); }
int c_utt4_obs_sizeof(void)   { return (int)sizeof(UTT4Obs); }

/* ---- Rule Finalization & Helpers ---- */

static inline void utt4_finalize_rules(TrickRulesV4 *r) {
    if (r->num_players < 2) r->num_players = 2;
    if (r->num_players > 4) r->num_players = 4;
    if (r->hand_size < 1) r->hand_size = 1;
    if ((int)r->num_players * (int)r->hand_size > 52) {
        r->hand_size = (uint8_t)(52 / (int)r->num_players);
    }
    if (r->num_players != 4) r->team_mode = 0;
    if (r->team_mode) r->moon_mode = 0;
    if (r->pass_count > 4) r->pass_count = 4;
    if (r->hand_size <= 1) r->pass_count = 0;
    else if (r->pass_count >= r->hand_size) r->pass_count = (uint8_t)(r->hand_size - 1);
    if (r->pass_direction == 2 && r->num_players != 4) r->pass_direction = 1;

    uint64_t nm = 0ULL;
    float neg_s = 0.0f, pos_s = 0.0f;
    for (int c = 0; c < 52; c++) {
        float v = r->card_val[c];
        if (v < -1e-6f) {
            nm |= (1ULL << c);
            neg_s += -v;
        } else if (v > 1e-6f) {
            pos_s += v;
        }
    }
    r->neg_card_mask = nm;
    r->neg_mass = neg_s;
    r->pos_mass = pos_s;

    uint8_t hc = 0, hcb = 0;
    for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
        uint8_t tp = r->clauses[k].type;
        if (tp == UTT4_CLAUSE_CONTRACT_EXACT || tp == UTT4_CLAUSE_CONTRACT_MIN) hc = 1;
        else if (tp == UTT4_CLAUSE_SET_BONUS || tp == UTT4_CLAUSE_TRICK_PARITY || tp == UTT4_CLAUSE_LAST_TRICK) hcb = 1;
    }
    r->has_contract = hc;
    r->has_combo_or_parity = hcb;
    if (r->reward_scale < 1e-5f) r->reward_scale = 1.0f;
}

static inline int utt4_next_seat(int seat, int np) {
    int nxt = seat + 1;
    return (nxt >= np) ? 0 : nxt;
}

static inline int utt4_rel_offset(int seat, int ref, int np) {
    int d = seat - ref;
    if (d < 0) d += np;
    return d;
}

static inline int utt4_abs_from_rel(int ref, int off, int np) {
    int s = ref + off;
    return (s >= np) ? (s - np) : s;
}

static inline int utt4_pass_target_seat(int seat, uint8_t pd, int np) {
    if (pd == 1) return (seat + 1) % np;
    if (pd == 2 && np == 4) return (seat + 2) & 3;
    if (pd == 3) return (seat + np - 1) % np;
    return seat;
}

static inline int utt4_highest_trump_power_on_trick(const UTT4State *s, int tr) {
    int best = -1;
    if (tr < 0 || tr >= 4) return -1;
    for (int i = 0; i < (int)s->trick_len; i++) {
        int c = (int)s->trick_cards[i];
        if ((c / 13) == tr) {
            int pw = (int)s->rules.card_power[c];
            if (pw > best) best = pw;
        }
    }
    return best;
}

static inline int utt4_trick_winner_idx(const UTT4State *s) {
    int n = (int)s->trick_len;
    if (n <= 0) return 0;
    int tr = (int)s->rules.trump_suit;
    int best_i = 0;
    int best_c = (int)s->trick_cards[0];
    int best_su = best_c / 13;
    int best_is_tr = (tr >= 0 && best_su == tr) ? 1 : 0;
    int best_pw = (int)s->rules.card_power[best_c];

    for (int i = 1; i < n; i++) {
        int c = (int)s->trick_cards[i];
        int su = c / 13;
        int is_tr = (tr >= 0 && su == tr) ? 1 : 0;
        int pw = (int)s->rules.card_power[c];
        if (is_tr && !best_is_tr) {
            best_i = i; best_su = su; best_is_tr = 1; best_pw = pw;
        } else if (is_tr == best_is_tr && su == best_su && pw > best_pw) {
            best_i = i; best_pw = pw;
        }
    }
    return best_i;
}

static inline uint64_t utt4_legal_mask(const UTT4State *s) {
    int p = (int)s->current_player;
    uint64_t hand = s->hands[p];
    if (s->phase == 1) {
        return hand & ~s->pending_pass[p];
    }
    if (!hand) return 0ULL;
    const TrickRulesV4 *R = &s->rules;

    if (s->trick_len == 0) {
        if (s->trick_index == 0 && R->forced_opening_card >= 0) {
            uint64_t fbit = 1ULL << (int)R->forced_opening_card;
            if (hand & fbit) return fbit;
        }
        if (R->broken_suit >= 0 && !s->suit_broken) {
            uint64_t non_br = hand & ~UTT4_SUIT_MASK[R->broken_suit];
            if (non_br) return non_br;
        }
        return hand;
    }

    int led_suit = (int)s->trick_cards[0] / 13;
    uint64_t same = hand & UTT4_SUIT_MASK[led_suit];
    if (same) {
        if (R->must_overtrump && R->trump_suit == led_suit) {
            int max_tpw = utt4_highest_trump_power_on_trick(s, led_suit);
            uint64_t over = 0ULL;
            uint64_t m = same;
            while (m) {
                int c = __builtin_ctzll(m); m &= (m - 1ULL);
                if ((int)R->card_power[c] > max_tpw) over |= (1ULL << c);
            }
            if (over) return over;
        }
        return same;
    }

    /* Void in led suit */
    if (s->trick_index == 0 && R->first_trick_no_penalty && R->neg_card_mask) {
        uint64_t safe = hand & ~R->neg_card_mask;
        if (safe) return safe;
    }
    if (R->must_trump_if_void && R->trump_suit >= 0) {
        uint64_t tr_cards = hand & UTT4_SUIT_MASK[R->trump_suit];
        if (tr_cards) {
            if (R->must_overtrump) {
                int max_tpw = utt4_highest_trump_power_on_trick(s, R->trump_suit);
                if (max_tpw >= 0) {
                    uint64_t over = 0ULL;
                    uint64_t m = tr_cards;
                    while (m) {
                        int c = __builtin_ctzll(m); m &= (m - 1ULL);
                        if ((int)R->card_power[c] > max_tpw) over |= (1ULL << c);
                    }
                    if (over) return over;
                }
            }
            return tr_cards;
        }
    }
    return hand;
}

static inline int utt4_find_starter(const UTT4State *s) {
    int np = (int)s->rules.num_players;
    int foc = (int)s->rules.forced_opening_card;
    if (foc >= 0 && foc < 52) {
        uint64_t bit = 1ULL << foc;
        for (int p = 0; p < np; p++) {
            if (s->hands[p] & bit) return p;
        }
    }
    return ((int)s->starter) % np;
}

static inline void utt4_finish_pass_swap(UTT4State *s) {
    int np = (int)s->rules.num_players;
    uint8_t pd = s->rules.pass_direction;
    uint64_t sent[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    for (int p = 0; p < np; p++) {
        sent[p] = s->pending_pass[p];
        s->passed_cards[p] = sent[p];
        s->hands[p] &= ~sent[p];
        s->pending_pass[p] = 0ULL;
    }
    for (int p = 0; p < np; p++) {
        int dst = utt4_pass_target_seat(p, pd, np);
        s->hands[dst] |= sent[p];
        s->received_cards[dst] = sent[p];
    }
    s->phase = 0;
    int st = utt4_find_starter(s);
    s->current_player = (uint8_t)st;
    s->trick_leader = (uint8_t)st;
}

static inline void utt4_reset_from_hands(
    UTT4State *s, const TrickRulesV4 *rules, const uint64_t hands[4], int starter
) {
    memset(s, 0, sizeof(UTT4State));
    s->rules = *rules;
    utt4_finalize_rules(&s->rules);
    int np = (int)s->rules.num_players;
    for (int p = 0; p < np; p++) s->hands[p] = hands[p];
    s->starter = (uint8_t)(starter % np);
    s->moon_shooter = -1;
    s->last_trick_winner = -1;
    if (s->rules.pass_count > 0 && s->rules.pass_direction != 0) {
        s->phase = 1;
        s->current_player = 0;
        s->trick_leader = 0;
    } else {
        s->phase = 0;
        int st = utt4_find_starter(s);
        s->current_player = (uint8_t)st;
        s->trick_leader = (uint8_t)st;
    }
}

static inline void utt4_reset_random(UTT4State *s, const TrickRulesV4 *rules, UTT4Rng *rng) {
    TrickRulesV4 rr = *rules;
    utt4_finalize_rules(&rr);
    int np = (int)rr.num_players;
    int hs = (int)rr.hand_size;
    int deck[52], nd = 0;
    for (int c = 0; c < 52; c++) {
        if (c == (int)rr.trump_indicator_card) continue;
        deck[nd++] = c;
    }
    for (int i = nd - 1; i > 0; i--) {
        int j = (int)utt4_rng_bound(rng, (uint32_t)(i + 1));
        int tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp;
    }
    uint64_t h[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    int idx = 0;
    for (int p = 0; p < np; p++) {
        for (int k = 0; k < hs; k++) h[p] |= (1ULL << deck[idx++]);
    }
    /* If trump_indicator_card requested as -2 sentinel (meaning random face-up card from stub): */
    if (rr.trump_indicator_card == -2 && idx < nd) {
        int8_t old_tr = rr.trump_suit;
        int ind = deck[idx];
        rr.trump_indicator_card = (int8_t)ind;
        rr.trump_suit = (int8_t)(ind / 13);
        if (old_tr >= 0 && rr.broken_suit == old_tr) {
            rr.broken_suit = rr.trump_suit;
        }
    }
    int st = (int)utt4_rng_bound(rng, (uint32_t)np);
    utt4_reset_from_hands(s, &rr, h, st);
}

/* ---- Exact Universal Reward Engine (Base + Moon + All 5 Clause Types + Multipliers) ---- */

static inline void utt4_compute_rewards(const UTT4State *s, float out[4]) {
    const TrickRulesV4 *R = &s->rules;
    int np = (int)R->num_players;
    float raw[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    /* 1. Base Score (card_val + trick_val, with moon flip if triggered) */
    if (s->moon_shooter >= 0 && s->moon_shooter < np && !R->team_mode) {
        int ms = (int)s->moon_shooter;
        if (R->neg_mass > 1e-6f) {
            for (int p = 0; p < np; p++) {
                raw[p] = s->pos_score[p] + (float)s->tricks_won[p] * R->trick_val
                       + ((p == ms) ? 0.0f : -R->neg_mass);
            }
        } else {
            for (int p = 0; p < np; p++) {
                raw[p] = s->pos_score[p] + ((p == ms) ? 0.0f : (float)R->hand_size * R->trick_val);
            }
        }
    } else {
        for (int p = 0; p < np; p++) {
            raw[p] = s->card_score[p] + (float)s->tricks_won[p] * R->trick_val;
        }
    }

    /* Pool base scores for 2v2 teams before applying team-level clauses */
    float score[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (R->team_mode) {
        float t0 = raw[0] + raw[2];
        float t1 = raw[1] + raw[3];
        score[0] = score[2] = t0;
        score[1] = score[3] = t1;
    } else {
        for (int p = 0; p < np; p++) score[p] = raw[p];
    }

    /* Helper counts (pooled by team when team_mode==1, else per seat) */
    uint64_t cap_unit[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    int trk_unit[4] = { 0, 0, 0, 0 };
    if (R->team_mode) {
        cap_unit[0] = cap_unit[2] = s->captured_by[0] | s->captured_by[2];
        cap_unit[1] = cap_unit[3] = s->captured_by[1] | s->captured_by[3];
        trk_unit[0] = trk_unit[2] = (int)s->tricks_won[0] + (int)s->tricks_won[2];
        trk_unit[1] = trk_unit[3] = (int)s->tricks_won[1] + (int)s->tricks_won[3];
    } else {
        for (int p = 0; p < np; p++) {
            cap_unit[p] = s->captured_by[p];
            trk_unit[p] = (int)s->tricks_won[p];
        }
    }

    /* 2. Additive Clauses First */
    float mult_acc[4] = { 1.0f, 1.0f, 1.0f, 1.0f };

    for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
        const UTT4Clause *cl = &R->clauses[k];
        if (cl->type == UTT4_CLAUSE_NONE) continue;

        if (cl->type == UTT4_CLAUSE_SET_BONUS) {
            for (int p = 0; p < np; p++) {
                int cnt = __builtin_popcountll(cap_unit[p] & cl->card_mask);
                if (cnt >= (int)cl->threshold) {
                    if (cl->is_mult) mult_acc[p] *= cl->value;
                    else score[p] += cl->value;
                }
            }
        } else if (cl->type == UTT4_CLAUSE_TRICK_PARITY) {
            if (s->done) {
                for (int p = 0; p < np; p++) {
                    if ((trk_unit[p] & 1) == (int)(cl->threshold & 1)) {
                        if (cl->is_mult) mult_acc[p] *= cl->value;
                        else score[p] += cl->value;
                    }
                }
            }
        } else if (cl->type == UTT4_CLAUSE_LAST_TRICK) {
            int ltw = (int)s->last_trick_winner;
            if (ltw >= 0 && ltw < np) {
                for (int p = 0; p < np; p++) {
                    int won = R->team_mode ? ((p & 1) == (ltw & 1)) : (p == ltw);
                    if (won) {
                        if (cl->is_mult) mult_acc[p] *= cl->value;
                        else score[p] += cl->value;
                    }
                }
            }
        } else if (cl->type == UTT4_CLAUSE_CONTRACT_EXACT) {
            if (s->done) {
                if (R->team_mode) {
                    for (int tm = 0; tm < 2; tm++) {
                        int p0 = tm, p1 = tm + 2;
                        if (R->bids[p0] < 0 && R->bids[p1] < 0) continue;
                        int tb = (R->bids[p0] > 0 ? R->bids[p0] : 0) + (R->bids[p1] > 0 ? R->bids[p1] : 0);
                        int diff = trk_unit[p0] - tb;
                        if (diff < 0) diff = -diff;
                        float delta = (diff == 0)
                            ? (cl->value + cl->per_trick * (float)tb)
                            : (-cl->penalty_per_off * (float)diff);
                        score[p0] += delta;
                        score[p1] += delta;
                    }
                } else {
                    for (int p = 0; p < np; p++) {
                        int b = (int)R->bids[p];
                        if (b < 0) continue;
                        int diff = (int)s->tricks_won[p] - b;
                        if (diff < 0) diff = -diff;
                        float delta = (diff == 0)
                            ? (cl->value + cl->per_trick * (float)b)
                            : (-cl->penalty_per_off * (float)diff);
                        score[p] += delta;
                    }
                }
            }
        } else if (cl->type == UTT4_CLAUSE_CONTRACT_MIN) {
            if (s->done) {
                if (R->team_mode) {
                    /* Spades 2v2: team contract for non-NIL bids + individual NIL (+/-) added to team score! */
                    for (int tm = 0; tm < 2; tm++) {
                        int p0 = tm, p1 = tm + 2;
                        int b0 = (int)R->bids[p0], b1 = (int)R->bids[p1];
                        if (b0 < 0 && b1 < 0) continue;
                        float delta = 0.0f;
                        int team_bid = 0;
                        int team_trk = 0;
                        if (b0 == 0) {
                            delta += (s->tricks_won[p0] == 0) ? cl->bag_or_nil : -cl->bag_or_nil;
                        } else if (b0 > 0) {
                            team_bid += b0;
                            team_trk += (int)s->tricks_won[p0];
                        }
                        if (b1 == 0) {
                            delta += (s->tricks_won[p1] == 0) ? cl->bag_or_nil : -cl->bag_or_nil;
                        } else if (b1 > 0) {
                            team_bid += b1;
                            team_trk += (int)s->tricks_won[p1];
                        }
                        if (team_bid > 0) {
                            if (team_trk >= team_bid) {
                                delta += cl->value + cl->per_trick * (float)team_bid
                                       - cl->bag_penalty * (float)(team_trk - team_bid);
                            } else {
                                delta -= cl->penalty_per_off * (float)team_bid;
                            }
                        }
                        score[p0] += delta;
                        score[p1] += delta;
                    }
                } else {
                    for (int p = 0; p < np; p++) {
                        int b = (int)R->bids[p];
                        if (b < 0) continue;
                        int tw = (int)s->tricks_won[p];
                        float delta = 0.0f;
                        if (b == 0 && cl->bag_or_nil > 1e-6f) {
                            delta = (tw == 0) ? cl->bag_or_nil : -cl->bag_or_nil;
                        } else if (tw >= b) {
                            delta = cl->value + cl->per_trick * (float)b
                                  - cl->bag_penalty * (float)(tw - b);
                        } else {
                            delta = -cl->penalty_per_off * (float)(b > 0 ? b : 1);
                        }
                        score[p] += delta;
                    }
                }
            }
        }
    }

    /* 3. Multiplicative Clauses Second (safe clamp [-4.0, +4.0]) + Normalize to [-1.0, +1.0] */
    float inv_sc = 1.0f / R->reward_scale;
    for (int p = 0; p < 4; p++) {
        if (p >= np) {
            out[p] = 0.0f;
            continue;
        }
        float m = mult_acc[p];
        if (m > 4.0f) m = 4.0f;
        if (m < -4.0f) m = -4.0f;
        float v = (score[p] * m) * inv_sc;
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        out[p] = v;
    }
}

static inline void utt4_step_one(UTT4State *s, int action) {
    if (s->done) return;
    int p = (int)s->current_player;
    int np = (int)s->rules.num_players;
    uint64_t bit = 1ULL << action;
    const TrickRulesV4 *R = &s->rules;

    if (s->phase == 1) {
        s->pending_pass[p] |= bit;
        int picked = __builtin_popcountll(s->pending_pass[p]);
        if (picked >= (int)R->pass_count) {
            if (p + 1 < np) {
                s->current_player = (uint8_t)(p + 1);
            } else {
                utt4_finish_pass_swap(s);
            }
        }
        return;
    }

    int suit = action / 13;
    if (s->trick_len > 0) {
        int led_suit = (int)s->trick_cards[0] / 13;
        if (suit != led_suit) {
            s->voids[p] |= (uint8_t)(1u << led_suit);
        }
    }

    s->hands[p] &= ~bit;
    s->played |= bit;
    {
        uint8_t fl = 0u;
        if (s->trick_len == 0) {
            fl |= 1u; /* played_as_lead */
        } else {
            int lsu = (int)s->trick_cards[0] / 13;
            if (suit != lsu && (R->trump_suit < 0 || suit != (int)R->trump_suit)) fl |= 2u; /* offsuit_discard */
        }
        s->card_trick_idx[action] = (uint8_t)(s->trick_index + 1);
        s->card_flags[action] = fl;
    }
    s->trick_players[s->trick_len] = (uint8_t)p;
    s->trick_cards[s->trick_len] = (uint8_t)action;
    s->trick_len++;

    if (s->ply < 52) {
        s->hist_player[s->ply] = (uint8_t)p;
        s->hist_card[s->ply] = (uint8_t)action;
        s->ply++;
    }

    if (R->broken_suit >= 0 && suit == (int)R->broken_suit) {
        s->suit_broken = 1;
    }

    if ((int)s->trick_len == np) {
        int win_i = utt4_trick_winner_idx(s);
        int winner = (int)s->trick_players[win_i];
        float c_sum = 0.0f, n_sum = 0.0f, p_sum = 0.0f;
        uint64_t trick_mask = 0ULL;
        for (int i = 0; i < np; i++) {
            int tc = (int)s->trick_cards[i];
            int tp = (int)s->trick_players[i];
            s->completed_by[tp] |= (1ULL << tc);
            trick_mask |= (1ULL << tc);
            float v = R->card_val[tc];
            c_sum += v;
            if (v < -1e-6f) n_sum += -v;
            else if (v > 1e-6f) p_sum += v;
        }
        {
            int wc = (int)s->trick_cards[win_i];
            s->card_flags[wc] |= 4u; /* won_its_trick */
            float st_val = (c_sum + R->trick_val) / (R->reward_scale > 1e-5f ? R->reward_scale : 1.0f);
            if (st_val > 1.0f) st_val = 1.0f; else if (st_val < -1.0f) st_val = -1.0f;
            for (int ii = 0; ii < np; ii++) {
                s->card_trick_stakes[(int)s->trick_cards[ii]] = st_val;
            }
        }
        s->captured_by[winner] |= trick_mask;
        s->card_score[winner] += c_sum;
        s->neg_score[winner] += n_sum;
        s->pos_score[winner] += p_sum;
        s->tricks_won[winner]++;
        s->trick_len = 0;
        s->trick_index++;
        s->current_player = (uint8_t)winner;
        s->trick_leader = (uint8_t)winner;

        if (s->trick_index >= R->hand_size) {
            s->done = 1;
            s->last_trick_winner = (int8_t)winner;
            if (R->moon_mode && !R->team_mode) {
                if (R->neg_mass > 1e-6f) {
                    for (int q = 0; q < np; q++) {
                        if (s->neg_score[q] >= R->neg_mass - 1e-4f) {
                            s->moon_shooter = (int8_t)q;
                            break;
                        }
                    }
                } else if (R->trick_val < -1e-6f) {
                    for (int q = 0; q < np; q++) {
                        if (s->tricks_won[q] == R->hand_size) {
                            s->moon_shooter = (int8_t)q;
                            break;
                        }
                    }
                }
            }
        }
    } else {
        s->current_player = (uint8_t)utt4_next_seat(p, np);
    }
}

/* ---- Observation Builder ---- */

static inline void utt4_obs_from_state(const UTT4State *s, int seat, UTT4Obs *obs) {
    memset(obs, 0, sizeof(UTT4Obs));
    obs->rules = s->rules;
    obs->my_hand = s->hands[seat];
    obs->played = s->played;
    int np = (int)s->rules.num_players;
    for (int p = 0; p < np; p++) {
        obs->completed_by[p] = s->completed_by[p];
        obs->captured_by[p] = s->captured_by[p];
        obs->card_score[p] = s->card_score[p];
        obs->neg_score[p] = s->neg_score[p];
        obs->pos_score[p] = s->pos_score[p];
        obs->tricks_won[p] = s->tricks_won[p];
        obs->hand_sizes[p] = (uint8_t)__builtin_popcountll(s->hands[p]);
        obs->voids[p] = s->voids[p];
    }
    obs->trick_len = s->trick_len;
    for (int i = 0; i < (int)s->trick_len; i++) {
        obs->trick_players[i] = s->trick_players[i];
        obs->trick_cards[i] = s->trick_cards[i];
    }
    obs->player = (uint8_t)seat;
    obs->trick_leader = s->trick_leader;
    obs->starter = s->starter;
    obs->trick_index = s->trick_index;
    obs->suit_broken = s->suit_broken;
    obs->phase = s->phase;
    obs->pending_pass = s->pending_pass[seat];
    obs->passed_mask = s->passed_cards[seat];
    obs->received_mask = s->received_cards[seat];
    obs->last_trick_winner = s->last_trick_winner;
    memcpy(obs->card_trick_idx, s->card_trick_idx, 52);
    memcpy(obs->card_flags, s->card_flags, 52);
    memcpy(obs->card_trick_stakes, s->card_trick_stakes, 52 * sizeof(float));
    if (s->phase == 0 && s->rules.pass_count > 0 && s->rules.pass_direction != 0 && s->passed_cards[seat] != 0ULL) {
        obs->pinned_seat = (int8_t)utt4_pass_target_seat(seat, s->rules.pass_direction, np);
        obs->pinned_mask = s->passed_cards[seat];
    } else {
        obs->pinned_seat = -1;
        obs->pinned_mask = 0ULL;
    }
}

/* ---- Belief-Guided Determinizer (2-4p, H=1..13, undealt stub, indicator, voids, pinned passes) ---- */

typedef struct {
    int me;
    int np;
    int n_opps;          /* np - 1 (1, 2, or 3) */
    int opp_seats[3];    /* relative offsets +1, +2, +3 mapped to absolute seats */
    int need[4];         /* 0..n_opps-1 = opp remaining hand slots, slot 3 = undealt stub slots */
    uint8_t opp_voids[3];
    uint64_t pinned_opp[3];
    int pool_cards[52];
    int pool_len;
} UTT4DetSpec;

static void utt4_build_det_spec(const UTT4Obs *obs, UTT4DetSpec *sp) {
    memset(sp, 0, sizeof(UTT4DetSpec));
    int np = (int)obs->rules.num_players;
    int me = (int)obs->player;
    sp->me = me;
    sp->np = np;
    sp->n_opps = np - 1;

    uint64_t known = obs->my_hand | obs->played;
    if (obs->rules.trump_indicator_card >= 0 && obs->rules.trump_indicator_card < 52) {
        known |= (1ULL << (int)obs->rules.trump_indicator_card);
    }

    int total_opp_need = 0;
    for (int k = 0; k < sp->n_opps; k++) {
        int s_abs = utt4_abs_from_rel(me, k + 1, np);
        sp->opp_seats[k] = s_abs;
        sp->opp_voids[k] = obs->voids[s_abs];
        int nd = (int)obs->hand_sizes[s_abs];
        uint64_t pin = 0ULL;
        if (obs->pinned_seat == s_abs && obs->pinned_mask) {
            pin = obs->pinned_mask & ~known;
            int pc = __builtin_popcountll(pin);
            if (pc <= nd) {
                nd -= pc;
                known |= pin;
            } else {
                pin = 0ULL;
            }
        }
        sp->pinned_opp[k] = pin;
        sp->need[k] = nd;
        total_opp_need += nd;
    }

    uint64_t rem = UTT4_FULL_DECK & ~known;
    int n_rem = 0;
    while (rem) {
        int c = __builtin_ctzll(rem); rem &= (rem - 1ULL);
        sp->pool_cards[n_rem++] = c;
    }
    sp->pool_len = n_rem;
    sp->need[3] = n_rem - total_opp_need;
    if (sp->need[3] < 0) sp->need[3] = 0;
}

static int utt4_determinize_one(
    const UTT4Obs *obs,
    const UTT4DetSpec *sp,
    const float *belief_probs, /* NULL or 52x4 [rel+1, rel+2, rel+3, undealt] */
    UTT4State *sim,
    UTT4Rng *rng
) {
    int n = sp->pool_len;
    int need_orig[4] = { sp->need[0], sp->need[1], sp->need[2], sp->need[3] };
    uint64_t assign_opp[3] = { sp->pinned_opp[0], sp->pinned_opp[1], sp->pinned_opp[2] };

    int ok = (n == 0) ? 1 : 0;
    int cards[52];

    for (int attempt = 0; attempt < 64 && !ok; attempt++) {
        int rem_need[4] = { need_orig[0], need_orig[1], need_orig[2], need_orig[3] };
        uint64_t tmp_opp[3] = { sp->pinned_opp[0], sp->pinned_opp[1], sp->pinned_opp[2] };
        int use_belief = (belief_probs != NULL && attempt < 24) ? 1 : 0;

        for (int i = 0; i < n; i++) cards[i] = sp->pool_cards[i];
        /* Shuffle cards, then put void-constrained cards first so backtracking rarely fails! */
        for (int i = n - 1; i > 0; i--) {
            int j = (int)utt4_rng_bound(rng, (uint32_t)(i + 1));
            int t = cards[i]; cards[i] = cards[j]; cards[j] = t;
        }
        /* Insertion-sort by ascending number of allowed owners (most constrained first) */
        int prio[52];
        for (int i = 0; i < n; i++) {
            int su_bit = 1 << (cards[i] / 13);
            int allowed = (rem_need[3] > 0) ? 1 : 0;
            for (int k = 0; k < sp->n_opps; k++) {
                if (!(sp->opp_voids[k] & su_bit)) allowed++;
            }
            prio[i] = allowed;
        }
        for (int i = 1; i < n; i++) {
            int kc = cards[i], kp = prio[i], j = i - 1;
            while (j >= 0 && prio[j] > kp) {
                cards[j + 1] = cards[j];
                prio[j + 1] = prio[j];
                j--;
            }
            cards[j + 1] = kc;
            prio[j + 1] = kp;
        }

        int failed = 0;
        for (int i = 0; i < n; i++) {
            int c = cards[i];
            int su_bit = 1 << (c / 13);
            double w[4] = { 0.0, 0.0, 0.0, 0.0 };
            double wsum = 0.0;
            for (int k = 0; k < sp->n_opps; k++) {
                if (rem_need[k] > 0 && !(sp->opp_voids[k] & su_bit)) {
                    double bp = use_belief ? ((double)belief_probs[c * 4 + k] + 0.03) : 1.0;
                    w[k] = bp * (double)rem_need[k];
                    wsum += w[k];
                }
            }
            if (rem_need[3] > 0) {
                double bp = use_belief ? ((double)belief_probs[c * 4 + 3] + 0.03) : 1.0;
                w[3] = bp * (double)rem_need[3];
                wsum += w[3];
            }
            if (wsum <= 1e-12) { failed = 1; break; }
            double u = utt4_rng_uniform(rng) * wsum;
            int pick = -1;
            for (int k = 0; k < 4; k++) {
                if (w[k] > 0.0) {
                    u -= w[k];
                    pick = k;
                    if (u <= 0.0) break;
                }
            }
            if (pick < 0) { failed = 1; break; }
            rem_need[pick]--;
            if (pick < 3) tmp_opp[pick] |= (1ULL << c);
        }
        if (!failed) {
            for (int k = 0; k < sp->n_opps; k++) assign_opp[k] = tmp_opp[k];
            ok = 1;
        }
    }

    if (!ok) {
        /* Fallback ignoring voids if constraints were inconsistent */
        int rem_need[4] = { need_orig[0], need_orig[1], need_orig[2], need_orig[3] };
        for (int i = 0; i < n; i++) cards[i] = sp->pool_cards[i];
        for (int i = n - 1; i > 0; i--) {
            int j = (int)utt4_rng_bound(rng, (uint32_t)(i + 1));
            int t = cards[i]; cards[i] = cards[j]; cards[j] = t;
        }
        int ci = 0;
        for (int k = 0; k < sp->n_opps; k++) {
            assign_opp[k] = sp->pinned_opp[k];
            for (int j = 0; j < rem_need[k] && ci < n; j++) assign_opp[k] |= (1ULL << cards[ci++]);
        }
    }

    memset(sim, 0, sizeof(UTT4State));
    sim->rules = obs->rules;
    utt4_finalize_rules(&sim->rules);
    sim->hands[sp->me] = obs->my_hand;
    for (int k = 0; k < sp->n_opps; k++) sim->hands[sp->opp_seats[k]] = assign_opp[k];
    sim->played = obs->played;
    for (int p = 0; p < sp->np; p++) {
        sim->completed_by[p] = obs->completed_by[p];
        sim->captured_by[p] = obs->captured_by[p];
        sim->card_score[p] = obs->card_score[p];
        sim->neg_score[p] = obs->neg_score[p];
        sim->pos_score[p] = obs->pos_score[p];
        sim->tricks_won[p] = obs->tricks_won[p];
        sim->voids[p] = obs->voids[p];
    }
    sim->trick_len = obs->trick_len;
    for (int i = 0; i < (int)obs->trick_len; i++) {
        sim->trick_players[i] = obs->trick_players[i];
        sim->trick_cards[i] = obs->trick_cards[i];
    }
    sim->current_player = obs->player;
    sim->trick_leader = obs->trick_leader;
    sim->starter = obs->starter;
    sim->trick_index = obs->trick_index;
    sim->suit_broken = obs->suit_broken;
    sim->phase = obs->phase;
    sim->pending_pass[sp->me] = obs->pending_pass;
    sim->passed_cards[sp->me] = obs->passed_mask;
    sim->received_cards[sp->me] = obs->received_mask;
    sim->moon_shooter = -1;
    sim->last_trick_winner = obs->last_trick_winner;
    memcpy(sim->card_trick_idx, obs->card_trick_idx, 52);
    memcpy(sim->card_flags, obs->card_flags, 52);
    memcpy(sim->card_trick_stakes, obs->card_trick_stakes, 52 * sizeof(float));
    return 1;
}

/* ---- Exact Universal PIMC Max^n Endgame Solver (2-4p, H=1..13, all clauses!) ---- */

typedef struct {
    int nodes;
    int budget;
} UTT4MaxnCtx;

static void utt4_maxn_rec(const UTT4State *s, UTT4MaxnCtx *ctx, float out_val[4]) {
    if (s->done) {
        utt4_compute_rewards(s, out_val);
        return;
    }
    if (ctx->nodes >= ctx->budget) {
        utt4_compute_rewards(s, out_val);
        return;
    }
    ctx->nodes++;

    uint64_t lm = utt4_legal_mask(s);
    if (!lm) {
        utt4_compute_rewards(s, out_val);
        return;
    }
    int mover = (int)s->current_player;
    int best_set = 0;
    float best_v[4] = { -1e9f, -1e9f, -1e9f, -1e9f };

    uint64_t m = lm;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        UTT4State nxt = *s;
        utt4_step_one(&nxt, c);
        float cv[4];
        utt4_maxn_rec(&nxt, ctx, cv);
        if (!best_set || cv[mover] > best_v[mover]) {
            best_set = 1;
            memcpy(best_v, cv, 4 * sizeof(float));
        }
    }
    memcpy(out_val, best_v, 4 * sizeof(float));
}

int c_utt4_pimc_maxn_act(
    const UTT4Obs *obs,
    const float *belief_probs, /* NULL or 52x4 */
    int num_worlds,
    int node_budget,
    uint64_t seed
) {
    UTT4DetSpec sp;
    utt4_build_det_spec(obs, &sp);
    UTT4Rng rng;
    utt4_rng_seed(&rng, seed);

    UTT4State sim;
    if (!utt4_determinize_one(obs, &sp, belief_probs, &sim, &rng)) return -1;
    uint64_t lm = utt4_legal_mask(&sim);
    if (!lm) return -1;
    if (__builtin_popcountll(lm) == 1) return __builtin_ctzll(lm);

    int me = (int)obs->player;
    double totals[52];
    memset(totals, 0, sizeof(totals));
    int per_world_budget = (num_worlds > 0) ? (node_budget / num_worlds) : node_budget;
    if (per_world_budget < 200) per_world_budget = 200;

    for (int w = 0; w < num_worlds; w++) {
        if (w > 0 && !utt4_determinize_one(obs, &sp, belief_probs, &sim, &rng)) continue;
        uint64_t m = lm;
        while (m) {
            int c = __builtin_ctzll(m); m &= (m - 1ULL);
            UTT4State nxt = sim;
            utt4_step_one(&nxt, c);
            UTT4MaxnCtx ctx = { 0, per_world_budget };
            float cv[4];
            utt4_maxn_rec(&nxt, &ctx, cv);
            totals[c] += (double)cv[me];
        }
    }
    int best_c = __builtin_ctzll(lm);
    double best_s = -1e18;
    uint64_t m = lm;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        if (totals[c] > best_s) { best_s = totals[c]; best_c = c; }
    }
    return best_c;
}

/* ---- Suit- & Rank-Power-Invariant Feature Encoders (V, P, Clauses, Global) ---- */

static inline int utt4_card_beats_cur_winner(
    const UTT4State *s, int c, int led_su, int win_is_tr, int win_pw
) {
    int su = c / 13;
    int pw = (int)s->rules.card_power[c];
    int tr = (int)s->rules.trump_suit;
    int is_tr = (tr >= 0 && su == tr) ? 1 : 0;
    if (win_is_tr) return (is_tr && pw > win_pw) ? 1 : 0;
    return (is_tr || (su == led_su && pw > win_pw)) ? 1 : 0;
}

static void utt4_encode_global_and_clauses(
    const UTT4State *s,
    int ref,
    float out_g[UTT4_VG_DIM],
    float out_cl[UTT4_MAX_CLAUSES * UTT4_CL_DIM]
) {
    memset(out_g, 0, UTT4_VG_DIM * sizeof(float));
    memset(out_cl, 0, UTT4_MAX_CLAUSES * UTT4_CL_DIM * sizeof(float));

    const TrickRulesV4 *R = &s->rules;
    int np = (int)R->num_players;
    int hs = (int)R->hand_size;
    float inv_h = 1.0f / (float)(hs > 0 ? hs : 1);
    float inv_sc = 1.0f / R->reward_scale;

    int neg_holders = 0;
    float neg_taken_sum = 0.0f;
    for (int off = 0; off < np; off++) {
        int seat = utt4_abs_from_rel(ref, off, np);
        out_g[0 + off] = (s->card_score[seat] + (float)s->tricks_won[seat] * R->trick_val) * inv_sc;
        out_g[4 + off] = s->neg_score[seat] * inv_sc;
        out_g[8 + off] = s->pos_score[seat] * inv_sc;
        out_g[12 + off] = (float)s->tricks_won[seat] * inv_h;
        int has_neg = 0;
        if (R->neg_mass > 1e-6f) {
            if (s->neg_score[seat] > 1e-6f) has_neg = 1;
            neg_taken_sum += s->neg_score[seat];
        } else if (R->trick_val < -1e-6f) {
            if (s->tricks_won[seat] > 0) has_neg = 1;
        }
        if (has_neg) {
            out_g[16 + off] = 1.0f;
            neg_holders++;
        }
    }
    out_g[20] = ((float)hs * R->trick_val) * inv_sc;
    out_g[21] = R->neg_mass * inv_sc;
    out_g[22] = (R->trump_suit >= 0 && R->trump_suit < 4) ? 1.0f : 0.0f;
    out_g[23] = R->must_trump_if_void ? 1.0f : 0.0f;
    out_g[24] = R->must_overtrump ? 1.0f : 0.0f;
    out_g[25] = (R->broken_suit >= 0 && R->broken_suit < 4) ? 1.0f : 0.0f;
    out_g[26] = s->suit_broken ? 1.0f : 0.0f;
    out_g[27] = R->first_trick_no_penalty ? 1.0f : 0.0f;
    out_g[28] = R->team_mode ? 1.0f : 0.0f;
    out_g[29] = R->moon_mode ? 1.0f : 0.0f;
    out_g[30] = (R->moon_mode && !R->team_mode && neg_holders >= 2) ? 1.0f : 0.0f;
    out_g[31] = (hs > 1) ? ((float)s->trick_index / (float)(hs - 1)) : 0.0f;
    out_g[32] = (np > 1) ? ((float)s->trick_len / (float)(np - 1)) : 0.0f;

    float tn = (R->trick_val < -1e-6f) ? -R->trick_val : 0.0f;
    float tp = (R->trick_val >  1e-6f) ?  R->trick_val : 0.0f;
    float tt = R->trick_val;
    if (s->trick_len > 0) {
        int w_idx = utt4_trick_winner_idx(s);
        int w_seat = (int)s->trick_players[w_idx];
        int roff = utt4_rel_offset(w_seat, ref, np);
        if (roff >= 1 && roff <= 3) out_g[32 + roff] = 1.0f;
        for (int i = 0; i < (int)s->trick_len; i++) {
            float v = R->card_val[s->trick_cards[i]];
            tt += v;
            if (v < -1e-6f) tn += -v;
            else if (v > 1e-6f) tp += v;
        }
    }
    out_g[36] = tn * inv_sc;
    out_g[37] = tp * inv_sc;
    out_g[38] = tt * inv_sc;
    float rem_neg = R->neg_mass - neg_taken_sum;
    out_g[39] = ((rem_neg > 0.0f) ? rem_neg : 0.0f) * inv_sc;
    out_g[40] = (R->trick_val >  1e-6f) ? 1.0f : 0.0f;
    out_g[41] = (R->trick_val < -1e-6f) ? 1.0f : 0.0f;
    out_g[42] = (tt >  1e-6f) ? 1.0f : 0.0f;
    out_g[43] = (tt < -1e-6f) ? 1.0f : 0.0f;

    /* Phase 3 universal descriptors */
    out_g[44] = (float)np * 0.25f;
    for (int off = 1; off <= 3; off++) out_g[44 + off] = (off < np) ? 1.0f : 0.0f;
    out_g[48] = (float)hs / 13.0f;
    out_g[49] = (float)(52 - np * hs) / 52.0f;
    out_g[50] = (float)R->pass_count * 0.25f;
    out_g[51] = R->has_contract ? 1.0f : 0.0f;
    out_g[52] = R->has_combo_or_parity ? 1.0f : 0.0f;
    out_g[53] = R->screw_dealer ? 1.0f : 0.0f;
    out_g[54] = ((int)s->trick_index >= hs - 1) ? 1.0f : 0.0f;
    out_g[55] = (s->phase == 1) ? 1.0f : 0.0f;
    /* Pass target relative offset (1=Left, 2=Across, 3=Right) so PassHead & BeliefHead know who gets passed cards! */
    if (R->pass_count > 0 && R->pass_direction != 0) {
        int pt_seat = utt4_pass_target_seat(ref, R->pass_direction, np);
        int pt_rel = utt4_rel_offset(pt_seat, ref, np);
        if (pt_rel >= 1 && pt_rel <= 3) out_g[55 + pt_rel] = 1.0f;
    }
    /* Current player relative to ref (0..3) so V knows who leads Trick 0 / Passing / Bidding! */
    if (!s->done) {
        int cp_rel = utt4_rel_offset((int)s->current_player, ref, np);
        if (cp_rel >= 0 && cp_rel < 4) out_g[59 + cp_rel] = 1.0f;
    }
    /* Explicit 2v2 partner-pass helper bit */
    out_g[63] = (R->team_mode && R->pass_count > 0 && R->pass_direction == 2) ? 1.0f : 0.0f;

    /* Encode up to 4 Clause Tokens */
    uint64_t unplayed_mask = UTT4_FULL_DECK & ~s->played;
    if (R->trump_indicator_card >= 0 && R->trump_indicator_card < 52) {
        unplayed_mask &= ~(1ULL << (int)R->trump_indicator_card);
    }
    int tricks_rem = hs - (int)s->trick_index;
    if (tricks_rem < 0) tricks_rem = 0;

    for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
        const UTT4Clause *cl = &R->clauses[k];
        float *cr = out_cl + k * UTT4_CL_DIM;
        int tp_id = (cl->type <= 5) ? (int)cl->type : 0;
        cr[tp_id] = 1.0f;
        if (tp_id == UTT4_CLAUSE_NONE) continue;

        if (tp_id == UTT4_CLAUSE_CONTRACT_EXACT || tp_id == UTT4_CLAUSE_CONTRACT_MIN) {
            cr[6] = cl->per_trick * inv_sc;
            cr[7] = cl->value * inv_sc;
            cr[8] = cl->bag_penalty * inv_sc;
        } else {
            cr[6] = cl->is_mult ? 1.0f : 0.0f;
            cr[7] = cl->is_mult ? ((cl->value - 1.0f) / 3.0f) : (cl->value * inv_sc);
            cr[8] = (tp_id == UTT4_CLAUSE_TRICK_PARITY) ? (float)(cl->threshold & 1) : ((float)cl->threshold / 13.0f);
        }
        cr[9] = cl->penalty_per_off * inv_sc;
        cr[10] = cl->bag_or_nil * inv_sc;

        if (tp_id == UTT4_CLAUSE_SET_BONUS) {
            int rem_m = __builtin_popcountll(unplayed_mask & cl->card_mask);
            cr[11] = (float)rem_m / 13.0f;
            float inv_th = 1.0f / (float)(cl->threshold > 0 ? cl->threshold : 1);
            for (int off = 0; off < np; off++) {
                int seat = utt4_abs_from_rel(ref, off, np);
                uint64_t cap = R->team_mode ? (s->captured_by[seat] | s->captured_by[seat ^ 2]) : s->captured_by[seat];
                int cnt = __builtin_popcountll(cap & cl->card_mask);
                float prog = (float)cnt * inv_th;
                cr[12 + off] = (prog > 2.0f) ? 2.0f : prog;
                cr[16 + off] = (cnt >= (int)cl->threshold) ? 1.0f : 0.0f;
                cr[20 + off] = (cnt + rem_m >= (int)cl->threshold) ? 1.0f : 0.0f;
            }
        } else if (tp_id == UTT4_CLAUSE_TRICK_PARITY) {
            cr[11] = (float)tricks_rem * inv_h;
            for (int off = 0; off < np; off++) {
                int seat = utt4_abs_from_rel(ref, off, np);
                int tw = R->team_mode ? ((int)s->tricks_won[seat] + (int)s->tricks_won[seat ^ 2]) : (int)s->tricks_won[seat];
                cr[12 + off] = ((tw & 1) == (int)(cl->threshold & 1)) ? 1.0f : 0.0f;
                cr[16 + off] = (float)tw * inv_h;
                cr[20 + off] = 1.0f;
            }
        } else if (tp_id == UTT4_CLAUSE_LAST_TRICK) {
            cr[11] = (float)tricks_rem * inv_h;
            for (int off = 0; off < np; off++) {
                cr[12 + off] = ((int)s->trick_index >= hs - 1) ? 1.0f : 0.0f;
            }
        } else if (tp_id == UTT4_CLAUSE_CONTRACT_EXACT || tp_id == UTT4_CLAUSE_CONTRACT_MIN) {
            cr[11] = (float)tricks_rem * inv_h;
            for (int off = 0; off < np; off++) {
                int seat = utt4_abs_from_rel(ref, off, np);
                int b = (int)R->bids[seat];
                if (b < 0) continue;
                int tw = (int)s->tricks_won[seat];
                if (R->team_mode) {
                    int p2 = seat ^ 2;
                    int b2 = (int)R->bids[p2];
                    if (tp_id == UTT4_CLAUSE_CONTRACT_EXACT) {
                        b = (b > 0 ? b : 0) + (b2 > 0 ? b2 : 0);
                        tw += (int)s->tricks_won[p2];
                    } else if (b > 0 && b2 > 0) {
                        b += b2;
                        tw += (int)s->tricks_won[p2];
                    }
                }
                cr[12 + off] = (float)b * inv_h;
                cr[16 + off] = (float)(b - tw) * inv_h; /* >0 need more, 0 exact, <0 over! */
                cr[20 + off] = (R->bids[seat] == 0) ? 1.0f : 0.0f; /* NIL indicator */
            }
        }
    }
}

/* Omniscient V Encoder -> (52x24, 4x18, 56, 4x24) */
static void utt4_encode_v_one(
    const UTT4State *s,
    int ref,
    float out_c[52 * UTT4_VC_DIM],
    float out_s[4 * UTT4_VS_DIM],
    float out_g[UTT4_VG_DIM],
    float out_cl[UTT4_MAX_CLAUSES * UTT4_CL_DIM]
) {
    memset(out_c, 0, 52 * UTT4_VC_DIM * sizeof(float));
    memset(out_s, 0, 4 * UTT4_VS_DIM * sizeof(float));
    utt4_encode_global_and_clauses(s, ref, out_g, out_cl);

    const TrickRulesV4 *R = &s->rules;
    int np = (int)R->num_players;
    int hs = (int)R->hand_size;
    float inv12 = 1.0f / 12.0f;
    float inv_h = 1.0f / (float)(hs > 0 ? hs : 1);
    float inv_sc = 1.0f / R->reward_scale;

    int led_su = (s->trick_len > 0) ? ((int)s->trick_cards[0] / 13) : -1;
    int win_card = -1, win_is_tr = 0, win_pw = -1;
    if (s->trick_len > 0) {
        int wi = utt4_trick_winner_idx(s);
        win_card = (int)s->trick_cards[wi];
        win_is_tr = (R->trump_suit >= 0 && (win_card / 13) == (int)R->trump_suit) ? 1 : 0;
        win_pw = (int)R->card_power[win_card];
    }

    uint64_t all_hands = 0ULL;
    for (int p = 0; p < np; p++) all_hands |= s->hands[p];
    uint64_t cur_trick_mask = 0ULL;
    int trick_rel_of[52];
    memset(trick_rel_of, 0, sizeof(trick_rel_of));
    for (int i = 0; i < (int)s->trick_len; i++) {
        int tc = (int)s->trick_cards[i];
        int roff = utt4_rel_offset((int)s->trick_players[i], ref, np);
        cur_trick_mask |= (1ULL << tc);
        if (roff >= 1 && roff <= 3) trick_rel_of[tc] = roff;
    }

    int suit_max_pw[4] = { -1, -1, -1, -1 };
    for (int su = 0; su < 4; su++) {
        float *sr = out_s + su * UTT4_VS_DIM;
        if (su == (int)R->trump_suit) sr[0] = 1.0f;
        if (su == led_su) sr[1] = 1.0f;
        if (su == (int)R->broken_suit) sr[2] = 1.0f;

        uint64_t rem = all_hands & UTT4_SUIT_MASK[su];
        sr[3] = (float)__builtin_popcountll(rem) / 13.0f;
        float rneg = 0.0f, rpos = 0.0f;
        int mpw = -1;
        uint64_t m = rem;
        while (m) {
            int c = __builtin_ctzll(m); m &= (m - 1ULL);
            float v = R->card_val[c];
            if (v < -1e-6f) rneg += -v;
            else if (v > 1e-6f) rpos += v;
            int pw = (int)R->card_power[c];
            if (pw > mpw) mpw = pw;
        }
        suit_max_pw[su] = mpw;
        sr[4] = rneg * inv_sc;
        sr[5] = rpos * inv_sc;

        for (int off = 0; off < np; off++) {
            int seat = utt4_abs_from_rel(ref, off, np);
            uint64_t hsu = s->hands[seat] & UTT4_SUIT_MASK[su];
            int cnt = __builtin_popcountll(hsu);
            sr[6 + off] = (float)cnt * inv_h;
            if (cnt == 0) sr[10 + off] = 1.0f;
            if (mpw >= 0 && hsu) {
                uint64_t hm = hsu;
                while (hm) {
                    int c = __builtin_ctzll(hm); hm &= (hm - 1ULL);
                    if ((int)R->card_power[c] == mpw) { sr[14 + off] = 1.0f; break; }
                }
            }
        }
    }

    uint64_t active_mask = all_hands | cur_trick_mask;
    uint64_t am = active_mask;
    while (am) {
        int c = __builtin_ctzll(am); am &= (am - 1ULL);
        int su = c / 13;
        int pw = (int)R->card_power[c];
        float *cr = out_c + c * UTT4_VC_DIM;
        int in_hand_any = ((all_hands >> c) & 1ULL) ? 1 : 0;

        cr[0] = (float)pw * inv12;
        if (in_hand_any && suit_max_pw[su] >= 0 && pw == suit_max_pw[su]) cr[1] = 1.0f;
        int higher = 0;
        uint64_t rem = all_hands & UTT4_SUIT_MASK[su];
        while (rem) {
            int d = __builtin_ctzll(rem); rem &= (rem - 1ULL);
            if ((int)R->card_power[d] > pw) higher++;
        }
        cr[2] = (float)higher * inv12;

        float v = R->card_val[c];
        cr[3] = v * inv_sc;
        if (v < -1e-6f) cr[4] = 1.0f;
        else if (v > 1e-6f) cr[5] = 1.0f;
        if (su == (int)R->trump_suit) cr[6] = 1.0f;
        if (su == led_su) cr[7] = 1.0f;
        if (su == (int)R->broken_suit) cr[8] = 1.0f;

        for (int off = 0; off < np; off++) {
            int seat = utt4_abs_from_rel(ref, off, np);
            if ((s->hands[seat] >> c) & 1ULL) { cr[9 + off] = 1.0f; break; }
        }
        int troff = trick_rel_of[c];
        if (troff >= 1 && troff <= 3) cr[13 + (troff - 1)] = 1.0f;
        if (c == win_card) cr[16] = 1.0f;
        if (in_hand_any && s->trick_len > 0 && utt4_card_beats_cur_winner(s, c, led_su, win_is_tr, win_pw)) {
            cr[17] = 1.0f;
        }
        if (s->trick_index == 0 && s->trick_len == 0 && c == (int)R->forced_opening_card) {
            cr[18] = 1.0f;
        }
        cr[19] = 1.0f; /* active */
        for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
            if (R->clauses[k].type == UTT4_CLAUSE_SET_BONUS && ((R->clauses[k].card_mask >> c) & 1ULL)) {
                cr[20 + k] = 1.0f;
            }
        }
    }
    for (int c = 0; c < 52; c++) {
        if (s->card_trick_idx[c] > 0) {
            float *cr = out_c + c * UTT4_VC_DIM;
            uint8_t fl = s->card_flags[c];
            cr[24] = (float)s->card_trick_idx[c] * inv_h;
            cr[25] = (fl & 1u) ? 1.0f : 0.0f;
            cr[26] = (fl & 2u) ? 1.0f : 0.0f;
            cr[27] = (fl & 4u) ? 1.0f : 0.0f;
            cr[28] = s->card_trick_stakes[c];
        }
    }
}

/* Info-Set P Encoder -> (52x28, 4x16, 56, 4x24) (powers Policy + PassHead + BeliefHead!) */
static void utt4_encode_p_one(
    const UTT4State *s,
    int player,
    uint64_t lm,
    float out_c[52 * UTT4_PC_DIM],
    float out_s[4 * UTT4_PS_DIM],
    float out_g[UTT4_PG_DIM],
    float out_cl[UTT4_MAX_CLAUSES * UTT4_CL_DIM]
) {
    memset(out_c, 0, 52 * UTT4_PC_DIM * sizeof(float));
    memset(out_s, 0, 4 * UTT4_PS_DIM * sizeof(float));
    utt4_encode_global_and_clauses(s, player, out_g, out_cl);

    const TrickRulesV4 *R = &s->rules;
    int np = (int)R->num_players;
    int hs = (int)R->hand_size;
    float inv12 = 1.0f / 12.0f;
    float inv_h = 1.0f / (float)(hs > 0 ? hs : 1);
    float inv_sc = 1.0f / R->reward_scale;

    uint64_t my_h = s->hands[player];
    uint64_t unplayed_all = UTT4_FULL_DECK & ~s->played;
    if (R->trump_indicator_card >= 0 && R->trump_indicator_card < 52) {
        unplayed_all &= ~(1ULL << (int)R->trump_indicator_card);
    }

    int led_su = (s->trick_len > 0) ? ((int)s->trick_cards[0] / 13) : -1;
    int win_card = -1, win_is_tr = 0, win_pw = -1, win_is_partner = 0;
    if (s->trick_len > 0) {
        int wi = utt4_trick_winner_idx(s);
        win_card = (int)s->trick_cards[wi];
        win_is_tr = (R->trump_suit >= 0 && (win_card / 13) == (int)R->trump_suit) ? 1 : 0;
        win_pw = (int)R->card_power[win_card];
        if (R->team_mode && utt4_rel_offset((int)s->trick_players[wi], player, np) == 2) {
            win_is_partner = 1;
        }
    }

    uint64_t pb[4] = { s->completed_by[0], s->completed_by[1], s->completed_by[2], s->completed_by[3] };
    int trick_rel_of[52];
    memset(trick_rel_of, 0, sizeof(trick_rel_of));
    for (int i = 0; i < (int)s->trick_len; i++) {
        int tc = (int)s->trick_cards[i];
        int tp = (int)s->trick_players[i];
        pb[tp] |= (1ULL << tc);
        int roff = utt4_rel_offset(tp, player, np);
        if (roff >= 1 && roff <= 3) trick_rel_of[tc] = roff;
    }

    int suit_max_pw[4] = { -1, -1, -1, -1 };
    for (int su = 0; su < 4; su++) {
        float *sr = out_s + su * UTT4_PS_DIM;
        if (su == (int)R->trump_suit) sr[0] = 1.0f;
        if (su == led_su) sr[1] = 1.0f;
        if (su == (int)R->broken_suit) sr[2] = 1.0f;

        uint64_t unp = unplayed_all & UTT4_SUIT_MASK[su];
        sr[3] = (float)__builtin_popcountll(unp) / 13.0f;
        float rneg = 0.0f, rpos = 0.0f;
        int mpw = -1;
        uint64_t m = unp;
        while (m) {
            int c = __builtin_ctzll(m); m &= (m - 1ULL);
            float v = R->card_val[c];
            if (v < -1e-6f) rneg += -v;
            else if (v > 1e-6f) rpos += v;
            int pw = (int)R->card_power[c];
            if (pw > mpw) mpw = pw;
        }
        suit_max_pw[su] = mpw;
        sr[4] = rneg * inv_sc;
        sr[5] = rpos * inv_sc;

        uint64_t my_su = my_h & UTT4_SUIT_MASK[su];
        int my_cnt = __builtin_popcountll(my_su);
        sr[6] = (float)my_cnt * inv_h;
        if (my_cnt == 0) sr[7] = 1.0f;
        if (mpw >= 0 && my_su) {
            uint64_t hm = my_su;
            while (hm) {
                int c = __builtin_ctzll(hm); hm &= (hm - 1ULL);
                if ((int)R->card_power[c] == mpw) { sr[8] = 1.0f; break; }
            }
        }
        if (unp && (unp & ~my_h) == 0ULL) sr[9] = 1.0f;
        for (int opp = 0; opp < np - 1; opp++) {
            uint8_t vd = s->voids[utt4_abs_from_rel(player, opp + 1, np)];
            if (vd & (1u << su)) sr[10 + opp] = 1.0f;
        }
        if (my_cnt == 1) sr[13] = 1.0f;
        if (my_cnt == 2) sr[14] = 1.0f;
        if (lm & UTT4_SUIT_MASK[su]) sr[15] = 1.0f;
    }

    uint64_t passed_m = (s->phase == 1) ? s->pending_pass[player] : s->passed_cards[player];
    uint64_t recv_m = s->received_cards[player];

    for (int c = 0; c < 52; c++) {
        int su = c / 13;
        int pw = (int)R->card_power[c];
        float *cr = out_c + c * UTT4_PC_DIM;
        uint64_t bit = 1ULL << c;
        int is_unp = (unplayed_all & bit) ? 1 : 0;
        int in_my = (my_h & bit) ? 1 : 0;

        cr[0] = (float)pw * inv12;
        if (is_unp && suit_max_pw[su] >= 0 && pw == suit_max_pw[su]) cr[1] = 1.0f;
        if (is_unp || trick_rel_of[c] > 0) {
            int higher = 0;
            uint64_t rem = unplayed_all & UTT4_SUIT_MASK[su];
            while (rem) {
                int d = __builtin_ctzll(rem); rem &= (rem - 1ULL);
                if ((int)R->card_power[d] > pw) higher++;
            }
            cr[2] = (float)higher * inv12;
        }

        float v = R->card_val[c];
        cr[3] = v * inv_sc;
        if (v < -1e-6f) cr[4] = 1.0f;
        else if (v > 1e-6f) cr[5] = 1.0f;
        if (su == (int)R->trump_suit) cr[6] = 1.0f;
        if (su == led_su) cr[7] = 1.0f;
        if (su == (int)R->broken_suit) cr[8] = 1.0f;

        if (in_my) cr[9] = 1.0f;
        if (lm & bit) cr[10] = 1.0f;
        if (is_unp && !in_my) cr[11] = 1.0f; /* unseen possible card for BeliefHead! */

        for (int off = 0; off < np; off++) {
            int seat = utt4_abs_from_rel(player, off, np);
            if (pb[seat] & bit) { cr[12 + off] = 1.0f; break; }
        }
        int troff = trick_rel_of[c];
        if (troff >= 1 && troff <= 3) cr[16 + (troff - 1)] = 1.0f;
        if (c == win_card) cr[19] = 1.0f;
        if (in_my && s->trick_len > 0 && utt4_card_beats_cur_winner(s, c, led_su, win_is_tr, win_pw)) {
            if (win_is_partner) cr[23] = 1.0f;
            else cr[20] = 1.0f;
        }
        if (passed_m & bit) cr[21] = 1.0f;
        if (recv_m & bit) cr[22] = 1.0f;
        for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
            if (R->clauses[k].type == UTT4_CLAUSE_SET_BONUS && ((R->clauses[k].card_mask >> c) & 1ULL)) {
                cr[24 + k] = 1.0f;
            }
        }
        if (s->card_trick_idx[c] > 0) {
            uint8_t fl = s->card_flags[c];
            cr[28] = (float)s->card_trick_idx[c] * inv_h;
            cr[29] = (fl & 1u) ? 1.0f : 0.0f;
            cr[30] = (fl & 2u) ? 1.0f : 0.0f;
            cr[31] = (fl & 4u) ? 1.0f : 0.0f;
            cr[32] = s->card_trick_stakes[c];
        }
    }
}

/* Record ground-truth unseen card locations for BeliefHead: 0=rel+1, 1=rel+2, 2=rel+3, 3=undealt, 255=public */
static void utt4_encode_belief_targets(const UTT4State *s, int player, uint8_t out_bel[52]) {
    const TrickRulesV4 *R = &s->rules;
    int np = (int)R->num_players;
    uint64_t pub = s->hands[player] | s->played;
    if (R->trump_indicator_card >= 0 && R->trump_indicator_card < 52) {
        pub |= (1ULL << (int)R->trump_indicator_card);
    }
    for (int c = 0; c < 52; c++) {
        uint64_t bit = 1ULL << c;
        if (pub & bit) {
            out_bel[c] = 255;
            continue;
        }
        uint8_t cls = 3; /* undealt stub */
        for (int off = 1; off < np; off++) {
            int seat = utt4_abs_from_rel(player, off, np);
            if (s->hands[seat] & bit) {
                cls = (uint8_t)(off - 1); /* 0=rel+1, 1=rel+2, 2=rel+3 */
                break;
            }
        }
        out_bel[c] = cls;
    }
}

/* ---- Vectorized Env Exports ---- */

void c_utt4_vec_reset_random(void *states, const TrickRulesV4 *rules_arr, int n, uint64_t seed) {
    UTT4State *arr = (UTT4State *)states;
    UTT4Rng rng;
    utt4_rng_seed(&rng, seed);
    for (int i = 0; i < n; i++) utt4_reset_random(&arr[i], &rules_arr[i], &rng);
}

void c_utt4_vec_reset_from_hands(
    void *states, const TrickRulesV4 *rules_arr, const uint64_t *hands_4n, const int32_t *starters, int n
) {
    UTT4State *arr = (UTT4State *)states;
    for (int i = 0; i < n; i++) {
        utt4_reset_from_hands(&arr[i], &rules_arr[i], hands_4n + (size_t)i * 4, (int)starters[i]);
    }
}

void c_utt4_vec_step(void *states, const int32_t *actions, int n) {
    UTT4State *arr = (UTT4State *)states;
    for (int i = 0; i < n; i++) {
        if (!arr[i].done) utt4_step_one(&arr[i], (int)actions[i]);
    }
}

void c_utt4_vec_get_meta(
    const void *states, int n,
    uint8_t *out_masks, int32_t *out_players, uint8_t *out_phases,
    uint8_t *out_done, int8_t *out_moons, float *out_rewards
) {
    const UTT4State *arr = (const UTT4State *)states;
    for (int i = 0; i < n; i++) {
        const UTT4State *s = &arr[i];
        uint64_t lm = s->done ? 0ULL : utt4_legal_mask(s);
        uint8_t *mr = out_masks + (size_t)i * 52;
        for (int c = 0; c < 52; c++) mr[c] = (uint8_t)((lm >> c) & 1ULL);
        out_players[i] = (int32_t)s->current_player;
        out_phases[i] = s->phase;
        out_done[i] = s->done;
        out_moons[i] = s->moon_shooter;
        utt4_compute_rewards(s, out_rewards + (size_t)i * 4);
    }
}

void c_utt4_vec_get_obs(const void *states, int idx, int seat, UTT4Obs *out_obs) {
    const UTT4State *arr = (const UTT4State *)states;
    utt4_obs_from_state(&arr[idx], seat, out_obs);
}

void c_utt4_encode_v_batch(
    const void *states, int n,
    float *out_vc, float *out_vs, float *out_vg, float *out_vcl
) {
    const UTT4State *arr = (const UTT4State *)states;
    for (int i = 0; i < n; i++) {
        utt4_encode_v_one(
            &arr[i], (int)arr[i].current_player,
            out_vc + (size_t)i * 52 * UTT4_VC_DIM,
            out_vs + (size_t)i * 4 * UTT4_VS_DIM,
            out_vg + (size_t)i * UTT4_VG_DIM,
            out_vcl + (size_t)i * UTT4_MAX_CLAUSES * UTT4_CL_DIM
        );
    }
}

void c_utt4_encode_p_batch(
    const void *states, int n,
    float *out_pc, float *out_ps, float *out_pg, float *out_pcl, uint8_t *out_pm, uint8_t *out_bel
) {
    const UTT4State *arr = (const UTT4State *)states;
    for (int i = 0; i < n; i++) {
        uint64_t lm = arr[i].done ? 0ULL : utt4_legal_mask(&arr[i]);
        int p = (int)arr[i].current_player;
        utt4_encode_p_one(
            &arr[i], p, lm,
            out_pc + (size_t)i * 52 * UTT4_PC_DIM,
            out_ps + (size_t)i * 4 * UTT4_PS_DIM,
            out_pg + (size_t)i * UTT4_PG_DIM,
            out_pcl + (size_t)i * UTT4_MAX_CLAUSES * UTT4_CL_DIM
        );
        uint8_t *mr = out_pm + (size_t)i * 52;
        for (int c = 0; c < 52; c++) mr[c] = (uint8_t)((lm >> c) & 1ULL);
        if (out_bel != NULL) {
            utt4_encode_belief_targets(&arr[i], p, out_bel + (size_t)i * 52);
        }
    }
}

/* ---- Pure-C Random-Rollout Baseline (NoNN, N=400, Max^n) for Arbitrary TrickRulesV4 ---- */

typedef struct {
    int32_t  parent;
    int32_t  first_child;
    int32_t  next_sibling;
    uint64_t child_mask;
    double   total_reward;
    float    prior;
    int32_t  visits;
    uint8_t  move;
    uint8_t  player_just_moved;
    uint8_t  expanded;
    uint8_t  pad;
} UTT4PUCTNode;

static inline uint64_t utt4_random_pass_mask(uint64_t hand, int k_pass, UTT4Rng *rng) {
    int cards[13], nc = 0;
    uint64_t m = hand;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        if (nc < 13) cards[nc++] = c;
    }
    if (k_pass > nc) k_pass = nc;
    for (int i = 0; i < k_pass; i++) {
        int j = i + (int)utt4_rng_bound(rng, (uint32_t)(nc - i));
        int tmp = cards[i]; cards[i] = cards[j]; cards[j] = tmp;
    }
    uint64_t out = 0ULL;
    for (int i = 0; i < k_pass; i++) out |= (1ULL << cards[i]);
    return out;
}

int c_utt4_rollout_puct_act(
    const UTT4Obs *obs,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    int endgame_tricks_left,
    int endgame_worlds,
    uint64_t seed
) {
    UTT4DetSpec sp;
    utt4_build_det_spec(obs, &sp);
    UTT4Rng r;
    utt4_rng_seed(&r, seed);

    UTT4State sim;
    if (!utt4_determinize_one(obs, &sp, NULL, &sim, &r)) return -1;
    uint64_t root_legal = utt4_legal_mask(&sim);
    if (!root_legal) return -1;
    if (__builtin_popcountll(root_legal) == 1) return __builtin_ctzll(root_legal);

    int tricks_left = (int)obs->rules.hand_size - (int)obs->trick_index;
    if (endgame_tricks_left > 0 && tricks_left <= endgame_tricks_left) {
        int eg = c_utt4_pimc_maxn_act(obs, NULL, endgame_worlds, 120000, seed);
        if (eg >= 0) return eg;
    }
    if (num_iterations <= 0) {
        int cnt = __builtin_popcountll(root_legal);
        return utt4_pick_kth_bit(root_legal, (int)utt4_rng_bound(&r, (uint32_t)cnt));
    }

    int max_nodes = num_iterations * 14 + 256;
    UTT4PUCTNode *pool = (UTT4PUCTNode *)malloc((size_t)max_nodes * sizeof(UTT4PUCTNode));
    if (!pool) return __builtin_ctzll(root_legal);

    int num_nodes = 1;
    memset(&pool[0], 0, sizeof(UTT4PUCTNode));
    pool[0].parent = -1;
    pool[0].first_child = -1;
    pool[0].next_sibling = -1;
    pool[0].prior = 1.0f;
    pool[0].move = 255;
    pool[0].player_just_moved = 255;
    pool[0].expanded = 1;

    int rcnt = __builtin_popcountll(root_legal);
    float rpri = 1.0f / (float)rcnt;
    uint64_t rt = root_legal;
    while (rt) {
        int c = __builtin_ctzll(rt); rt &= (rt - 1ULL);
        int ci = num_nodes++;
        UTT4PUCTNode *ch = &pool[ci];
        memset(ch, 0, sizeof(UTT4PUCTNode));
        ch->parent = 0; ch->first_child = -1; ch->next_sibling = pool[0].first_child;
        ch->prior = rpri; ch->move = (uint8_t)c; ch->player_just_moved = obs->player;
        pool[0].first_child = ci;
        pool[0].child_mask |= (1ULL << c);
    }

    double tree_min[4] = { 1e9, 1e9, 1e9, 1e9 };
    double tree_max[4] = { -1e9, -1e9, -1e9, -1e9 };

    for (int it = 0; it < num_iterations; it++) {
        if (!utt4_determinize_one(obs, &sp, NULL, &sim, &r)) continue;
        int node_idx = 0;
        while (!sim.done && pool[node_idx].expanded) {
            uint64_t lm = utt4_legal_mask(&sim);
            if (!lm) break;
            uint64_t missing = lm & ~pool[node_idx].child_mask;
            if (missing && num_nodes + 13 < max_nodes) {
                int lcnt = __builtin_popcountll(lm);
                float u = (lcnt > 0) ? (1.0f / (float)lcnt) : 0.1f;
                uint64_t mt = missing;
                while (mt && num_nodes < max_nodes) {
                    int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                    int ci = num_nodes++;
                    UTT4PUCTNode *ch = &pool[ci];
                    memset(ch, 0, sizeof(UTT4PUCTNode));
                    ch->parent = node_idx; ch->first_child = -1; ch->next_sibling = pool[node_idx].first_child;
                    ch->prior = u; ch->move = (uint8_t)mv; ch->player_just_moved = sim.current_player;
                    pool[node_idx].first_child = ci;
                    pool[node_idx].child_mask |= (1ULL << mv);
                }
            }
            int mover = (int)sim.current_player;
            double q_scale = (tree_max[mover] > tree_min[mover] + 1e-6) ? (tree_max[mover] - tree_min[mover]) : 0.25;
            if (q_scale < 0.06) q_scale = 0.06;
            double eff_cpuct = c_puct * q_scale;

            int legal_visits = 0, visited_cnt = 0;
            double legal_prior_sum = 0.0, visited_q_sum = 0.0;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                UTT4PUCTNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    legal_visits += ch->visits;
                    legal_prior_sum += (double)ch->prior;
                    if (ch->visits > 0) {
                        visited_q_sum += ch->total_reward / (double)ch->visits;
                        visited_cnt++;
                    }
                }
            }
            double fpu_val = (visited_cnt > 0) ? (visited_q_sum / (double)visited_cnt - fpu_reduction * q_scale) : 0.0;
            double sqrt_n = sqrt((double)(legal_visits + 1));
            double inv_p = (legal_prior_sum > 1e-9) ? (1.0 / legal_prior_sum) : 1.0;

            int best_idx = -1;
            double best_score = -1e18;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                UTT4PUCTNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    double p_norm = (double)ch->prior * inv_p;
                    double q = (ch->visits > 0) ? (ch->total_reward / (double)ch->visits) : fpu_val;
                    double sc = q + eff_cpuct * p_norm * sqrt_n / (1.0 + (double)ch->visits);
                    if (sc > best_score) { best_score = sc; best_idx = ci; }
                }
            }
            if (best_idx < 0) break;
            node_idx = best_idx;
            utt4_step_one(&sim, pool[node_idx].move);
            if (pool[node_idx].visits == 0) break;
        }
        if (!sim.done && !pool[node_idx].expanded && num_nodes + 13 < max_nodes) {
            uint64_t lm = utt4_legal_mask(&sim);
            int lcnt = __builtin_popcountll(lm);
            float u = (lcnt > 0) ? (1.0f / (float)lcnt) : 0.1f;
            uint64_t mt = lm;
            while (mt && num_nodes < max_nodes) {
                int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                int ci = num_nodes++;
                UTT4PUCTNode *ch = &pool[ci];
                memset(ch, 0, sizeof(UTT4PUCTNode));
                ch->parent = node_idx; ch->first_child = -1; ch->next_sibling = pool[node_idx].first_child;
                ch->prior = u; ch->move = (uint8_t)mv; ch->player_just_moved = sim.current_player;
                pool[node_idx].first_child = ci;
                pool[node_idx].child_mask |= (1ULL << mv);
            }
            pool[node_idx].expanded = 1;
        }
        while (!sim.done) {
            uint64_t lm = utt4_legal_mask(&sim);
            if (!lm) break;
            int cnt = __builtin_popcountll(lm);
            utt4_step_one(&sim, utt4_pick_kth_bit(lm, (int)utt4_rng_bound(&r, (uint32_t)cnt)));
        }
        float fr[4];
        utt4_compute_rewards(&sim, fr);
        while (node_idx != -1) {
            UTT4PUCTNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) {
                int mp = (int)nd->player_just_moved;
                nd->total_reward += (double)fr[mp];
                double q_now = nd->total_reward / (double)nd->visits;
                if (q_now < tree_min[mp]) tree_min[mp] = q_now;
                if (q_now > tree_max[mp]) tree_max[mp] = q_now;
            }
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        UTT4PUCTNode *ch = &pool[ci];
        if (((root_legal >> ch->move) & 1ULL) && ch->visits > best_visits) {
            best_visits = ch->visits;
            best_move = ch->move;
        }
    }
    free(pool);
    return best_move;
}

/* ---- Batched GPU Multi-Tree SO-ISMCTS Engine (Belief-Guided + Exact/Fast Modes) ---- */

#define UTT4_TREE_IDLE         0
#define UTT4_TREE_NEED_ROOT_P  1
#define UTT4_TREE_NEED_MID_P   2
#define UTT4_TREE_NEED_LEAF_VP 3
#define UTT4_TREE_NEED_LEAF_V  4
#define UTT4_TREE_DONE         5

typedef struct {
    UTT4Obs obs;
    UTT4DetSpec spec;
    UTT4State sim;
    UTT4PUCTNode *pool;
    int max_nodes;
    int num_nodes;
    int target_iters;
    int cur_iter;
    int node_idx;
    int state;
    uint64_t root_legal;
    uint64_t pending_lm;
    int pending_v_ref;
    double c_puct;
    double fpu_reduction;
    double dirichlet_eps;
    int want_pi;
    int exact_mode;
    int use_belief;
    int has_root_belief;
    float root_belief[52 * 4];
    double tree_min[4];
    double tree_max[4];
    UTT4Rng rng;
    double root_q_sum[4];
    int root_q_cnt;
    int best_move;
    float root_pi[52];
} UTT4PuctTree;

static void utt4_sim_for_root_p_from_obs(const UTT4Obs *obs, UTT4State *sim) {
    memset(sim, 0, sizeof(UTT4State));
    sim->rules = obs->rules;
    utt4_finalize_rules(&sim->rules);
    sim->hands[obs->player] = obs->my_hand;
    sim->played = obs->played;
    int np = (int)sim->rules.num_players;
    for (int p = 0; p < np; p++) {
        sim->completed_by[p] = obs->completed_by[p];
        sim->captured_by[p] = obs->captured_by[p];
        sim->card_score[p] = obs->card_score[p];
        sim->neg_score[p] = obs->neg_score[p];
        sim->pos_score[p] = obs->pos_score[p];
        sim->tricks_won[p] = obs->tricks_won[p];
        sim->voids[p] = obs->voids[p];
    }
    sim->trick_len = obs->trick_len;
    for (int i = 0; i < (int)obs->trick_len; i++) {
        sim->trick_players[i] = obs->trick_players[i];
        sim->trick_cards[i] = obs->trick_cards[i];
    }
    sim->current_player = obs->player;
    sim->trick_leader = obs->trick_leader;
    sim->starter = obs->starter;
    sim->trick_index = obs->trick_index;
    sim->suit_broken = obs->suit_broken;
    sim->phase = obs->phase;
    sim->pending_pass[obs->player] = obs->pending_pass;
    sim->passed_cards[obs->player] = obs->passed_mask;
    sim->received_cards[obs->player] = obs->received_mask;
    sim->moon_shooter = -1;
    sim->last_trick_winner = obs->last_trick_winner;
    memcpy(sim->card_trick_idx, obs->card_trick_idx, 52);
    memcpy(sim->card_flags, obs->card_flags, 52);
    memcpy(sim->card_trick_stakes, obs->card_trick_stakes, 52 * sizeof(float));
}

static inline void utt4_norm_legal_probs(uint64_t lm, const float in_p[52], float out_p[52]) {
    memset(out_p, 0, 52 * sizeof(float));
    double s = 0.0;
    uint64_t t = lm;
    while (t) {
        int c = __builtin_ctzll(t); t &= (t - 1ULL);
        float v = in_p[c];
        if (v > 0.0f && isfinite(v)) { out_p[c] = v; s += (double)v; }
    }
    if (s > 1e-9) {
        float inv = (float)(1.0 / s);
        t = lm;
        while (t) { int c = __builtin_ctzll(t); t &= (t - 1ULL); out_p[c] *= inv; }
    } else {
        int cnt = __builtin_popcountll(lm);
        float u = (cnt > 0) ? (1.0f / (float)cnt) : 0.0f;
        t = lm;
        while (t) { int c = __builtin_ctzll(t); t &= (t - 1ULL); out_p[c] = u; }
    }
}

static void utt4_tree_finalize(UTT4PuctTree *t) {
    int best_move = __builtin_ctzll(t->root_legal);
    int best_ci = -1, best_visits = -1, total_visits = 0;
    double root_p_sum = 0.0;
    for (int ci = t->pool[0].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
        UTT4PUCTNode *ch = &t->pool[ci];
        if ((t->root_legal >> ch->move) & 1ULL) {
            total_visits += ch->visits;
            root_p_sum += (double)ch->prior;
            if (ch->visits > best_visits) {
                best_visits = ch->visits;
                best_move = ch->move;
                best_ci = ci;
            }
        }
    }
    t->best_move = best_move;
    memset(t->root_pi, 0, 52 * sizeof(float));
    if (t->want_pi) {
        if (t->dirichlet_eps > 1e-6 && best_ci >= 0 && total_visits > 0) {
            int rm = (int)t->obs.player;
            double root_qs = (t->tree_max[rm] > t->tree_min[rm] + 1e-6) ? (t->tree_max[rm] - t->tree_min[rm]) : 0.25;
            if (root_qs < 0.06) root_qs = 0.06;
            double eff_root_cpuct = t->c_puct * root_qs;
            double inv_rp = (root_p_sum > 1e-9) ? (1.0 / root_p_sum) : 1.0;
            double sqrt_n = sqrt((double)(total_visits + 1));
            UTT4PUCTNode *bch = &t->pool[best_ci];
            double best_q = (bch->visits > 0) ? (bch->total_reward / (double)bch->visits) : 0.0;
            double best_puct = best_q + eff_root_cpuct * ((double)bch->prior * inv_rp) * sqrt_n / (1.0 + (double)bch->visits);

            double pruned[52];
            memset(pruned, 0, sizeof(pruned));
            double p_tot = 0.0;
            for (int ci = t->pool[0].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
                UTT4PUCTNode *ch = &t->pool[ci];
                if (!((t->root_legal >> ch->move) & 1ULL) || ch->visits <= 0) continue;
                int v_eff = ch->visits;
                if (ci != best_ci) {
                    double p_norm = (double)ch->prior * inv_rp;
                    int n_forced = (int)floor(sqrt(2.0 * p_norm * (double)total_visits));
                    double ch_q = ch->total_reward / (double)ch->visits;
                    int max_sub = (n_forced < v_eff) ? n_forced : v_eff;
                    while (max_sub > 0 && v_eff > 0) {
                        double pa = ch_q + eff_root_cpuct * p_norm * sqrt_n / (1.0 + (double)(v_eff - 1));
                        if (pa < best_puct) { v_eff--; max_sub--; }
                        else break;
                    }
                    if (v_eff <= 1) v_eff = 0;
                }
                pruned[ch->move] = (double)v_eff;
                p_tot += (double)v_eff;
            }
            if (p_tot > 0.0) {
                double inv_t = 1.0 / p_tot;
                for (int c = 0; c < 52; c++) t->root_pi[c] = (float)(pruned[c] * inv_t);
            } else {
                t->root_pi[best_move] = 1.0f;
            }
        } else if (total_visits > 0) {
            double inv_t = 1.0 / (double)total_visits;
            for (int ci = t->pool[0].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
                UTT4PUCTNode *ch = &t->pool[ci];
                if ((t->root_legal >> ch->move) & 1ULL) t->root_pi[ch->move] = (float)((double)ch->visits * inv_t);
            }
        } else {
            t->root_pi[best_move] = 1.0f;
        }
    }
    t->state = UTT4_TREE_DONE;
}

static inline void utt4_tree_backprop(UTT4PuctTree *t, const double rewards[4]) {
    for (int rp = 0; rp < 4; rp++) t->root_q_sum[rp] += rewards[rp];
    t->root_q_cnt++;
    int idx = t->node_idx;
    while (idx != -1) {
        UTT4PUCTNode *nd = &t->pool[idx];
        nd->visits++;
        if (nd->player_just_moved < 4) {
            int mp = (int)nd->player_just_moved;
            nd->total_reward += rewards[mp];
            double q_now = nd->total_reward / (double)nd->visits;
            if (q_now < t->tree_min[mp]) t->tree_min[mp] = q_now;
            if (q_now > t->tree_max[mp]) t->tree_max[mp] = q_now;
        }
        idx = nd->parent;
    }
}

static void utt4_tree_descend(UTT4PuctTree *t) {
    while (!t->sim.done && t->pool[t->node_idx].expanded) {
        uint64_t lm = utt4_legal_mask(&t->sim);
        if (!lm) break;

        uint64_t missing = lm & ~t->pool[t->node_idx].child_mask;
        if (missing && t->num_nodes + 13 < t->max_nodes) {
            if (t->exact_mode) {
                t->pending_lm = lm;
                t->state = UTT4_TREE_NEED_MID_P;
                return;
            }
            /* Capped fast missing prior (eliminates singleton prior=1.0 distortion!) */
            int lcnt = __builtin_popcountll(lm);
            float u_pri = (lcnt > 0) ? (1.0f / (float)lcnt) : 0.1f;
            if (u_pri > 0.18f) u_pri = 0.18f;
            uint64_t mt = missing;
            while (mt && t->num_nodes < t->max_nodes) {
                int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                int ci = t->num_nodes++;
                UTT4PUCTNode *ch = &t->pool[ci];
                memset(ch, 0, sizeof(UTT4PUCTNode));
                ch->parent = t->node_idx; ch->first_child = -1;
                ch->next_sibling = t->pool[t->node_idx].first_child;
                ch->prior = u_pri; ch->move = (uint8_t)mv;
                ch->player_just_moved = t->sim.current_player;
                t->pool[t->node_idx].first_child = ci;
                t->pool[t->node_idx].child_mask |= (1ULL << mv);
            }
        }

        int mover = (int)t->sim.current_player;
        double q_scale = (t->tree_max[mover] > t->tree_min[mover] + 1e-6) ? (t->tree_max[mover] - t->tree_min[mover]) : 0.25;
        if (q_scale < 0.06) q_scale = 0.06;
        double eff_cpuct = t->c_puct * q_scale;

        int legal_visits = 0, visited_cnt = 0;
        double legal_prior_sum = 0.0, visited_q_sum = 0.0;
        for (int ci = t->pool[t->node_idx].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
            UTT4PUCTNode *ch = &t->pool[ci];
            if ((lm >> ch->move) & 1ULL) {
                legal_visits += ch->visits;
                legal_prior_sum += (double)ch->prior;
                if (ch->visits > 0) {
                    visited_q_sum += ch->total_reward / (double)ch->visits;
                    visited_cnt++;
                }
            }
        }
        double fpu_val = (visited_cnt > 0) ? (visited_q_sum / (double)visited_cnt - t->fpu_reduction * q_scale) : 0.0;
        double sqrt_n = sqrt((double)(legal_visits + 1));
        double inv_p = (legal_prior_sum > 1e-9) ? (1.0 / legal_prior_sum) : 1.0;

        int best_idx = -1, forced_idx = -1;
        double best_score = -1e18, forced_best_pri = -1.0;
        int use_forced = (t->node_idx == 0 && t->dirichlet_eps > 1e-6 && t->want_pi && legal_visits > 0);
        for (int ci = t->pool[t->node_idx].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
            UTT4PUCTNode *ch = &t->pool[ci];
            if ((lm >> ch->move) & 1ULL) {
                double p_norm = (double)ch->prior * inv_p;
                if (use_forced && ch->visits > 0) {
                    int n_forced = (int)floor(sqrt(2.0 * p_norm * (double)legal_visits));
                    if (ch->visits < n_forced && p_norm > forced_best_pri) {
                        forced_best_pri = p_norm;
                        forced_idx = ci;
                    }
                }
                double q = (ch->visits > 0) ? (ch->total_reward / (double)ch->visits) : fpu_val;
                double sc = q + eff_cpuct * p_norm * sqrt_n / (1.0 + (double)ch->visits);
                if (sc > best_score) { best_score = sc; best_idx = ci; }
            }
        }
        if (forced_idx >= 0) best_idx = forced_idx;
        if (best_idx < 0) break;
        t->node_idx = best_idx;
        utt4_step_one(&t->sim, t->pool[t->node_idx].move);
        if (t->pool[t->node_idx].visits == 0) break;
    }

    if (t->sim.done) {
        float fr[4];
        utt4_compute_rewards(&t->sim, fr);
        double rew[4] = { fr[0], fr[1], fr[2], fr[3] };
        utt4_tree_backprop(t, rew);
        t->cur_iter++;
        return;
    }

    t->pending_v_ref = (int)t->sim.current_player;
    if (!t->pool[t->node_idx].expanded && (t->exact_mode || t->pool[t->node_idx].visits >= 1) && t->num_nodes + 13 < t->max_nodes) {
        t->pending_lm = utt4_legal_mask(&t->sim);
        t->state = UTT4_TREE_NEED_LEAF_VP;
    } else {
        t->pending_lm = 0ULL;
        t->state = UTT4_TREE_NEED_LEAF_V;
    }
}

static void utt4_tree_advance(UTT4PuctTree *t) {
    const float *bp = (t->use_belief && t->has_root_belief) ? t->root_belief : NULL;
    while (t->state == UTT4_TREE_IDLE) {
        if (t->cur_iter >= t->target_iters) {
            utt4_tree_finalize(t);
            return;
        }
        if (!utt4_determinize_one(&t->obs, &t->spec, bp, &t->sim, &t->rng)) {
            t->cur_iter++;
            continue;
        }
        t->node_idx = 0;
        utt4_tree_descend(t);
    }
}

static void utt4_tree_start(
    UTT4PuctTree *t, const UTT4Obs *obs, int target_iters,
    double c_puct, double fpu_reduction, double dirichlet_eps,
    int want_pi, uint64_t seed
) {
    t->obs = *obs;
    utt4_finalize_rules(&t->obs.rules);
    utt4_build_det_spec(&t->obs, &t->spec);
    utt4_sim_for_root_p_from_obs(&t->obs, &t->sim);

    t->root_legal = utt4_legal_mask(&t->sim);
    int rcnt = __builtin_popcountll(t->root_legal);
    memset(t->root_pi, 0, 52 * sizeof(float));
    t->has_root_belief = 0;

    if (rcnt <= 1) {
        t->best_move = (rcnt == 1) ? __builtin_ctzll(t->root_legal) : 0;
        if (rcnt == 1) t->root_pi[t->best_move] = 1.0f;
        t->state = UTT4_TREE_DONE;
        return;
    }

    t->target_iters = target_iters;
    t->cur_iter = 0;
    t->node_idx = 0;
    for (int rp = 0; rp < 4; rp++) t->root_q_sum[rp] = 0.0;
    t->root_q_cnt = 0;
    t->c_puct = c_puct;
    t->fpu_reduction = fpu_reduction;
    t->dirichlet_eps = dirichlet_eps;
    t->want_pi = want_pi;
    for (int p = 0; p < 4; p++) { t->tree_min[p] = 1e9; t->tree_max[p] = -1e9; }
    utt4_rng_seed(&t->rng, seed);

    t->num_nodes = 1;
    memset(&t->pool[0], 0, sizeof(UTT4PUCTNode));
    t->pool[0].parent = -1; t->pool[0].first_child = -1; t->pool[0].next_sibling = -1;
    t->pool[0].prior = 1.0f; t->pool[0].move = 255; t->pool[0].player_just_moved = 255;
    t->pool[0].expanded = 1;

    t->pending_lm = t->root_legal;
    t->state = UTT4_TREE_NEED_ROOT_P;
}

static void utt4_tree_apply(
    UTT4PuctTree *t,
    const float *v_rel,     /* length 4 or NULL */
    const float *p_raw,     /* length 52 or NULL */
    const float *bel_raw    /* length 52*4 or NULL (used at root!) */
) {
    if (t->state == UTT4_TREE_NEED_ROOT_P) {
        if (bel_raw != NULL && t->use_belief) {
            memcpy(t->root_belief, bel_raw, 52 * 4 * sizeof(float));
            t->has_root_belief = 1;
        }
        float probs[52];
        utt4_norm_legal_probs(t->root_legal, p_raw, probs);

        if (t->target_iters <= 0) {
            int best = __builtin_ctzll(t->root_legal);
            float bp = -1.0f;
            uint64_t m = t->root_legal;
            while (m) {
                int c = __builtin_ctzll(m); m &= (m - 1ULL);
                if (probs[c] > bp) { bp = probs[c]; best = c; }
            }
            t->best_move = best;
            memcpy(t->root_pi, probs, 52 * sizeof(float));
            t->state = UTT4_TREE_DONE;
            return;
        }

        int root_cnt = __builtin_popcountll(t->root_legal);
        if (t->dirichlet_eps > 1e-6 && root_cnt > 1) {
            double noise[13], nsum = 0.0;
            int rc = 0;
            uint64_t rt = t->root_legal;
            while (rt) {
                rt &= (rt - 1ULL);
                double u = ((double)(utt4_rng_next(&t->rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                double g = -log(u);
                noise[rc++] = g; nsum += g;
            }
            double inv_ns = (nsum > 1e-12) ? (1.0 / nsum) : (1.0 / (double)rc);
            rt = t->root_legal;
            for (int i = 0; i < rc; i++) {
                int c = __builtin_ctzll(rt); rt &= (rt - 1ULL);
                probs[c] = (float)((1.0 - t->dirichlet_eps) * probs[c] + t->dirichlet_eps * (noise[i] * inv_ns));
            }
        }

        uint64_t rt = t->root_legal;
        while (rt) {
            int c = __builtin_ctzll(rt); rt &= (rt - 1ULL);
            int ci = t->num_nodes++;
            UTT4PUCTNode *ch = &t->pool[ci];
            memset(ch, 0, sizeof(UTT4PUCTNode));
            ch->parent = 0; ch->first_child = -1; ch->next_sibling = t->pool[0].first_child;
            ch->prior = probs[c]; ch->move = (uint8_t)c; ch->player_just_moved = t->obs.player;
            t->pool[0].first_child = ci;
            t->pool[0].child_mask |= (1ULL << c);
        }
        t->state = UTT4_TREE_IDLE;
        utt4_tree_advance(t);
        return;
    }

    if (t->state == UTT4_TREE_NEED_MID_P) {
        float probs[52];
        utt4_norm_legal_probs(t->pending_lm, p_raw, probs);
        uint64_t missing = t->pending_lm & ~t->pool[t->node_idx].child_mask;
        uint64_t mt = missing;
        while (mt && t->num_nodes < t->max_nodes) {
            int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
            int ci = t->num_nodes++;
            UTT4PUCTNode *ch = &t->pool[ci];
            memset(ch, 0, sizeof(UTT4PUCTNode));
            ch->parent = t->node_idx; ch->first_child = -1;
            ch->next_sibling = t->pool[t->node_idx].first_child;
            ch->prior = probs[mv]; ch->move = (uint8_t)mv;
            ch->player_just_moved = t->sim.current_player;
            t->pool[t->node_idx].first_child = ci;
            t->pool[t->node_idx].child_mask |= (1ULL << mv);
        }
        t->state = UTT4_TREE_IDLE;
        utt4_tree_descend(t);
        if (t->state == UTT4_TREE_IDLE) utt4_tree_advance(t);
        return;
    }

    if (t->state == UTT4_TREE_NEED_LEAF_VP || t->state == UTT4_TREE_NEED_LEAF_V) {
        if (t->state == UTT4_TREE_NEED_LEAF_VP && !t->pool[t->node_idx].expanded && t->num_nodes + 13 < t->max_nodes) {
            float probs[52];
            utt4_norm_legal_probs(t->pending_lm, p_raw, probs);
            uint64_t mt = t->pending_lm;
            while (mt) {
                int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                int ci = t->num_nodes++;
                UTT4PUCTNode *ch = &t->pool[ci];
                memset(ch, 0, sizeof(UTT4PUCTNode));
                ch->parent = t->node_idx; ch->first_child = -1;
                ch->next_sibling = t->pool[t->node_idx].first_child;
                ch->prior = probs[mv]; ch->move = (uint8_t)mv;
                ch->player_just_moved = t->sim.current_player;
                t->pool[t->node_idx].first_child = ci;
                t->pool[t->node_idx].child_mask |= (1ULL << mv);
            }
            t->pool[t->node_idx].expanded = 1;
        }
        int np = (int)t->sim.rules.num_players;
        double rewards[4] = { 0.0, 0.0, 0.0, 0.0 };
        for (int off = 0; off < np; off++) {
            double val = (double)v_rel[off];
            if (val < -1.0) val = -1.0;
            if (val > 1.0) val = 1.0;
            rewards[utt4_abs_from_rel(t->pending_v_ref, off, np)] = val;
        }
        utt4_tree_backprop(t, rewards);
        t->cur_iter++;
        t->state = UTT4_TREE_IDLE;
        utt4_tree_advance(t);
        return;
    }
}

/* ---- Standalone Batched PUCT Engine (Eval & Live Play) ---- */

typedef struct {
    int batch_size;
    int max_nodes;
    UTT4PuctTree *trees;
    int *v_slot_map;
    int *p_slot_map;
    int last_nv;
    int last_np;
} UTT4PuctBatch;

void *c_utt4_puct_batch_create(int batch_size, int max_iters, int exact, int use_belief) {
    if (batch_size < 1) batch_size = 1;
    int max_nodes = (max_iters > 0 ? max_iters : 1) * 14 + 256;
    UTT4PuctBatch *b = (UTT4PuctBatch *)calloc(1, sizeof(UTT4PuctBatch));
    b->batch_size = batch_size;
    b->max_nodes = max_nodes;
    b->trees = (UTT4PuctTree *)calloc((size_t)batch_size, sizeof(UTT4PuctTree));
    b->v_slot_map = (int *)calloc((size_t)batch_size, sizeof(int));
    b->p_slot_map = (int *)calloc((size_t)batch_size, sizeof(int));
    for (int i = 0; i < batch_size; i++) {
        b->trees[i].pool = (UTT4PUCTNode *)malloc((size_t)max_nodes * sizeof(UTT4PUCTNode));
        b->trees[i].max_nodes = max_nodes;
        b->trees[i].state = UTT4_TREE_DONE;
        b->trees[i].exact_mode = exact ? 1 : 0;
        b->trees[i].use_belief = use_belief ? 1 : 0;
    }
    return (void *)b;
}

void c_utt4_puct_batch_destroy(void *handle) {
    UTT4PuctBatch *b = (UTT4PuctBatch *)handle;
    if (!b) return;
    for (int i = 0; i < b->batch_size; i++) free(b->trees[i].pool);
    free(b->trees);
    free(b->v_slot_map);
    free(b->p_slot_map);
    free(b);
}

void c_utt4_puct_batch_start(
    void *handle,
    const UTT4Obs *obs_arr,
    int n_active,
    const int32_t *iters_arr,
    double c_puct,
    double fpu_reduction,
    double dirichlet_eps,
    int endgame_tricks_left,
    int endgame_worlds,
    const float *belief_arr, /* NULL or n_active x 52 x 4 (optional precomputed root beliefs for Max^n) */
    uint64_t seed
) {
    UTT4PuctBatch *b = (UTT4PuctBatch *)handle;
    if (n_active > b->batch_size) n_active = b->batch_size;
    UTT4Rng r;
    utt4_rng_seed(&r, seed);
    for (int i = 0; i < b->batch_size; i++) {
        if (i >= n_active) {
            b->trees[i].state = UTT4_TREE_DONE;
            b->trees[i].best_move = 0;
            continue;
        }
        const UTT4Obs *obs = &obs_arr[i];
        int tricks_left = (int)obs->rules.hand_size - (int)obs->trick_index;
        if (endgame_tricks_left > 0 && tricks_left <= endgame_tricks_left && dirichlet_eps <= 1e-6) {
            const float *bp = (belief_arr != NULL) ? (belief_arr + (size_t)i * 52 * 4) : NULL;
            int eg = c_utt4_pimc_maxn_act(obs, bp, endgame_worlds, 120000, utt4_rng_next(&r));
            if (eg >= 0) {
                b->trees[i].best_move = eg;
                memset(b->trees[i].root_pi, 0, 52 * sizeof(float));
                b->trees[i].root_pi[eg] = 1.0f;
                b->trees[i].state = UTT4_TREE_DONE;
                continue;
            }
        }
        utt4_tree_start(
            &b->trees[i], obs, (int)iters_arr[i],
            c_puct, fpu_reduction, dirichlet_eps, (dirichlet_eps > 1e-6) ? 1 : 0,
            utt4_rng_next(&r)
        );
    }
}

void c_utt4_puct_batch_prepare(
    void *handle,
    float *out_vc, float *out_vs, float *out_vg, float *out_vcl, int32_t *out_nv,
    float *out_pc, float *out_ps, float *out_pg, float *out_pcl, uint8_t *out_pm, int32_t *out_np
) {
    UTT4PuctBatch *b = (UTT4PuctBatch *)handle;
    int nv = 0, np = 0;
    for (int i = 0; i < b->batch_size; i++) {
        UTT4PuctTree *t = &b->trees[i];
        if (t->state == UTT4_TREE_NEED_LEAF_V || t->state == UTT4_TREE_NEED_LEAF_VP) {
            utt4_encode_v_one(
                &t->sim, t->pending_v_ref,
                out_vc + (size_t)nv * 52 * UTT4_VC_DIM,
                out_vs + (size_t)nv * 4 * UTT4_VS_DIM,
                out_vg + (size_t)nv * UTT4_VG_DIM,
                out_vcl + (size_t)nv * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            b->v_slot_map[nv++] = i;
        }
        if (t->state == UTT4_TREE_NEED_ROOT_P || t->state == UTT4_TREE_NEED_MID_P || t->state == UTT4_TREE_NEED_LEAF_VP) {
            int player = (t->state == UTT4_TREE_NEED_ROOT_P) ? (int)t->obs.player : (int)t->sim.current_player;
            utt4_encode_p_one(
                &t->sim, player, t->pending_lm,
                out_pc + (size_t)np * 52 * UTT4_PC_DIM,
                out_ps + (size_t)np * 4 * UTT4_PS_DIM,
                out_pg + (size_t)np * UTT4_PG_DIM,
                out_pcl + (size_t)np * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            uint8_t *mr = out_pm + (size_t)np * 52;
            for (int c = 0; c < 52; c++) mr[c] = (uint8_t)((t->pending_lm >> c) & 1ULL);
            b->p_slot_map[np++] = i;
        }
    }
    b->last_nv = nv;
    b->last_np = np;
    *out_nv = nv;
    *out_np = np;
}

void c_utt4_puct_batch_apply(
    void *handle,
    const float *in_v_rel,    /* last_nv x 4 */
    const float *in_p_probs,  /* last_np x 52 */
    const float *in_p_belief  /* NULL or last_np x 52 x 4 */
) {
    UTT4PuctBatch *b = (UTT4PuctBatch *)handle;
    int v_idx[1024], p_idx[1024];
    int use_heap = (b->batch_size > 1024);
    int *vi = use_heap ? (int *)malloc((size_t)b->batch_size * sizeof(int)) : v_idx;
    int *pi = use_heap ? (int *)malloc((size_t)b->batch_size * sizeof(int)) : p_idx;
    for (int i = 0; i < b->batch_size; i++) { vi[i] = -1; pi[i] = -1; }
    for (int k = 0; k < b->last_nv; k++) vi[b->v_slot_map[k]] = k;
    for (int k = 0; k < b->last_np; k++) pi[b->p_slot_map[k]] = k;

    for (int i = 0; i < b->batch_size; i++) {
        if (vi[i] < 0 && pi[i] < 0) continue;
        const float *vp = (vi[i] >= 0) ? (in_v_rel + (size_t)vi[i] * 4) : NULL;
        const float *pp = (pi[i] >= 0) ? (in_p_probs + (size_t)pi[i] * 52) : NULL;
        const float *bp = (pi[i] >= 0 && in_p_belief != NULL) ? (in_p_belief + (size_t)pi[i] * 52 * 4) : NULL;
        utt4_tree_apply(&b->trees[i], vp, pp, bp);
    }
    if (use_heap) { free(vi); free(pi); }
}

void c_utt4_puct_batch_get_results(void *handle, int n_active, int32_t *out_moves, float *out_pi) {
    UTT4PuctBatch *b = (UTT4PuctBatch *)handle;
    if (n_active > b->batch_size) n_active = b->batch_size;
    for (int i = 0; i < n_active; i++) {
        out_moves[i] = (int32_t)b->trees[i].best_move;
        if (out_pi != NULL) memcpy(out_pi + (size_t)i * 52, b->trees[i].root_pi, 52 * sizeof(float));
    }
}

/* ---- Continuous-Refill GPU Self-Play Pool (Records V, P, BeliefHead, and PassHead!) ---- */

#define UTT4_SP_SLOT_DONE      0
#define UTT4_SP_SLOT_PASS_EVAL 1
#define UTT4_SP_SLOT_BID_EVAL  2
#define UTT4_SP_SLOT_TREE      3

typedef struct {
    UTT4State game;
    UTT4PuctTree tree;
    int mode;
    int is_full_move;

    /* Pass evaluation (evaluates up to 64 unique candidate subsets via GPU V -> records PassHead row!) */
    int pass_seat;
    int pass_cand_idx;
    int pass_num_cands;
    uint64_t pass_base_hands[4];
    uint64_t pass_cand_masks[64];
    uint64_t pass_best_mask;
    float pass_best_val;
    UTT4State pass_sim;

    /* Sequential bidding via GPU V (evaluates 0..H legal bids for each seat 0..N-1) */
    int bid_seat;
    int bid_cand;
    int bid_best;
    float bid_best_val;
    UTT4State bid_sim;

    /* Recorded V snapshots for current hand (flushed on hand end with exact rewards) */
    float *h_vc;
    float *h_vs;
    float *h_vg;
    float *h_vcl;
    int h_vref[64];
    float h_vq[64 * 4];
    float h_vq_valid[64];
    int n_vrec;

    /* Saved P + BeliefHead features for current full-cap move */
    float cur_pc[52 * UTT4_PC_DIM];
    float cur_ps[4 * UTT4_PS_DIM];
    float cur_pg[UTT4_PG_DIM];
    float cur_pcl[UTT4_MAX_CLAUSES * UTT4_CL_DIM];
    uint8_t cur_pm[52];
    uint8_t cur_bel[52];
    int has_saved_p;

    UTT4Rng rng;
} UTT4SPSlot;

typedef struct {
    int batch_size;
    int max_nodes;
    int full_iters;
    int fast_iters;
    double full_prob;
    double c_puct;
    double fpu_reduction;
    double dirichlet_eps;
    int pass_cands;
    int endgame_tricks_left;
    int use_belief;

    const TrickRulesV4 *rules_queue;
    int total_hands;
    int next_hand_idx;
    int completed_hands;

    UTT4SPSlot *slots;
    int *v_slot_map;
    int *v_kind; /* 0=tree leaf, 1=pass_eval, 2=bid_eval */
    int *p_slot_map;
    int last_nv;
    int last_np;

    /* Output buffers owned by Python caller */
    float *out_vc;
    float *out_vs;
    float *out_vg;
    float *out_vcl;
    float *out_vy;       /* max_v_rows x 4 */
    float *out_vmask;    /* max_v_rows x 4 */
    float *out_vaux;     /* max_v_rows x 26 (exact tricks, moon, hs, cl_act[4], cl_trig[16]) */
    float *out_vq;       /* max_v_rows x 4 (KataGo Q_root in relative order) */
    float *out_vq_valid; /* max_v_rows (1.0 on full-search plies, 0.0 otherwise) */
    int max_v_rows;
    int v_total;

    float *out_pc;
    float *out_ps;
    float *out_pg;
    float *out_pcl;
    uint8_t *out_pm;
    float *out_ppi;
    uint8_t *out_pbel;   /* max_p_rows x 52 (0..3 or 255) */
    int max_p_rows;
    int p_total;

    float *out_pass_pc;
    float *out_pass_ps;
    float *out_pass_pg;
    float *out_pass_pcl;
    uint8_t *out_pass_hm; /* max_pass_rows x 52 (hand mask) */
    float *out_pass_tgt;  /* max_pass_rows x 52 (best_pass_mask / k_pass) */
    int max_pass_rows;
    int pass_total;

    float *out_bid_pc;
    float *out_bid_ps;
    float *out_bid_pg;
    float *out_bid_pcl;
    uint8_t *out_bid_mask; /* max_bid_rows x 14 */
    int32_t *out_bid_tgt;  /* max_bid_rows */
    int max_bid_rows;
    int bid_total;
} UTT4SelfPlayPool;

static void utt4_sp_record_v_snapshot_q(UTT4SPSlot *sl, int ref, const float *q_abs_or_null) {
    if (sl->n_vrec >= 64) return;
    int idx = sl->n_vrec++;
    utt4_encode_v_one(
        &sl->game, ref,
        sl->h_vc + (size_t)idx * 52 * UTT4_VC_DIM,
        sl->h_vs + (size_t)idx * 4 * UTT4_VS_DIM,
        sl->h_vg + (size_t)idx * UTT4_VG_DIM,
        sl->h_vcl + (size_t)idx * UTT4_MAX_CLAUSES * UTT4_CL_DIM
    );
    sl->h_vref[idx] = ref;
    float *hq = sl->h_vq + (size_t)idx * 4;
    if (q_abs_or_null != NULL) {
        int np = (int)sl->game.rules.num_players;
        for (int off = 0; off < 4; off++) {
            if (off < np) {
                float v = q_abs_or_null[utt4_abs_from_rel(ref, off, np)];
                if (v > 1.0f) v = 1.0f; else if (v < -1.0f) v = -1.0f;
                hq[off] = v;
            } else {
                hq[off] = 0.0f;
            }
        }
        sl->h_vq_valid[idx] = 1.0f;
    } else {
        hq[0] = hq[1] = hq[2] = hq[3] = 0.0f;
        sl->h_vq_valid[idx] = 0.0f;
    }
}

static inline void utt4_sp_record_v_snapshot(UTT4SPSlot *sl, int ref) {
    utt4_sp_record_v_snapshot_q(sl, ref, NULL);
}

static void utt4_sp_flush_hand_v(UTT4SelfPlayPool *sp, UTT4SPSlot *sl) {
    int np = (int)sl->game.rules.num_players;
    const TrickRulesV4 *RR = &sl->game.rules;
    float final_rew[4];
    utt4_compute_rewards(&sl->game, final_rew);
    for (int i = 0; i < sl->n_vrec && sp->v_total < sp->max_v_rows; i++) {
        int ref = sl->h_vref[i];
        int vt = sp->v_total++;
        memcpy(sp->out_vc + (size_t)vt * 52 * UTT4_VC_DIM, sl->h_vc + (size_t)i * 52 * UTT4_VC_DIM, 52 * UTT4_VC_DIM * sizeof(float));
        memcpy(sp->out_vs + (size_t)vt * 4 * UTT4_VS_DIM, sl->h_vs + (size_t)i * 4 * UTT4_VS_DIM, 4 * UTT4_VS_DIM * sizeof(float));
        memcpy(sp->out_vg + (size_t)vt * UTT4_VG_DIM, sl->h_vg + (size_t)i * UTT4_VG_DIM, UTT4_VG_DIM * sizeof(float));
        memcpy(sp->out_vcl + (size_t)vt * UTT4_MAX_CLAUSES * UTT4_CL_DIM, sl->h_vcl + (size_t)i * UTT4_MAX_CLAUSES * UTT4_CL_DIM, UTT4_MAX_CLAUSES * UTT4_CL_DIM * sizeof(float));
        float *vy = sp->out_vy + (size_t)vt * 4;
        float *vm = sp->out_vmask + (size_t)vt * 4;
        float *va = sp->out_vaux + (size_t)vt * UTT4_VAUX_DIM;
        memset(va, 0, UTT4_VAUX_DIM * sizeof(float));
        for (int off = 0; off < 4; off++) {
            if (off < np) {
                int seat = utt4_abs_from_rel(ref, off, np);
                vy[off] = final_rew[seat];
                vm[off] = 1.0f;
                va[off] = (float)sl->game.tricks_won[seat];
            } else {
                vy[off] = 0.0f;
                vm[off] = 0.0f;
            }
        }
        va[4] = (sl->game.moon_shooter >= 0) ? 1.0f : 0.0f;
        va[5] = (float)RR->hand_size;
        for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
            const UTT4Clause *cl = &RR->clauses[k];
            if (cl->type == UTT4_CLAUSE_NONE) continue;
            va[6 + k] = 1.0f;
            for (int off = 0; off < np; off++) {
                int seat = utt4_abs_from_rel(ref, off, np);
                int trig = 0;
                if (cl->type == UTT4_CLAUSE_SET_BONUS) {
                    if (__builtin_popcountll(sl->game.captured_by[seat] & cl->card_mask) >= (int)cl->threshold) trig = 1;
                } else if (cl->type == UTT4_CLAUSE_TRICK_PARITY) {
                    if (((int)sl->game.tricks_won[seat] & 1) == ((int)cl->threshold & 1)) trig = 1;
                } else if (cl->type == UTT4_CLAUSE_LAST_TRICK) {
                    if ((int)sl->game.last_trick_winner == seat) trig = 1;
                } else if (cl->type == UTT4_CLAUSE_CONTRACT_EXACT) {
                    if ((int)RR->bids[seat] >= 0 && (int)sl->game.tricks_won[seat] == (int)RR->bids[seat]) trig = 1;
                } else if (cl->type == UTT4_CLAUSE_CONTRACT_MIN) {
                    int b = (int)RR->bids[seat];
                    if (b == 0 && cl->bag_or_nil > 1e-6f) {
                        if (sl->game.tricks_won[seat] == 0) trig = 1;
                    } else if (RR->team_mode && np == 4) {
                        int pt = (seat + 2) & 3;
                        int bp = (int)RR->bids[pt];
                        int tb = (b > 0 ? b : 0) + (bp > 0 ? bp : 0);
                        int tt = (b > 0 ? (int)sl->game.tricks_won[seat] : 0) + (bp > 0 ? (int)sl->game.tricks_won[pt] : 0);
                        if (tb > 0 && tt >= tb) trig = 1;
                    } else if (b >= 0 && (int)sl->game.tricks_won[seat] >= b) {
                        trig = 1;
                    }
                }
                va[10 + off * 4 + k] = trig ? 1.0f : 0.0f;
            }
        }
        if (sp->out_vq != NULL) {
            memcpy(sp->out_vq + (size_t)vt * 4, sl->h_vq + (size_t)i * 4, 4 * sizeof(float));
        }
        if (sp->out_vq_valid != NULL) {
            sp->out_vq_valid[vt] = sl->h_vq_valid[i];
        }
    }
    sl->n_vrec = 0;
}

static void utt4_sp_record_pass_sample(UTT4SelfPlayPool *sp, UTT4SPSlot *sl, int seat, uint64_t best_mask) {
    if (sp->pass_total >= sp->max_pass_rows) return;
    int k_pass = __builtin_popcountll(best_mask);
    if (k_pass <= 0) return;
    /* Encode pass-phase P observation for `seat` (phase=1, my_hand = full pre-pass hand) */
    UTT4State tmp = sl->game;
    tmp.phase = 1;
    tmp.current_player = (uint8_t)seat;
    tmp.pending_pass[seat] = 0ULL;
    uint64_t hm = tmp.hands[seat];
    int pt = sp->pass_total++;
    utt4_encode_p_one(
        &tmp, seat, hm,
        sp->out_pass_pc + (size_t)pt * 52 * UTT4_PC_DIM,
        sp->out_pass_ps + (size_t)pt * 4 * UTT4_PS_DIM,
        sp->out_pass_pg + (size_t)pt * UTT4_PG_DIM,
        sp->out_pass_pcl + (size_t)pt * UTT4_MAX_CLAUSES * UTT4_CL_DIM
    );
    uint8_t *mr = sp->out_pass_hm + (size_t)pt * 52;
    float *tr = sp->out_pass_tgt + (size_t)pt * 52;
    float inv_k = 1.0f / (float)k_pass;
    for (int c = 0; c < 52; c++) {
        mr[c] = (uint8_t)((hm >> c) & 1ULL);
        tr[c] = ((best_mask >> c) & 1ULL) ? inv_k : 0.0f;
    }
}

static inline int utt4_default_unbid(const TrickRulesV4 *R) {
    int np = (int)R->num_players;
    int hs = (int)R->hand_size;
    int avg_b = (np > 0) ? (hs / np) : 0;
    if (avg_b == 0 && hs >= 1) {
        for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
            if (R->clauses[k].type == UTT4_CLAUSE_CONTRACT_MIN && R->clauses[k].bag_or_nil > 1e-6f) {
                avg_b = 1;
                break;
            }
        }
    }
    return avg_b;
}

static void utt4_sp_build_pass_sim(UTT4SPSlot *sl) {
    int me = sl->pass_seat;
    int np = (int)sl->game.rules.num_players;
    int target = utt4_pass_target_seat(me, sl->game.rules.pass_direction, np);
    uint64_t pm = sl->pass_cand_masks[sl->pass_cand_idx];
    memset(&sl->pass_sim, 0, sizeof(UTT4State));
    sl->pass_sim.rules = sl->game.rules;
    utt4_finalize_rules(&sl->pass_sim.rules);
    if (sl->pass_sim.rules.has_contract) {
        int avg_b = utt4_default_unbid(&sl->pass_sim.rules);
        for (int q = 0; q < np; q++) {
            if (sl->pass_sim.rules.bids[q] < 0) sl->pass_sim.rules.bids[q] = (int8_t)avg_b;
        }
        utt4_finalize_rules(&sl->pass_sim.rules);
    }
    for (int p = 0; p < np; p++) sl->pass_sim.hands[p] = sl->pass_base_hands[p];
    sl->pass_sim.hands[me] &= ~pm;
    sl->pass_sim.hands[target] |= pm;
    sl->pass_sim.starter = sl->game.starter;
    sl->pass_sim.moon_shooter = -1;
    sl->pass_sim.last_trick_winner = -1;
    int st = utt4_find_starter(&sl->pass_sim);
    sl->pass_sim.current_player = (uint8_t)st;
    sl->pass_sim.trick_leader = (uint8_t)st;
}

static void utt4_sp_build_bid_sim(UTT4SPSlot *sl) {
    sl->bid_sim = sl->game;
    sl->bid_sim.rules.bids[sl->bid_seat] = (int8_t)sl->bid_cand;
    /* Fill un-bid future seats with safe average expected tricks (avoiding accidental NIL on H < np!) */
    int np = (int)sl->bid_sim.rules.num_players;
    int avg_b = utt4_default_unbid(&sl->bid_sim.rules);
    for (int q = sl->bid_seat + 1; q < np; q++) {
        if (sl->bid_sim.rules.bids[q] < 0) sl->bid_sim.rules.bids[q] = (int8_t)avg_b;
    }
    utt4_finalize_rules(&sl->bid_sim.rules);
}

static int utt4_sp_bid_is_legal(const UTT4State *g, int seat, int cand) {
    int np = (int)g->rules.num_players;
    int hs = (int)g->rules.hand_size;
    if (cand < 0 || cand > hs) return 0;
    if (g->rules.screw_dealer && seat == np - 1) {
        int prev_sum = 0;
        for (int q = 0; q < np - 1; q++) prev_sum += (g->rules.bids[q] >= 0 ? g->rules.bids[q] : 0);
        if (prev_sum + cand == hs) return 0;
    }
    return 1;
}

static void utt4_sp_record_bid_sample(UTT4SelfPlayPool *sp, UTT4SPSlot *sl, int seat, int best_bid) {
    if (sp->out_bid_pc == NULL || sp->bid_total >= sp->max_bid_rows) return;
    int hs = (int)sl->game.rules.hand_size;
    if (best_bid < 0 || best_bid > hs) return;
    int bi = sp->bid_total++;
    utt4_encode_p_one(
        &sl->game, seat, sl->game.hands[seat],
        sp->out_bid_pc + (size_t)bi * 52 * UTT4_PC_DIM,
        sp->out_bid_ps + (size_t)bi * 4 * UTT4_PS_DIM,
        sp->out_bid_pg + (size_t)bi * UTT4_PG_DIM,
        sp->out_bid_pcl + (size_t)bi * UTT4_MAX_CLAUSES * UTT4_CL_DIM
    );
    uint8_t *bm = sp->out_bid_mask + (size_t)bi * UTT4_MAX_BIDS;
    for (int b = 0; b < UTT4_MAX_BIDS; b++) {
        bm[b] = utt4_sp_bid_is_legal(&sl->game, seat, b) ? 1u : 0u;
    }
    sp->out_bid_tgt[bi] = (int32_t)best_bid;
}

static void utt4_sp_advance_slot(UTT4SelfPlayPool *sp, UTT4SPSlot *sl);

static void utt4_sp_enter_bidding_or_play(UTT4SelfPlayPool *sp, UTT4SPSlot *sl) {
    int np = (int)sl->game.rules.num_players;
    if (sl->game.rules.has_contract) {
        /* Clear bids so we bid sequentially 0..np-1 */
        int already_set = 1;
        for (int p = 0; p < np; p++) {
            if (sl->game.rules.bids[p] < 0) { already_set = 0; break; }
        }
        if (!already_set) {
            sl->bid_seat = 0;
            sl->bid_cand = 0;
            sl->bid_best = 0;
            sl->bid_best_val = -1e9f;
            while (sl->bid_cand <= (int)sl->game.rules.hand_size && !utt4_sp_bid_is_legal(&sl->game, sl->bid_seat, sl->bid_cand)) {
                sl->bid_cand++;
            }
            utt4_sp_build_bid_sim(sl);
            sl->mode = UTT4_SP_SLOT_BID_EVAL;
            return;
        }
    }
    /* Ready to start Trick 0! Record all active seats' viewpoints at Trick 0 for passing/bidding V accuracy! */
    for (int rp = 0; rp < np; rp++) utt4_sp_record_v_snapshot(sl, rp);
    utt4_sp_advance_slot(sp, sl);
}

static void utt4_sp_start_next_hand(UTT4SelfPlayPool *sp, UTT4SPSlot *sl) {
    if (sp->next_hand_idx >= sp->total_hands) {
        sl->mode = UTT4_SP_SLOT_DONE;
        return;
    }
    int hi = sp->next_hand_idx++;
    utt4_reset_random(&sl->game, &sp->rules_queue[hi], &sl->rng);
    sl->n_vrec = 0;
    sl->has_saved_p = 0;

    int np = (int)sl->game.rules.num_players;
    if (sl->game.phase == 1) {
        int k_pass = (int)sl->game.rules.pass_count;
        int pd = (int)sl->game.rules.pass_direction;
        /* Pick 1 random seat to run GPU V-guided pass evaluation (and generate PassHead sample!) */
        sl->pass_seat = (int)utt4_rng_bound(&sl->rng, (uint32_t)np);
        for (int p = 0; p < np; p++) {
            if (p == sl->pass_seat) continue;
            sl->game.pending_pass[p] = utt4_random_pass_mask(sl->game.hands[p], k_pass, &sl->rng);
        }
        if (sp->pass_cands > 1) {
            int nc = sp->pass_cands;
            if (nc > 64) nc = 64;
            sl->pass_cand_idx = 0;
            sl->pass_best_val = -1e9f;
            sl->pass_base_hands[sl->pass_seat] = sl->game.hands[sl->pass_seat];
            for (int p = 0; p < np; p++) {
                if (p == sl->pass_seat) continue;
                sl->pass_base_hands[p] = sl->game.hands[p] & ~sl->game.pending_pass[p];
            }
            for (int p = 0; p < np; p++) {
                if (p == sl->pass_seat) continue;
                sl->pass_base_hands[utt4_pass_target_seat(p, (uint8_t)pd, np)] |= sl->game.pending_pass[p];
            }
            int unique_n = 0;
            for (int k = 0; k < nc; k++) {
                uint64_t cm = 0ULL;
                int dup = 1;
                for (int tries = 0; tries < 4 && dup; tries++) {
                    cm = utt4_random_pass_mask(sl->game.hands[sl->pass_seat], k_pass, &sl->rng);
                    dup = 0;
                    for (int j = 0; j < unique_n; j++) {
                        if (sl->pass_cand_masks[j] == cm) { dup = 1; break; }
                    }
                }
                if (!dup) sl->pass_cand_masks[unique_n++] = cm;
            }
            if (unique_n <= 0) {
                sl->pass_cand_masks[0] = utt4_random_pass_mask(sl->game.hands[sl->pass_seat], k_pass, &sl->rng);
                unique_n = 1;
            }
            sl->pass_num_cands = unique_n;
            sl->pass_best_mask = sl->pass_cand_masks[0];
            utt4_sp_build_pass_sim(sl);
            sl->mode = UTT4_SP_SLOT_PASS_EVAL;
            return;
        }
        sl->game.pending_pass[sl->pass_seat] = utt4_random_pass_mask(sl->game.hands[sl->pass_seat], k_pass, &sl->rng);
        utt4_finish_pass_swap(&sl->game);
    }

    utt4_sp_enter_bidding_or_play(sp, sl);
}

static inline int utt4_sp_should_record_v(UTT4SPSlot *sl) {
    if (sl->game.done) return 0;
    if (sl->game.trick_len == 0) return 1;
    /* Sample ~1/3 of mid-trick plies uniformly across trick_len=1,2,3 so V trains on all mid-trick features! */
    return (utt4_rng_bound(&sl->rng, 3) == 0) ? 1 : 0;
}

static void utt4_sp_advance_slot(UTT4SelfPlayPool *sp, UTT4SPSlot *sl) {
    while (1) {
        if (sl->game.done) {
            utt4_sp_flush_hand_v(sp, sl);
            sp->completed_hands++;
            utt4_sp_start_next_hand(sp, sl);
            return;
        }

        int p = (int)sl->game.current_player;
        uint64_t lm = utt4_legal_mask(&sl->game);
        int lcnt = __builtin_popcountll(lm);
        int hs = (int)sl->game.rules.hand_size;
        int tricks_left = hs - (int)sl->game.trick_index;

        if (lcnt <= 1) {
            int mv = (lcnt == 1) ? __builtin_ctzll(lm) : 0;
            utt4_step_one(&sl->game, mv);
            if (utt4_sp_should_record_v(sl)) {
                utt4_sp_record_v_snapshot(sl, (int)sl->game.current_player);
            }
            continue;
        }

        /* Keep Trick 0 inside PUCT on tiny hands, AND run PUCT on 20% of endgame moves so P & BeliefHead cover late tricks! */
        if (sp->endgame_tricks_left > 0 && tricks_left <= sp->endgame_tricks_left && sl->game.trick_index >= 1 && utt4_rng_uniform(&sl->rng) >= 0.20) {
            UTT4Obs obs;
            utt4_obs_from_state(&sl->game, p, &obs);
            int mv = c_utt4_pimc_maxn_act(&obs, NULL, 4, 15000, utt4_rng_next(&sl->rng));
            if (mv < 0 || !((lm >> mv) & 1ULL)) mv = __builtin_ctzll(lm);
            utt4_step_one(&sl->game, mv);
            if (utt4_sp_should_record_v(sl)) {
                utt4_sp_record_v_snapshot(sl, (int)sl->game.current_player);
            }
            continue;
        }

        double u_cap = utt4_rng_uniform(&sl->rng);
        sl->is_full_move = (u_cap < sp->full_prob) ? 1 : 0;
        int iters = sl->is_full_move ? sp->full_iters : sp->fast_iters;
        double d_eps = sl->is_full_move ? sp->dirichlet_eps : 0.0;

        if (sl->is_full_move && sp->p_total < sp->max_p_rows) {
            utt4_encode_p_one(&sl->game, p, lm, sl->cur_pc, sl->cur_ps, sl->cur_pg, sl->cur_pcl);
            for (int c = 0; c < 52; c++) sl->cur_pm[c] = (uint8_t)((lm >> c) & 1ULL);
            utt4_encode_belief_targets(&sl->game, p, sl->cur_bel);
            sl->has_saved_p = 1;
        } else {
            sl->has_saved_p = 0;
        }

        UTT4Obs obs;
        utt4_obs_from_state(&sl->game, p, &obs);
        sl->tree.exact_mode = 0;
        sl->tree.use_belief = sp->use_belief;
        utt4_tree_start(&sl->tree, &obs, iters, sp->c_puct, sp->fpu_reduction, d_eps, sl->is_full_move, utt4_rng_next(&sl->rng));
        sl->mode = UTT4_SP_SLOT_TREE;
        if (sl->tree.state == UTT4_TREE_DONE) {
            int mv = sl->tree.best_move;
            if (!((lm >> mv) & 1ULL)) mv = __builtin_ctzll(lm);
            utt4_step_one(&sl->game, mv);
            continue;
        }
        return;
    }
}

void *c_utt4_sp_create(
    int batch_size, int full_iters, int fast_iters, double full_prob,
    double c_puct, double fpu_reduction, double dirichlet_eps,
    int pass_cands, int endgame_tricks_left, int use_belief, uint64_t seed
) {
    if (batch_size < 1) batch_size = 1;
    int max_iters = (full_iters > fast_iters) ? full_iters : fast_iters;
    int max_nodes = (max_iters > 0 ? max_iters : 1) * 14 + 256;

    UTT4SelfPlayPool *sp = (UTT4SelfPlayPool *)calloc(1, sizeof(UTT4SelfPlayPool));
    sp->batch_size = batch_size;
    sp->max_nodes = max_nodes;
    sp->full_iters = full_iters;
    sp->fast_iters = fast_iters;
    sp->full_prob = full_prob;
    sp->c_puct = c_puct;
    sp->fpu_reduction = fpu_reduction;
    sp->dirichlet_eps = dirichlet_eps;
    sp->pass_cands = pass_cands;
    sp->endgame_tricks_left = endgame_tricks_left;
    sp->use_belief = use_belief ? 1 : 0;

    sp->slots = (UTT4SPSlot *)calloc((size_t)batch_size, sizeof(UTT4SPSlot));
    sp->v_slot_map = (int *)calloc((size_t)batch_size, sizeof(int));
    sp->v_kind = (int *)calloc((size_t)batch_size, sizeof(int));
    sp->p_slot_map = (int *)calloc((size_t)batch_size, sizeof(int));

    UTT4Rng master;
    utt4_rng_seed(&master, seed);
    for (int i = 0; i < batch_size; i++) {
        UTT4SPSlot *sl = &sp->slots[i];
        sl->tree.pool = (UTT4PUCTNode *)malloc((size_t)max_nodes * sizeof(UTT4PUCTNode));
        sl->tree.max_nodes = max_nodes;
        sl->tree.state = UTT4_TREE_DONE;
        sl->h_vc = (float *)malloc((size_t)64 * 52 * UTT4_VC_DIM * sizeof(float));
        sl->h_vs = (float *)malloc((size_t)64 * 4 * UTT4_VS_DIM * sizeof(float));
        sl->h_vg = (float *)malloc((size_t)64 * UTT4_VG_DIM * sizeof(float));
        sl->h_vcl = (float *)malloc((size_t)64 * UTT4_MAX_CLAUSES * UTT4_CL_DIM * sizeof(float));
        utt4_rng_seed(&sl->rng, utt4_rng_next(&master));
        sl->mode = UTT4_SP_SLOT_DONE;
    }
    return (void *)sp;
}

void c_utt4_sp_destroy(void *handle) {
    UTT4SelfPlayPool *sp = (UTT4SelfPlayPool *)handle;
    if (!sp) return;
    for (int i = 0; i < sp->batch_size; i++) {
        free(sp->slots[i].tree.pool);
        free(sp->slots[i].h_vc);
        free(sp->slots[i].h_vs);
        free(sp->slots[i].h_vg);
        free(sp->slots[i].h_vcl);
    }
    free(sp->slots);
    free(sp->v_slot_map);
    free(sp->v_kind);
    free(sp->p_slot_map);
    free(sp);
}

void c_utt4_sp_start_round(
    void *handle,
    const TrickRulesV4 *rules_arr,
    int n_hands,
    float *out_vc, float *out_vs, float *out_vg, float *out_vcl,
    float *out_vy, float *out_vmask, float *out_vaux, float *out_vq, float *out_vq_valid, int max_v_rows,
    float *out_pc, float *out_ps, float *out_pg, float *out_pcl,
    uint8_t *out_pm, float *out_ppi, uint8_t *out_pbel, int max_p_rows,
    float *out_pass_pc, float *out_pass_ps, float *out_pass_pg, float *out_pass_pcl,
    uint8_t *out_pass_hm, float *out_pass_tgt, int max_pass_rows,
    float *out_bid_pc, float *out_bid_ps, float *out_bid_pg, float *out_bid_pcl,
    uint8_t *out_bid_mask, int32_t *out_bid_tgt, int max_bid_rows
) {
    UTT4SelfPlayPool *sp = (UTT4SelfPlayPool *)handle;
    sp->rules_queue = rules_arr;
    sp->total_hands = n_hands;
    sp->next_hand_idx = 0;
    sp->completed_hands = 0;

    sp->out_vc = out_vc; sp->out_vs = out_vs; sp->out_vg = out_vg; sp->out_vcl = out_vcl;
    sp->out_vy = out_vy; sp->out_vmask = out_vmask; sp->out_vaux = out_vaux;
    sp->out_vq = out_vq; sp->out_vq_valid = out_vq_valid;
    sp->max_v_rows = max_v_rows; sp->v_total = 0;

    sp->out_pc = out_pc; sp->out_ps = out_ps; sp->out_pg = out_pg; sp->out_pcl = out_pcl;
    sp->out_pm = out_pm; sp->out_ppi = out_ppi; sp->out_pbel = out_pbel;
    sp->max_p_rows = max_p_rows; sp->p_total = 0;

    sp->out_pass_pc = out_pass_pc; sp->out_pass_ps = out_pass_ps;
    sp->out_pass_pg = out_pass_pg; sp->out_pass_pcl = out_pass_pcl;
    sp->out_pass_hm = out_pass_hm; sp->out_pass_tgt = out_pass_tgt;
    sp->max_pass_rows = max_pass_rows; sp->pass_total = 0;

    sp->out_bid_pc = out_bid_pc; sp->out_bid_ps = out_bid_ps;
    sp->out_bid_pg = out_bid_pg; sp->out_bid_pcl = out_bid_pcl;
    sp->out_bid_mask = out_bid_mask; sp->out_bid_tgt = out_bid_tgt;
    sp->max_bid_rows = max_bid_rows; sp->bid_total = 0;

    for (int i = 0; i < sp->batch_size; i++) {
        utt4_sp_start_next_hand(sp, &sp->slots[i]);
    }
}

void c_utt4_sp_prepare(
    void *handle,
    float *out_vc, float *out_vs, float *out_vg, float *out_vcl, int32_t *out_nv,
    float *out_pc, float *out_ps, float *out_pg, float *out_pcl, uint8_t *out_pm, int32_t *out_np
) {
    UTT4SelfPlayPool *sp = (UTT4SelfPlayPool *)handle;
    int nv = 0, np = 0;
    for (int i = 0; i < sp->batch_size; i++) {
        UTT4SPSlot *sl = &sp->slots[i];
        if (sl->mode == UTT4_SP_SLOT_DONE) continue;
        if (sl->mode == UTT4_SP_SLOT_PASS_EVAL) {
            utt4_encode_v_one(
                &sl->pass_sim, sl->pass_seat,
                out_vc + (size_t)nv * 52 * UTT4_VC_DIM,
                out_vs + (size_t)nv * 4 * UTT4_VS_DIM,
                out_vg + (size_t)nv * UTT4_VG_DIM,
                out_vcl + (size_t)nv * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            sp->v_slot_map[nv] = i;
            sp->v_kind[nv] = 1;
            nv++;
            continue;
        }
        if (sl->mode == UTT4_SP_SLOT_BID_EVAL) {
            utt4_encode_v_one(
                &sl->bid_sim, sl->bid_seat,
                out_vc + (size_t)nv * 52 * UTT4_VC_DIM,
                out_vs + (size_t)nv * 4 * UTT4_VS_DIM,
                out_vg + (size_t)nv * UTT4_VG_DIM,
                out_vcl + (size_t)nv * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            sp->v_slot_map[nv] = i;
            sp->v_kind[nv] = 2;
            nv++;
            continue;
        }
        UTT4PuctTree *t = &sl->tree;
        if (t->state == UTT4_TREE_NEED_LEAF_V || t->state == UTT4_TREE_NEED_LEAF_VP) {
            utt4_encode_v_one(
                &t->sim, t->pending_v_ref,
                out_vc + (size_t)nv * 52 * UTT4_VC_DIM,
                out_vs + (size_t)nv * 4 * UTT4_VS_DIM,
                out_vg + (size_t)nv * UTT4_VG_DIM,
                out_vcl + (size_t)nv * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            sp->v_slot_map[nv] = i;
            sp->v_kind[nv] = 0;
            nv++;
        }
        if (t->state == UTT4_TREE_NEED_ROOT_P || t->state == UTT4_TREE_NEED_MID_P || t->state == UTT4_TREE_NEED_LEAF_VP) {
            int player = (t->state == UTT4_TREE_NEED_ROOT_P) ? (int)t->obs.player : (int)t->sim.current_player;
            utt4_encode_p_one(
                &t->sim, player, t->pending_lm,
                out_pc + (size_t)np * 52 * UTT4_PC_DIM,
                out_ps + (size_t)np * 4 * UTT4_PS_DIM,
                out_pg + (size_t)np * UTT4_PG_DIM,
                out_pcl + (size_t)np * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            uint8_t *mr = out_pm + (size_t)np * 52;
            for (int c = 0; c < 52; c++) mr[c] = (uint8_t)((t->pending_lm >> c) & 1ULL);
            sp->p_slot_map[np++] = i;
        }
    }
    sp->last_nv = nv;
    sp->last_np = np;
    *out_nv = nv;
    *out_np = np;
}

void c_utt4_sp_apply(
    void *handle,
    const float *in_v_rel,
    const float *in_p_probs,
    const float *in_p_belief
) {
    UTT4SelfPlayPool *sp = (UTT4SelfPlayPool *)handle;
    int v_idx[1024], p_idx[1024], v_knd[1024];
    int use_heap = (sp->batch_size > 1024);
    int *vi = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : v_idx;
    int *pi = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : p_idx;
    int *vk = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : v_knd;
    for (int i = 0; i < sp->batch_size; i++) { vi[i] = -1; pi[i] = -1; vk[i] = 0; }
    for (int k = 0; k < sp->last_nv; k++) {
        int slot = sp->v_slot_map[k];
        vi[slot] = k;
        vk[slot] = sp->v_kind[k];
    }
    for (int k = 0; k < sp->last_np; k++) pi[sp->p_slot_map[k]] = k;

    for (int i = 0; i < sp->batch_size; i++) {
        if (vi[i] < 0 && pi[i] < 0) continue;
        UTT4SPSlot *sl = &sp->slots[i];

        if (sl->mode == UTT4_SP_SLOT_PASS_EVAL && vi[i] >= 0 && vk[i] == 1) {
            float val = in_v_rel[(size_t)vi[i] * 4 + 0];
            if (val > sl->pass_best_val) {
                sl->pass_best_val = val;
                sl->pass_best_mask = sl->pass_cand_masks[sl->pass_cand_idx];
            }
            sl->pass_cand_idx++;
            if (sl->pass_cand_idx < sl->pass_num_cands) {
                utt4_sp_build_pass_sim(sl);
            } else {
                /* Record PassHead training target BEFORE swap! */
                utt4_sp_record_pass_sample(sp, sl, sl->pass_seat, sl->pass_best_mask);
                sl->game.pending_pass[sl->pass_seat] = sl->pass_best_mask;
                utt4_finish_pass_swap(&sl->game);
                utt4_sp_enter_bidding_or_play(sp, sl);
            }
            continue;
        }

        if (sl->mode == UTT4_SP_SLOT_BID_EVAL && vi[i] >= 0 && vk[i] == 2) {
            float val = in_v_rel[(size_t)vi[i] * 4 + 0];
            if (val > sl->bid_best_val) {
                sl->bid_best_val = val;
                sl->bid_best = sl->bid_cand;
            }
            int hs = (int)sl->game.rules.hand_size;
            sl->bid_cand++;
            while (sl->bid_cand <= hs && !utt4_sp_bid_is_legal(&sl->game, sl->bid_seat, sl->bid_cand)) {
                sl->bid_cand++;
            }
            if (sl->bid_cand <= hs) {
                utt4_sp_build_bid_sim(sl);
            } else {
                /* Record clean V-optimal bid for BidHead BEFORE exploration noise! */
                utt4_sp_record_bid_sample(sp, sl, sl->bid_seat, sl->bid_best);
                /* 15% +/-1 exploration noise so V learns both successful and busted contracts/NILs */
                int chosen = sl->bid_best;
                if (utt4_rng_uniform(&sl->rng) < 0.15) {
                    int delta = (utt4_rng_next(&sl->rng) & 1ULL) ? 1 : -1;
                    if (utt4_sp_bid_is_legal(&sl->game, sl->bid_seat, chosen + delta)) chosen += delta;
                }
                sl->game.rules.bids[sl->bid_seat] = (int8_t)chosen;
                sl->bid_seat++;
                if (sl->bid_seat < (int)sl->game.rules.num_players) {
                    sl->bid_cand = 0;
                    sl->bid_best = 0;
                    sl->bid_best_val = -1e9f;
                    while (sl->bid_cand <= hs && !utt4_sp_bid_is_legal(&sl->game, sl->bid_seat, sl->bid_cand)) {
                        sl->bid_cand++;
                    }
                    utt4_sp_build_bid_sim(sl);
                } else {
                    utt4_finalize_rules(&sl->game.rules);
                    int np = (int)sl->game.rules.num_players;
                    for (int rp = 0; rp < np; rp++) utt4_sp_record_v_snapshot(sl, rp);
                    utt4_sp_advance_slot(sp, sl);
                }
            }
            continue;
        }

        const float *vp = (vi[i] >= 0) ? (in_v_rel + (size_t)vi[i] * 4) : NULL;
        const float *pp = (pi[i] >= 0) ? (in_p_probs + (size_t)pi[i] * 52) : NULL;
        const float *bp = (pi[i] >= 0 && in_p_belief != NULL) ? (in_p_belief + (size_t)pi[i] * 52 * 4) : NULL;
        utt4_tree_apply(&sl->tree, vp, pp, bp);

        if (sl->tree.state == UTT4_TREE_DONE) {
            int mv = sl->tree.best_move;
            uint64_t lm = utt4_legal_mask(&sl->game);
            if (!((lm >> mv) & 1ULL)) mv = __builtin_ctzll(lm);

            if (sl->has_saved_p && sp->p_total < sp->max_p_rows) {
                int pt = sp->p_total++;
                memcpy(sp->out_pc + (size_t)pt * 52 * UTT4_PC_DIM, sl->cur_pc, 52 * UTT4_PC_DIM * sizeof(float));
                memcpy(sp->out_ps + (size_t)pt * 4 * UTT4_PS_DIM, sl->cur_ps, 4 * UTT4_PS_DIM * sizeof(float));
                memcpy(sp->out_pg + (size_t)pt * UTT4_PG_DIM, sl->cur_pg, UTT4_PG_DIM * sizeof(float));
                memcpy(sp->out_pcl + (size_t)pt * UTT4_MAX_CLAUSES * UTT4_CL_DIM, sl->cur_pcl, UTT4_MAX_CLAUSES * UTT4_CL_DIM * sizeof(float));
                memcpy(sp->out_pm + (size_t)pt * 52, sl->cur_pm, 52 * sizeof(uint8_t));
                memcpy(sp->out_ppi + (size_t)pt * 52, sl->tree.root_pi, 52 * sizeof(float));
                memcpy(sp->out_pbel + (size_t)pt * 52, sl->cur_bel, 52 * sizeof(uint8_t));
                sl->has_saved_p = 0;
            }
            /* Record KataGo Q_root V snapshot on full-search plies BEFORE stepping mv! */
            if (sl->is_full_move && sl->tree.root_q_cnt >= 32) {
                float q_abs[4];
                double inv_qc = 1.0 / (double)sl->tree.root_q_cnt;
                for (int rp = 0; rp < 4; rp++) q_abs[rp] = (float)(sl->tree.root_q_sum[rp] * inv_qc);
                utt4_sp_record_v_snapshot_q(sl, (int)sl->game.current_player, q_abs);
            }

            if (sl->is_full_move && sl->game.trick_index < 2) {
                double u = utt4_rng_uniform(&sl->rng);
                double acc = 0.0;
                uint64_t m = lm;
                while (m) {
                    int c = __builtin_ctzll(m); m &= (m - 1ULL);
                    acc += (double)sl->tree.root_pi[c];
                    if (u <= acc) { mv = c; break; }
                }
            }

            utt4_step_one(&sl->game, mv);
            if (!sl->is_full_move && utt4_sp_should_record_v(sl)) {
                utt4_sp_record_v_snapshot(sl, (int)sl->game.current_player);
            }
            utt4_sp_advance_slot(sp, sl);
        }
    }
    if (use_heap) { free(vi); free(pi); free(vk); }
}

static inline void utt4_fast_rollout_rel(const UTT4State *src, int ref, int n_rollouts, UTT4Rng *rng, float *out_rel4) {
    int np = (int)src->rules.num_players;
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    for (int r = 0; r < n_rollouts; r++) {
        UTT4State sim = *src;
        while (!sim.done) {
            uint64_t lm = utt4_legal_mask(&sim);
            if (!lm) break;
            int cnt = __builtin_popcountll(lm);
            utt4_step_one(&sim, utt4_pick_kth_bit(lm, (int)utt4_rng_bound(rng, (uint32_t)cnt)));
        }
        float fr[4];
        utt4_compute_rewards(&sim, fr);
        for (int off = 0; off < 4; off++) {
            int p = (off < np) ? ((ref + off) % np) : -1;
            acc[off] += (p >= 0) ? (double)fr[p] : 0.0;
        }
    }
    double inv = 1.0 / (double)n_rollouts;
    for (int off = 0; off < 4; off++) out_rel4[off] = (float)(acc[off] * inv);
}

/* Pure-C rollout bootstrap runner for Round 0 (zero GPU calls, multi-core friendly!) */
void c_utt4_sp_run_rollout_round(void *handle) {
    UTT4SelfPlayPool *sp = (UTT4SelfPlayPool *)handle;
    int B = sp->batch_size;
    float *v_buf = (float *)malloc((size_t)B * 4 * sizeof(float));
    float *p_buf = (float *)malloc((size_t)B * 52 * sizeof(float));
    if (!v_buf || !p_buf) { free(v_buf); free(p_buf); return; }

    for (;;) {
        int nv = 0, np = 0;
        for (int i = 0; i < B; i++) {
            UTT4SPSlot *sl = &sp->slots[i];
            if (sl->mode == UTT4_SP_SLOT_DONE) continue;
            if (sl->mode == UTT4_SP_SLOT_PASS_EVAL) {
                utt4_fast_rollout_rel(&sl->pass_sim, sl->pass_seat, 2, &sl->rng, v_buf + (size_t)nv * 4);
                sp->v_slot_map[nv] = i;
                sp->v_kind[nv] = 1;
                nv++;
                continue;
            }
            if (sl->mode == UTT4_SP_SLOT_BID_EVAL) {
                utt4_fast_rollout_rel(&sl->bid_sim, sl->bid_seat, 2, &sl->rng, v_buf + (size_t)nv * 4);
                sp->v_slot_map[nv] = i;
                sp->v_kind[nv] = 2;
                nv++;
                continue;
            }
            UTT4PuctTree *t = &sl->tree;
            if (t->state == UTT4_TREE_NEED_LEAF_V || t->state == UTT4_TREE_NEED_LEAF_VP) {
                utt4_fast_rollout_rel(&t->sim, t->pending_v_ref, 1, &sl->rng, v_buf + (size_t)nv * 4);
                sp->v_slot_map[nv] = i;
                sp->v_kind[nv] = 0;
                nv++;
            }
            if (t->state == UTT4_TREE_NEED_ROOT_P || t->state == UTT4_TREE_NEED_MID_P || t->state == UTT4_TREE_NEED_LEAF_VP) {
                uint64_t lm = t->pending_lm;
                int lcnt = __builtin_popcountll(lm);
                float u = (lcnt > 0) ? (1.0f / (float)lcnt) : 0.0f;
                float *pr = p_buf + (size_t)np * 52;
                for (int c = 0; c < 52; c++) pr[c] = ((lm >> c) & 1ULL) ? u : 0.0f;
                sp->p_slot_map[np++] = i;
            }
        }
        sp->last_nv = nv;
        sp->last_np = np;
        if (nv == 0 && np == 0) break;
        c_utt4_sp_apply(handle, v_buf, p_buf, NULL);
    }

    free(v_buf);
    free(p_buf);
}

void c_utt4_sp_get_counts(
    void *handle, int32_t *out_completed, int32_t *out_v_total, int32_t *out_p_total, int32_t *out_pass_total, int32_t *out_bid_total
) {
    UTT4SelfPlayPool *sp = (UTT4SelfPlayPool *)handle;
    *out_completed = (int32_t)sp->completed_hands;
    *out_v_total = (int32_t)sp->v_total;
    *out_p_total = (int32_t)sp->p_total;
    *out_pass_total = (int32_t)sp->pass_total;
    if (out_bid_total != NULL) *out_bid_total = (int32_t)sp->bid_total;
}

/* ---- Batched GPU Pass Planning (Supports k=1..4 + Smart PassHead-Modeled Opponent Passes!) ---- */

/* Step 1: Sample `num_worlds` opponent hands & encode each opponent's pass-phase P state for PassHead */
int c_utt4_sample_pass_worlds(
    const UTT4Obs *obs,
    int num_worlds,
    uint64_t seed,
    uint64_t *out_opp_hands, /* num_worlds x 4 (all seats, me=my_hand) */
    float *out_pc,           /* (num_worlds * (np-1)) x 52 x UTT4_PC_DIM */
    float *out_ps,           /* (num_worlds * (np-1)) x 4  x UTT4_PS_DIM */
    float *out_pg,           /* (num_worlds * (np-1)) x UTT4_PG_DIM */
    float *out_pcl,          /* (num_worlds * (np-1)) x 4  x UTT4_CL_DIM */
    uint8_t *out_hm          /* (num_worlds * (np-1)) x 52 */
) {
    int np = (int)obs->rules.num_players;
    int hs = (int)obs->rules.hand_size;
    int me = (int)obs->player;
    uint64_t known = obs->my_hand;
    if (obs->rules.trump_indicator_card >= 0 && obs->rules.trump_indicator_card < 52) {
        known |= (1ULL << (int)obs->rules.trump_indicator_card);
    }
    int rem[52], n_rem = 0;
    uint64_t rm = UTT4_FULL_DECK & ~known;
    while (rm) { int c = __builtin_ctzll(rm); rm &= (rm - 1ULL); rem[n_rem++] = c; }
    if (n_rem < (np - 1) * hs) return 0;

    UTT4Rng r;
    utt4_rng_seed(&r, seed);
    size_t row = 0;
    for (int w = 0; w < num_worlds; w++) {
        for (int i = n_rem - 1; i > 0; i--) {
            int j = (int)utt4_rng_bound(&r, (uint32_t)(i + 1));
            int tmp = rem[i]; rem[i] = rem[j]; rem[j] = tmp;
        }
        uint64_t hands[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
        hands[me] = obs->my_hand;
        int idx = 0;
        for (int p = 0; p < np; p++) {
            if (p == me) continue;
            uint64_t h = 0ULL;
            for (int k = 0; k < hs; k++) h |= (1ULL << rem[idx++]);
            hands[p] = h;
        }
        for (int p = 0; p < 4; p++) out_opp_hands[(size_t)w * 4 + p] = hands[p];

        UTT4State tmp;
        memset(&tmp, 0, sizeof(UTT4State));
        tmp.rules = obs->rules;
        utt4_finalize_rules(&tmp.rules);
        for (int p = 0; p < np; p++) tmp.hands[p] = hands[p];
        tmp.phase = 1;
        tmp.starter = obs->starter;
        tmp.moon_shooter = -1;
        tmp.last_trick_winner = -1;

        for (int p = 0; p < np; p++) {
            if (p == me) continue;
            tmp.current_player = (uint8_t)p;
            utt4_encode_p_one(
                &tmp, p, hands[p],
                out_pc + row * 52 * UTT4_PC_DIM,
                out_ps + row * 4 * UTT4_PS_DIM,
                out_pg + row * UTT4_PG_DIM,
                out_pcl + row * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            uint8_t *mr = out_hm + row * 52;
            for (int c = 0; c < 52; c++) mr[c] = (uint8_t)((hands[p] >> c) & 1ULL);
            row++;
        }
    }
    return (int)row;
}

/* Step 2: Given opponent hands & opponent pass masks (from PassHead!) + `nc` candidate pass masks for `me`,
 * encode all `num_worlds * nc` post-pass states for a 1-shot GPU V batch! */
void c_utt4_encode_pass_candidates(
    const UTT4Obs *obs,
    int num_worlds,
    const uint64_t *world_hands_4w, /* num_worlds x 4 */
    const uint64_t *opp_pass_4w,    /* num_worlds x 4 (opp_pass[me] ignored) */
    const uint64_t *cand_masks,     /* nc */
    int nc,
    float *out_vc,
    float *out_vs,
    float *out_vg,
    float *out_vcl
) {
    int np = (int)obs->rules.num_players;
    int me = (int)obs->player;
    uint8_t pd = obs->rules.pass_direction;
    int target = utt4_pass_target_seat(me, pd, np);

    UTT4State sim;
    size_t row = 0;
    for (int w = 0; w < num_worlds; w++) {
        uint64_t base_hands[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
        base_hands[me] = obs->my_hand;
        for (int p = 0; p < np; p++) {
            if (p == me) continue;
            base_hands[p] = world_hands_4w[(size_t)w * 4 + p] & ~opp_pass_4w[(size_t)w * 4 + p];
        }
        for (int p = 0; p < np; p++) {
            if (p == me) continue;
            base_hands[utt4_pass_target_seat(p, pd, np)] |= opp_pass_4w[(size_t)w * 4 + p];
        }

        memset(&sim, 0, sizeof(UTT4State));
        sim.rules = obs->rules;
        utt4_finalize_rules(&sim.rules);
        sim.starter = obs->starter;
        sim.moon_shooter = -1;
        sim.last_trick_winner = -1;

        for (int ci = 0; ci < nc; ci++) {
            uint64_t pm = cand_masks[ci];
            for (int p = 0; p < np; p++) sim.hands[p] = base_hands[p];
            sim.hands[me] &= ~pm;
            sim.hands[target] |= pm;
            int st = utt4_find_starter(&sim);
            sim.current_player = (uint8_t)st;
            sim.trick_leader = (uint8_t)st;
            utt4_encode_v_one(
                &sim, me,
                out_vc + row * 52 * UTT4_VC_DIM,
                out_vs + row * 4 * UTT4_VS_DIM,
                out_vg + row * UTT4_VG_DIM,
                out_vcl + row * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            row++;
        }
    }
}

/* ---- Batched GPU Bidding Encoder (Zero-Shot V-Guided Bidding for Spades/Oh Hell/Elevator!) ---- */

int c_utt4_encode_bid_batch(
    const UTT4Obs *obs,
    int num_worlds,
    uint64_t seed,
    int32_t *out_legal_bids, /* max 14 */
    float *out_vc,
    float *out_vs,
    float *out_vg,
    float *out_vcl
) {
    int np = (int)obs->rules.num_players;
    int hs = (int)obs->rules.hand_size;
    int me = (int)obs->player;

    UTT4State dummy;
    memset(&dummy, 0, sizeof(UTT4State));
    dummy.rules = obs->rules;
    utt4_finalize_rules(&dummy.rules);

    int nb = 0;
    for (int b = 0; b <= hs; b++) {
        if (utt4_sp_bid_is_legal(&dummy, me, b)) out_legal_bids[nb++] = b;
    }
    if (nb <= 0) return 0;

    UTT4DetSpec sp;
    utt4_build_det_spec(obs, &sp);
    UTT4Rng r;
    utt4_rng_seed(&r, seed);

    int avg_b = utt4_default_unbid(&dummy.rules);
    size_t row = 0;
    for (int w = 0; w < num_worlds; w++) {
        UTT4State sim;
        if (!utt4_determinize_one(obs, &sp, NULL, &sim, &r)) continue;
        for (int q = 0; q < np; q++) {
            if (q != me && sim.rules.bids[q] < 0) sim.rules.bids[q] = (int8_t)avg_b;
        }
        for (int bi = 0; bi < nb; bi++) {
            sim.rules.bids[me] = (int8_t)out_legal_bids[bi];
            utt4_finalize_rules(&sim.rules);
            utt4_encode_v_one(
                &sim, me,
                out_vc + row * 52 * UTT4_VC_DIM,
                out_vs + row * 4 * UTT4_VS_DIM,
                out_vg + row * UTT4_VG_DIM,
                out_vcl + row * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            row++;
        }
    }
    return nb;
}

/* ---- Phase 4 BidHead-Guided Opponent/Partner Bid Modeling Helpers ---- */

int c_utt4_sample_bid_worlds(
    const UTT4Obs *obs,
    int num_worlds,
    uint64_t seed,
    int32_t *out_legal_bids,  /* max 14 legal bids for `me` */
    int32_t *out_num_legal,   /* count of legal bids for `me` */
    uint64_t *out_world_hands,/* num_worlds x 4 */
    int32_t *out_unbid_seats, /* up to 3 unbid other seats in bid order */
    int32_t *out_num_unbid,   /* count of unbid other seats */
    float *out_pc,            /* (num_worlds * n_unbid) x 52 x UTT4_PC_DIM */
    float *out_ps,            /* (num_worlds * n_unbid) x 4  x UTT4_PS_DIM */
    float *out_pg,            /* (num_worlds * n_unbid) x UTT4_PG_DIM */
    float *out_pcl,           /* (num_worlds * n_unbid) x 4  x UTT4_CL_DIM */
    uint8_t *out_bmask        /* (num_worlds * n_unbid) x 14 */
) {
    int np = (int)obs->rules.num_players;
    int hs = (int)obs->rules.hand_size;
    int me = (int)obs->player;

    UTT4State dummy;
    memset(&dummy, 0, sizeof(UTT4State));
    dummy.rules = obs->rules;
    utt4_finalize_rules(&dummy.rules);

    int nb = 0;
    for (int b = 0; b <= hs; b++) {
        if (utt4_sp_bid_is_legal(&dummy, me, b)) out_legal_bids[nb++] = b;
    }
    *out_num_legal = nb;
    if (nb <= 0) { *out_num_unbid = 0; return 0; }

    int nu = 0;
    for (int q = 0; q < np; q++) {
        if (q != me && obs->rules.bids[q] < 0) out_unbid_seats[nu++] = q;
    }
    *out_num_unbid = nu;

    UTT4DetSpec sp;
    utt4_build_det_spec(obs, &sp);
    UTT4Rng r;
    utt4_rng_seed(&r, seed);

    int got_w = 0;
    size_t row = 0;
    for (int w = 0; w < num_worlds; w++) {
        UTT4State sim;
        if (!utt4_determinize_one(obs, &sp, NULL, &sim, &r)) continue;
        int st = utt4_find_starter(&sim);
        sim.current_player = (uint8_t)st;
        sim.trick_leader = (uint8_t)st;
        for (int p = 0; p < 4; p++) out_world_hands[(size_t)got_w * 4 + p] = (p < np) ? sim.hands[p] : 0ULL;
        for (int ui = 0; ui < nu; ui++) {
            int seat = out_unbid_seats[ui];
            utt4_encode_p_one(
                &sim, seat, sim.hands[seat],
                out_pc + row * 52 * UTT4_PC_DIM,
                out_ps + row * 4 * UTT4_PS_DIM,
                out_pg + row * UTT4_PG_DIM,
                out_pcl + row * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            uint8_t *bm = out_bmask + row * UTT4_MAX_BIDS;
            for (int b = 0; b < UTT4_MAX_BIDS; b++) {
                bm[b] = (b <= hs) ? 1u : 0u;
            }
            row++;
        }
        got_w++;
    }
    return got_w;
}

void c_utt4_encode_bid_candidates(
    const UTT4Obs *obs,
    int num_worlds,
    const uint64_t *world_hands_4w, /* num_worlds x 4 */
    const int8_t *world_bids_4w,    /* num_worlds x 4 (already-bid + BidHead-sampled opponent bids) */
    const int32_t *legal_bids,
    int num_legal,
    float *out_vc,
    float *out_vs,
    float *out_vg,
    float *out_vcl
) {
    int np = (int)obs->rules.num_players;
    int me = (int)obs->player;
    UTT4State sim;
    size_t row = 0;
    for (int w = 0; w < num_worlds; w++) {
        memset(&sim, 0, sizeof(UTT4State));
        sim.rules = obs->rules;
        for (int p = 0; p < np; p++) {
            sim.hands[p] = world_hands_4w[(size_t)w * 4 + p];
            sim.rules.bids[p] = world_bids_4w[(size_t)w * 4 + p];
        }
        sim.starter = obs->starter;
        sim.moon_shooter = -1;
        sim.last_trick_winner = -1;
        int st = utt4_find_starter(&sim);
        sim.current_player = (uint8_t)st;
        sim.trick_leader = (uint8_t)st;
        for (int bi = 0; bi < num_legal; bi++) {
            sim.rules.bids[me] = (int8_t)legal_bids[bi];
            utt4_finalize_rules(&sim.rules);
            utt4_encode_v_one(
                &sim, me,
                out_vc + row * 52 * UTT4_VC_DIM,
                out_vs + row * 4 * UTT4_VS_DIM,
                out_vg + row * UTT4_VG_DIM,
                out_vcl + row * UTT4_MAX_CLAUSES * UTT4_CL_DIM
            );
            row++;
        }
    }
}
