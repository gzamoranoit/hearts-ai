/*
 * Universal Trick-Taking (UTT) Parameterized C11 Bitboard Engine.
 *
 * One compiled engine covering arbitrary 4-player, 52-card, 13-trick
 * trick-taking games via `TrickRules`:
 *   - Arbitrary signed card_val[52] + trick_val (avoid-points, capture-points, mixed)
 *   - Optional trump suit + must_trump_if_void + must_overtrump
 *   - Optional broken_suit lead restriction + first_trick_no_penalty + lead_two_of_clubs
 *   - FFA (4 solo) OR 2v2 partnerships (0+2 vs 1+3)
 *   - General 100% penalty-sweep / slam moon_mode
 *   - 0, 2, or 3-card passing phase
 *
 * Provides:
 *   - Single-env & vectorized `VecUTTEnv` batch reset/step/mask/rewards
 *   - Constraint-aware bitboard determinizer (`utt_determinize_one`)
 *   - Generalized exact 4-card Max^n endgame solver (`c_utt_pimc_maxn_act`)
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define UTT_NUM_PLAYERS 4
#define UTT_NUM_SUITS   4
#define UTT_NUM_CARDS   52
#define UTT_HAND_SIZE   13

static const uint64_t UTT_SUIT_MASK[4] = {
    0x1FFFULL,
    0x1FFFULL << 13,
    0x1FFFULL << 26,
    0x1FFFULL << 39,
};
static const uint64_t UTT_FULL_DECK = (1ULL << 52) - 1ULL;

typedef struct {
    uint64_t penalty_mask;
    float card_val[52];
    float trick_val;
    float neg_mass;
    uint8_t card_power[52];         /* 0..12 relative winning strength per card (default c % 13) */
    int8_t trump_suit;              /* -1 = none, 0..3 = suit */
    uint8_t must_trump_if_void;     /* 0 or 1 */
    uint8_t must_overtrump;         /* 0 or 1 */
    int8_t broken_suit;             /* -1 = none, 0..3 = suit restricted until broken */
    uint8_t first_trick_no_penalty; /* 0 or 1 */
    int8_t forced_opening_card;     /* -1 = none, 0..51 = forced Trick-0 lead (Hearts: 0 = 2♣) */
    uint8_t team_mode;              /* 0 = FFA, 1 = 2v2 (0+2 vs 1+3) */
    uint8_t moon_mode;              /* 0 = off, 1 = 100% negative sweep / slam flip */
    uint8_t pass_count;             /* 0, 2, or 3 */
    uint8_t pass_direction;         /* 0=hold, 1=left, 2=across, 3=right */
    uint8_t _pad[2];
} TrickRules;

typedef struct {
    TrickRules rules;
    uint64_t hands[4];
    uint64_t played;
    uint64_t completed_by[4];
    uint64_t pending_pass[4];
    uint64_t passed_cards[4];
    uint64_t received_cards[4];
    float card_score[4];
    float neg_score[4];
    float pos_score[4];
    uint8_t tricks_won[4];
    uint8_t trick_players[4];
    uint8_t trick_cards[4];
    uint8_t voids[4];
    uint8_t current_player;
    uint8_t trick_leader;
    uint8_t starter;
    uint8_t trick_index;
    uint8_t trick_len;
    uint8_t suit_broken;
    uint8_t done;
    int8_t moon_shooter;
    uint8_t ply;
    uint8_t phase;                  /* 0 = play, 1 = pass */
    uint8_t hist_player[52];
    uint8_t hist_card[52];
} UTTState;

typedef struct {
    TrickRules rules;
    uint64_t my_hand;
    uint64_t played;
    uint64_t completed_by[4];
    uint64_t pinned_mask;
    uint64_t pending_pass;
    uint64_t passed_mask;
    uint64_t received_mask;
    float card_score[4];
    float neg_score[4];
    float pos_score[4];
    uint8_t tricks_won[4];
    uint8_t hand_sizes[4];
    uint8_t trick_players[4];
    uint8_t trick_cards[4];
    uint8_t voids[4];
    uint8_t player;
    uint8_t trick_leader;
    uint8_t starter;
    uint8_t trick_index;
    uint8_t trick_len;
    uint8_t suit_broken;
    int8_t pinned_seat;
    uint8_t phase;
} UTTObs;

/* ---- Fast xoshiro256** PRNG ---- */
typedef struct {
    uint64_t s[4];
} UTTRng;

static inline uint64_t utt_splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void utt_rng_seed(UTTRng *r, uint64_t seed) {
    uint64_t x = seed ? seed : 0x123456789abcdefULL;
    for (int i = 0; i < 4; i++) r->s[i] = utt_splitmix64(&x);
}

static inline uint64_t utt_rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t utt_rng_next(UTTRng *r) {
    const uint64_t result = utt_rotl(r->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = utt_rotl(r->s[3], 45);
    return result;
}

static inline uint32_t utt_rng_bound(UTTRng *r, uint32_t bound) {
    if (bound <= 1u) return 0u;
    return (uint32_t)(((uint64_t)(uint32_t)utt_rng_next(r) * (uint64_t)bound) >> 32);
}

static inline int utt_pick_kth_bit(uint64_t mask, int k) {
    while (k-- > 0) mask &= (mask - 1ULL);
    return __builtin_ctzll(mask);
}

/* Recompute derived cached fields (`penalty_mask`, `neg_mass`) on TrickRules. */
static inline void utt_finalize_rules(TrickRules *rules) {
    uint64_t pm = 0ULL;
    float nm = 0.0f;
    for (int c = 0; c < 52; c++) {
        if (rules->card_val[c] < -1e-6f) {
            pm |= (1ULL << c);
            nm += -rules->card_val[c];
        }
    }
    rules->penalty_mask = pm;
    rules->neg_mass = nm;
}

static inline int utt_pass_target_seat(int seat, uint8_t pass_direction) {
    if (pass_direction == 1) return (seat + 1) & 3;
    if (pass_direction == 2) return (seat + 2) & 3;
    if (pass_direction == 3) return (seat + 3) & 3;
    return seat;
}

static inline int utt_highest_trump_power_on_trick(const UTTState *s, int tr) {
    int best = -1;
    if (tr < 0 || tr >= 4) return -1;
    for (int i = 0; i < s->trick_len; i++) {
        int c = (int)s->trick_cards[i];
        if ((c / 13) == tr) {
            int pw = (int)s->rules.card_power[c];
            if (pw > best) best = pw;
        }
    }
    return best;
}

static inline uint64_t utt_legal_mask(const UTTState *s) {
    if (s->done) return 0ULL;
    int p = (int)s->current_player;
    uint64_t hand = s->hands[p];
    if (!hand) return 0ULL;

    if (s->phase == 1) {
        return hand & ~s->pending_pass[p];
    }

    const TrickRules *R = &s->rules;

    /* Leading a trick */
    if (s->trick_len == 0) {
        if (s->trick_index == 0 && R->forced_opening_card >= 0 && R->forced_opening_card < 52) {
            uint64_t fbit = 1ULL << (int)R->forced_opening_card;
            if (hand & fbit) return fbit;
        }
        uint64_t legal = hand;
        if (R->broken_suit >= 0 && R->broken_suit < 4 && !s->suit_broken) {
            uint64_t non_br = legal & ~UTT_SUIT_MASK[R->broken_suit];
            if (non_br) legal = non_br;
        }
        if (s->trick_index == 0 && R->first_trick_no_penalty && R->penalty_mask) {
            uint64_t non_pen = legal & ~R->penalty_mask;
            if (non_pen) legal = non_pen;
        }
        return legal;
    }

    /* Following a trick */
    int led_suit = (int)s->trick_cards[0] / 13;
    uint64_t follow = hand & UTT_SUIT_MASK[led_suit];
    if (follow) {
        uint64_t legal = follow;
        if (s->trick_index == 0 && R->first_trick_no_penalty && R->penalty_mask) {
            uint64_t non_pen = legal & ~R->penalty_mask;
            if (non_pen) legal = non_pen;
        }
        if (R->must_overtrump && R->trump_suit == led_suit) {
            int top_tr = utt_highest_trump_power_on_trick(s, R->trump_suit);
            if (top_tr >= 0) {
                uint64_t higher = 0ULL;
                uint64_t m = legal;
                while (m) {
                    int c = __builtin_ctzll(m); m &= (m - 1ULL);
                    if ((int)R->card_power[c] > top_tr) higher |= (1ULL << c);
                }
                if (higher) legal = higher;
            }
        }
        return legal;
    }

    /* Void in led suit */
    uint64_t legal = hand;
    if (s->trick_index == 0 && R->first_trick_no_penalty && R->penalty_mask) {
        uint64_t non_pen = legal & ~R->penalty_mask;
        if (non_pen) legal = non_pen;
    }
    if (R->trump_suit >= 0 && R->trump_suit < 4 && R->must_trump_if_void) {
        uint64_t trumps = legal & UTT_SUIT_MASK[R->trump_suit];
        if (trumps) {
            legal = trumps;
            if (R->must_overtrump) {
                int top_tr = utt_highest_trump_power_on_trick(s, R->trump_suit);
                if (top_tr >= 0) {
                    uint64_t higher = 0ULL;
                    uint64_t m = trumps;
                    while (m) {
                        int c = __builtin_ctzll(m); m &= (m - 1ULL);
                        if ((int)R->card_power[c] > top_tr) higher |= (1ULL << c);
                    }
                    if (higher) legal = higher;
                }
            }
        }
    }
    return legal;
}

static inline int utt_find_starter(const UTTState *s) {
    if (s->rules.forced_opening_card >= 0 && s->rules.forced_opening_card < 52) {
        uint64_t fbit = 1ULL << (int)s->rules.forced_opening_card;
        for (int p = 0; p < 4; p++) {
            if (s->hands[p] & fbit) return p;
        }
    }
    return (int)s->starter;
}

static inline void utt_finish_pass_swap(UTTState *s) {
    uint8_t pd = s->rules.pass_direction;
    uint64_t sent[4];
    for (int p = 0; p < 4; p++) {
        sent[p] = s->pending_pass[p];
        s->passed_cards[p] = sent[p];
        s->hands[p] &= ~sent[p];
        s->pending_pass[p] = 0ULL;
        s->received_cards[p] = 0ULL;
    }
    for (int p = 0; p < 4; p++) {
        int dst = utt_pass_target_seat(p, pd);
        s->hands[dst] |= sent[p];
        s->received_cards[dst] = sent[p];
    }
    s->phase = 0;
    int st = utt_find_starter(s);
    s->current_player = (uint8_t)st;
    s->trick_leader = (uint8_t)st;
}

static inline void utt_reset_from_hands(
    UTTState *s, const TrickRules *rules, const uint64_t hands[4], int starter
) {
    memset(s, 0, sizeof(UTTState));
    s->rules = *rules;
    utt_finalize_rules(&s->rules);
    for (int p = 0; p < 4; p++) s->hands[p] = hands[p];
    s->starter = (uint8_t)(starter & 3);
    s->moon_shooter = -1;

    if (s->rules.pass_count > 0 && s->rules.pass_direction != 0) {
        s->phase = 1;
        s->current_player = 0;
        s->trick_leader = 0;
    } else {
        s->phase = 0;
        int st = utt_find_starter(s);
        s->current_player = (uint8_t)st;
        s->trick_leader = (uint8_t)st;
    }
}

static inline void utt_reset_random(UTTState *s, const TrickRules *rules, UTTRng *r) {
    int deck[52];
    for (int i = 0; i < 52; i++) deck[i] = i;
    for (int i = 51; i > 0; i--) {
        int j = (int)utt_rng_bound(r, (uint32_t)(i + 1));
        int tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp;
    }
    uint64_t hands[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    for (int i = 0; i < 52; i++) hands[i / 13] |= (1ULL << deck[i]);
    int starter = (int)utt_rng_bound(r, 4);
    utt_reset_from_hands(s, rules, hands, starter);
}

static inline int utt_trick_winner_idx(const UTTState *s) {
    int led_suit = (int)s->trick_cards[0] / 13;
    int tr = (int)s->rules.trump_suit;
    int win_idx = 0;
    int win_is_tr = (tr >= 0 && led_suit == tr) ? 1 : 0;
    int win_pw = (int)s->rules.card_power[s->trick_cards[0]];

    for (int i = 1; i < s->trick_len; i++) {
        int c = (int)s->trick_cards[i];
        int su = c / 13;
        int pw = (int)s->rules.card_power[c];
        int is_tr = (tr >= 0 && su == tr) ? 1 : 0;
        if (is_tr && !win_is_tr) {
            win_is_tr = 1;
            win_pw = pw;
            win_idx = i;
        } else if (is_tr == win_is_tr) {
            if ((is_tr || su == led_suit) && pw > win_pw) {
                win_pw = pw;
                win_idx = i;
            }
        }
    }
    return win_idx;
}

static inline int utt_trick_winner(const UTTState *s) {
    return (int)s->trick_players[utt_trick_winner_idx(s)];
}

static inline void utt_compute_rewards(const UTTState *s, float out[4]) {
    const TrickRules *R = &s->rules;
    float raw[4];

    if (s->moon_shooter >= 0 && s->moon_shooter < 4 && !R->team_mode) {
        int ms = (int)s->moon_shooter;
        if (R->neg_mass > 1e-6f) {
            for (int p = 0; p < 4; p++) {
                raw[p] = s->pos_score[p] + (float)s->tricks_won[p] * R->trick_val
                       + ((p == ms) ? 0.0f : -R->neg_mass);
            }
        } else {
            for (int p = 0; p < 4; p++) {
                raw[p] = s->pos_score[p] + ((p == ms) ? 0.0f : 13.0f * R->trick_val);
            }
        }
    } else {
        for (int p = 0; p < 4; p++) {
            raw[p] = s->card_score[p] + (float)s->tricks_won[p] * R->trick_val;
        }
    }

    if (R->team_mode) {
        float t0 = raw[0] + raw[2];
        float t1 = raw[1] + raw[3];
        out[0] = out[2] = t0;
        out[1] = out[3] = t1;
    } else {
        for (int p = 0; p < 4; p++) out[p] = raw[p];
    }
}

static inline void utt_step_one(UTTState *s, int action) {
    if (s->done) return;
    int p = (int)s->current_player;
    uint64_t bit = 1ULL << action;
    const TrickRules *R = &s->rules;

    if (s->phase == 1) {
        s->pending_pass[p] |= bit;
        int picked = __builtin_popcountll(s->pending_pass[p]);
        if (picked >= (int)R->pass_count) {
            if (p < 3) {
                s->current_player = (uint8_t)(p + 1);
            } else {
                utt_finish_pass_swap(s);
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

    if (s->trick_len < 4) {
        s->current_player = (uint8_t)((p + 1) & 3);
        return;
    }

    /* Complete trick */
    int winner = utt_trick_winner(s);
    float c_sum = 0.0f, neg_sum = 0.0f, pos_sum = 0.0f;
    for (int i = 0; i < 4; i++) {
        int c = (int)s->trick_cards[i];
        int cp = (int)s->trick_players[i];
        s->completed_by[cp] |= (1ULL << c);
        float v = R->card_val[c];
        c_sum += v;
        if (v < -1e-6f) neg_sum += -v;
        else if (v > 1e-6f) pos_sum += v;
    }

    s->card_score[winner] += c_sum;
    s->neg_score[winner] += neg_sum;
    s->pos_score[winner] += pos_sum;
    s->tricks_won[winner]++;
    s->trick_len = 0;
    s->trick_index++;
    s->trick_leader = (uint8_t)winner;
    s->current_player = (uint8_t)winner;

    if (s->trick_index >= UTT_HAND_SIZE) {
        s->done = 1;
        if (R->moon_mode && !R->team_mode) {
            if (R->neg_mass > 1e-6f) {
                for (int sp = 0; sp < 4; sp++) {
                    if (s->neg_score[sp] >= R->neg_mass - 1e-5f) {
                        s->moon_shooter = (int8_t)sp;
                        break;
                    }
                }
            } else if (R->trick_val < -1e-6f) {
                for (int sp = 0; sp < 4; sp++) {
                    if (s->tricks_won[sp] == UTT_HAND_SIZE) {
                        s->moon_shooter = (int8_t)sp;
                        break;
                    }
                }
            }
        }
    }
}

/* ---- Constraint-Aware Bitboard Determinizer (Exact Mirror of hearts_core.c) ---- */

typedef struct {
    int me;
    int others[3];
    int need[3];
    uint64_t pinned_for_other[3];
    uint8_t void_bits[3];
    uint64_t forbidden_mask[3];
    int any_void;
} UTTDetSpec;

static void utt_build_det_spec(const UTTObs *obs, UTTDetSpec *spec) {
    spec->me = (int)obs->player;
    int oi = 0;
    uint64_t pinned = (obs->phase == 0 && obs->pinned_seat >= 0 && obs->pinned_seat < 4)
        ? (obs->pinned_mask & ~(obs->my_hand | obs->played))
        : 0ULL;
    spec->any_void = 0;
    for (int p = 0; p < 4; p++) {
        if (p == spec->me) continue;
        spec->others[oi] = p;
        uint64_t pm = (p == obs->pinned_seat) ? pinned : 0ULL;
        spec->pinned_for_other[oi] = pm;
        int n_pin = __builtin_popcountll(pm);
        int need = (int)obs->hand_sizes[p] - n_pin;
        spec->need[oi] = (need > 0) ? need : 0;
        spec->void_bits[oi] = obs->voids[p];
        uint64_t fmask = 0ULL;
        for (int su = 0; su < 4; su++) {
            if (obs->voids[p] & (1u << su)) fmask |= UTT_SUIT_MASK[su];
        }
        spec->forbidden_mask[oi] = fmask;
        if (obs->voids[p]) spec->any_void = 1;
        oi++;
    }
}

static int utt_determinize_one(const UTTObs *obs, const UTTDetSpec *spec, UTTState *out, UTTRng *r) {
    uint64_t known = obs->my_hand | obs->played
                   | spec->pinned_for_other[0] | spec->pinned_for_other[1] | spec->pinned_for_other[2];
    uint64_t pool_mask = UTT_FULL_DECK & ~known;
    int pool[52];
    int n_pool = 0;
    uint64_t pm = pool_mask;
    while (pm) {
        int c = __builtin_ctzll(pm); pm &= (pm - 1ULL);
        pool[n_pool++] = c;
    }

    uint64_t assigned[3] = { spec->pinned_for_other[0], spec->pinned_for_other[1], spec->pinned_for_other[2] };

    if (!spec->any_void) {
        for (int i = n_pool - 1; i > 0; i--) {
            int j = (int)utt_rng_bound(r, (uint32_t)(i + 1));
            int tmp = pool[i]; pool[i] = pool[j]; pool[j] = tmp;
        }
        int pos = 0;
        for (int o = 0; o < 3; o++) {
            for (int k = 0; k < spec->need[o] && pos < n_pool; k++) {
                assigned[o] |= (1ULL << pool[pos++]);
            }
        }
    } else {
        int ok = 0;
        for (int attempt = 0; attempt < 64 && !ok; attempt++) {
            uint64_t cur[3] = { spec->pinned_for_other[0], spec->pinned_for_other[1], spec->pinned_for_other[2] };
            int rem[3] = { spec->need[0], spec->need[1], spec->need[2] };

            for (int i = n_pool - 1; i > 0; i--) {
                int j = (int)utt_rng_bound(r, (uint32_t)(i + 1));
                int tmp = pool[i]; pool[i] = pool[j]; pool[j] = tmp;
            }

            /* Assign most-constrained cards first (cards forbidden to 2 players, then 1, then 0) */
            int buckets[3][52];
            int bcnt[3] = { 0, 0, 0 };
            for (int i = 0; i < n_pool; i++) {
                int c = pool[i];
                uint64_t bit = 1ULL << c;
                int allow = 0;
                for (int o = 0; o < 3; o++) {
                    if ((spec->forbidden_mask[o] & bit) == 0ULL) allow++;
                }
                int b = (allow <= 1) ? 0 : ((allow == 2) ? 1 : 2);
                buckets[b][bcnt[b]++] = c;
            }

            int failed = 0;
            for (int b = 0; b < 3 && !failed; b++) {
                for (int i = 0; i < bcnt[b]; i++) {
                    int c = buckets[b][i];
                    uint64_t bit = 1ULL << c;
                    int tot_w = 0;
                    int cand_o[3], cand_w[3], nc = 0;
                    for (int o = 0; o < 3; o++) {
                        if (rem[o] > 0 && (spec->forbidden_mask[o] & bit) == 0ULL) {
                            cand_o[nc] = o;
                            cand_w[nc] = rem[o];
                            tot_w += rem[o];
                            nc++;
                        }
                    }
                    if (nc == 0) { failed = 1; break; }
                    int pick = (int)utt_rng_bound(r, (uint32_t)tot_w);
                    int chosen = cand_o[nc - 1];
                    int acc = 0;
                    for (int k = 0; k < nc; k++) {
                        acc += cand_w[k];
                        if (pick < acc) { chosen = cand_o[k]; break; }
                    }
                    cur[chosen] |= bit;
                    rem[chosen]--;
                }
            }
            if (!failed) {
                for (int o = 0; o < 3; o++) assigned[o] = cur[o];
                ok = 1;
            }
        }
        if (!ok) {
            /* Graceful unconstrained fallback */
            for (int i = n_pool - 1; i > 0; i--) {
                int j = (int)utt_rng_bound(r, (uint32_t)(i + 1));
                int tmp = pool[i]; pool[i] = pool[j]; pool[j] = tmp;
            }
            int pos = 0;
            for (int o = 0; o < 3; o++) {
                assigned[o] = spec->pinned_for_other[o];
                for (int k = 0; k < spec->need[o] && pos < n_pool; k++) {
                    assigned[o] |= (1ULL << pool[pos++]);
                }
            }
        }
    }

    memset(out, 0, sizeof(UTTState));
    out->rules = obs->rules;
    utt_finalize_rules(&out->rules);
    out->hands[spec->me] = obs->my_hand;
    for (int o = 0; o < 3; o++) out->hands[spec->others[o]] = assigned[o];
    out->played = obs->played;
    for (int p = 0; p < 4; p++) {
        out->completed_by[p] = obs->completed_by[p];
        out->card_score[p] = obs->card_score[p];
        out->neg_score[p] = obs->neg_score[p];
        out->pos_score[p] = obs->pos_score[p];
        out->tricks_won[p] = obs->tricks_won[p];
        out->voids[p] = obs->voids[p];
    }
    out->trick_len = obs->trick_len;
    for (int i = 0; i < obs->trick_len; i++) {
        out->trick_players[i] = obs->trick_players[i];
        out->trick_cards[i] = obs->trick_cards[i];
    }
    out->current_player = obs->player;
    out->trick_leader = obs->trick_leader;
    out->starter = obs->starter;
    out->trick_index = obs->trick_index;
    out->suit_broken = obs->suit_broken;
    out->phase = obs->phase;
    out->pending_pass[spec->me] = obs->pending_pass;
    out->passed_cards[spec->me] = obs->passed_mask;
    out->received_cards[spec->me] = obs->received_mask;
    out->moon_shooter = -1;
    return 1;
}

/* ---- Generalized Exact 4-Card Max^n Endgame Solver (Works on ANY TrickRules!) ---- */

typedef struct {
    int nodes;
    int node_budget;
} UTTMaxnCtx;

static void utt_maxn_rec(const UTTState *s, UTTMaxnCtx *ctx, float out_val[4]) {
    if (s->done) {
        utt_compute_rewards(s, out_val);
        return;
    }
    if (ctx->nodes >= ctx->node_budget) {
        /* Fallback heuristic if budget exceeded: current accrued rewards */
        utt_compute_rewards(s, out_val);
        return;
    }
    ctx->nodes++;

    int p = (int)s->current_player;
    uint64_t lm = utt_legal_mask(s);
    if (!lm) {
        utt_compute_rewards(s, out_val);
        return;
    }

    int best_set = 0;
    float best_v[4] = { -1e9f, -1e9f, -1e9f, -1e9f };
    float best_key = -1e9f;

    while (lm) {
        int c = __builtin_ctzll(lm); lm &= (lm - 1ULL);
        UTTState nxt = *s;
        utt_step_one(&nxt, c);
        float cv[4];
        utt_maxn_rec(&nxt, ctx, cv);

        /* Primary: maximize my reward cv[p]; tiny tie-break: minimize opponents' avg reward */
        float opp_sum = 0.0f;
        for (int q = 0; q < 4; q++) {
            if (q != p) opp_sum += cv[q];
        }
        float key = cv[p] - 1e-4f * opp_sum;
        if (!best_set || key > best_key) {
            best_set = 1;
            best_key = key;
            for (int q = 0; q < 4; q++) best_v[q] = cv[q];
        }
    }
    for (int q = 0; q < 4; q++) out_val[q] = best_v[q];
}

int c_utt_pimc_maxn_act(
    const UTTObs *obs,
    int num_worlds,
    int node_budget,
    uint64_t seed
) {
    UTTDetSpec spec;
    utt_build_det_spec(obs, &spec);
    UTTRng r;
    utt_rng_seed(&r, seed);

    UTTState sim;
    if (!utt_determinize_one(obs, &spec, &sim, &r)) return -1;
    uint64_t root_lm = utt_legal_mask(&sim);
    if (!root_lm) return -1;
    if (__builtin_popcountll(root_lm) == 1) return __builtin_ctzll(root_lm);

    double totals[52];
    memset(totals, 0, sizeof(totals));
    int p = (int)obs->player;
    if (num_worlds < 1) num_worlds = 1;
    if (node_budget <= 0) node_budget = 120000;

    for (int w = 0; w < num_worlds; w++) {
        if (!utt_determinize_one(obs, &spec, &sim, &r)) continue;
        uint64_t m = root_lm;
        while (m) {
            int c = __builtin_ctzll(m); m &= (m - 1ULL);
            UTTState nxt = sim;
            utt_step_one(&nxt, c);
            UTTMaxnCtx ctx = { 0, node_budget };
            float cv[4];
            utt_maxn_rec(&nxt, &ctx, cv);
            totals[c] += (double)cv[p];
        }
    }

    int best_c = __builtin_ctzll(root_lm);
    double best_v = -1e18;
    uint64_t m = root_lm;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        if (totals[c] > best_v) {
            best_v = totals[c];
            best_c = c;
        }
    }
    return best_c;
}

/* ---- Exported Vectorized Batch API (Powers Local PoC AND Colab Pro GPU Self-Play) ---- */

int c_utt_state_sizeof(void) { return (int)sizeof(UTTState); }
int c_utt_rules_sizeof(void) { return (int)sizeof(TrickRules); }

void c_utt_vec_reset_random(
    UTTState *envs, const TrickRules *rules_arr, int n, uint64_t seed
) {
    UTTRng r;
    utt_rng_seed(&r, seed);
    for (int i = 0; i < n; i++) {
        utt_reset_random(&envs[i], &rules_arr[i], &r);
    }
}

void c_utt_vec_reset_from_hands(
    UTTState *envs,
    const TrickRules *rules_arr,
    const uint64_t *hands_flat, /* n x 4 */
    const int32_t *starters,
    int n
) {
    for (int i = 0; i < n; i++) {
        utt_reset_from_hands(&envs[i], &rules_arr[i], hands_flat + (size_t)i * 4, starters ? starters[i] : 0);
    }
}

void c_utt_vec_step(UTTState *envs, const int32_t *actions, int n) {
    for (int i = 0; i < n; i++) {
        if (!envs[i].done) utt_step_one(&envs[i], actions[i]);
    }
}

void c_utt_vec_get_meta(
    const UTTState *envs,
    int n,
    uint8_t *out_mask,     /* n x 52 */
    int32_t *out_players,  /* n */
    uint8_t *out_phase,    /* n */
    uint8_t *out_done,     /* n */
    int8_t  *out_moon,     /* n */
    float   *out_rewards   /* n x 4 */
) {
    for (int i = 0; i < n; i++) {
        const UTTState *s = &envs[i];
        if (out_players) out_players[i] = (int32_t)s->current_player;
        if (out_phase) out_phase[i] = s->phase;
        if (out_done) out_done[i] = s->done;
        if (out_moon) out_moon[i] = s->moon_shooter;
        if (out_mask) {
            uint8_t *mrow = out_mask + (size_t)i * 52;
            memset(mrow, 0, 52);
            uint64_t lm = utt_legal_mask(s);
            while (lm) {
                int c = __builtin_ctzll(lm); lm &= (lm - 1ULL);
                mrow[c] = 1;
            }
        }
        if (out_rewards) {
            utt_compute_rewards(s, out_rewards + (size_t)i * 4);
        }
    }
}

void c_utt_vec_get_state_debug(
    const UTTState *envs,
    int n,
    uint8_t *out_trick_index,
    uint8_t *out_trick_len,
    uint8_t *out_trick_leader,
    uint8_t *out_suit_broken,
    uint8_t *out_tricks_won, /* n x 4 */
    uint8_t *out_voids       /* n x 4 */
) {
    for (int i = 0; i < n; i++) {
        const UTTState *s = &envs[i];
        if (out_trick_index) out_trick_index[i] = s->trick_index;
        if (out_trick_len) out_trick_len[i] = s->trick_len;
        if (out_trick_leader) out_trick_leader[i] = s->trick_leader;
        if (out_suit_broken) out_suit_broken[i] = s->suit_broken;
        if (out_tricks_won) memcpy(out_tricks_won + (size_t)i * 4, s->tricks_won, 4);
        if (out_voids) memcpy(out_voids + (size_t)i * 4, s->voids, 4);
    }
}

/* Fast benchmark: play `n_hands` random legal games in pure C on `rules` and return plies played. */
int64_t c_utt_benchmark_random_hands(const TrickRules *rules, int n_hands, uint64_t seed) {
    UTTRng r;
    utt_rng_seed(&r, seed);
    int64_t plies = 0;
    for (int h = 0; h < n_hands; h++) {
        UTTState s;
        utt_reset_random(&s, rules, &r);
        while (!s.done) {
            uint64_t lm = utt_legal_mask(&s);
            int cnt = __builtin_popcountll(lm);
            int mv = utt_pick_kth_bit(lm, (int)utt_rng_bound(&r, (uint32_t)cnt));
            utt_step_one(&s, mv);
            plies++;
        }
    }
    return plies;
}

/* ============================================================================
 * Step 2: Suit- & Rank-Power-Equivariant Encoders, DeepSets V+P, Universal PUCT
 * ============================================================================ */

#define UTT_VC_DIM  20
#define UTT_VS_DIM  18
#define UTT_VG_DIM  44

#define UTT_PC_DIM  24
#define UTT_PS_DIM  16
#define UTT_PG_DIM  44

#define UTT_HC      48
#define UTT_HS      32
#define UTT_HG1     128
#define UTT_HG2     64
#define UTT_HA      32

#define UTT_VS_IN   (UTT_HC + UTT_VS_DIM)
#define UTT_VG_IN   (UTT_HS * 4 + UTT_VG_DIM)
#define UTT_PS_IN   (UTT_HC + UTT_PS_DIM)
#define UTT_PG_IN   (UTT_HS * 4 + UTT_PG_DIM)
#define UTT_PA_IN   (UTT_HC + UTT_HS + UTT_HG2)

#define UTT_V_FLOATS (UTT_HC * UTT_VC_DIM + UTT_HC \
                    + UTT_HS * UTT_VS_IN  + UTT_HS \
                    + UTT_HG1 * UTT_VG_IN + UTT_HG1 \
                    + UTT_HG2 * UTT_HG1   + UTT_HG2 \
                    + 4 * UTT_HG2         + 4)

#define UTT_P_FLOATS (UTT_HC * UTT_PC_DIM + UTT_HC \
                    + UTT_HS * UTT_PS_IN  + UTT_HS \
                    + UTT_HG1 * UTT_PG_IN + UTT_HG1 \
                    + UTT_HG2 * UTT_HG1   + UTT_HG2 \
                    + UTT_HA * UTT_PA_IN  + UTT_HA \
                    + 1 * UTT_HA          + 1)

int c_utt_v_floats(void) { return UTT_V_FLOATS; }
int c_utt_p_floats(void) { return UTT_P_FLOATS; }

static inline float utt_screlu(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return x * x;
}

static inline int utt_card_beats_cur_winner(
    const UTTState *s, int c, int led_su, int win_is_tr, int win_pw
) {
    int su = c / 13;
    int pw = (int)s->rules.card_power[c];
    int tr = (int)s->rules.trump_suit;
    int is_tr = (tr >= 0 && su == tr) ? 1 : 0;
    if (win_is_tr) return (is_tr && pw > win_pw) ? 1 : 0;
    return (is_tr || (su == led_su && pw > win_pw)) ? 1 : 0;
}

static void utt_encode_global_common(const UTTState *s, int ref, float out_g[UTT_VG_DIM]) {
    memset(out_g, 0, UTT_VG_DIM * sizeof(float));
    const TrickRules *R = &s->rules;
    const float inv13 = 1.0f / 13.0f;

    int neg_holders = 0;
    float neg_taken_sum = 0.0f;
    for (int off = 0; off < 4; off++) {
        int seat = (ref + off) & 3;
        out_g[0 + off] = s->card_score[seat] + (float)s->tricks_won[seat] * R->trick_val;
        out_g[4 + off] = s->neg_score[seat];
        out_g[8 + off] = s->pos_score[seat];
        out_g[12 + off] = (float)s->tricks_won[seat] * inv13;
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
    out_g[20] = 13.0f * R->trick_val;
    out_g[21] = R->neg_mass;
    out_g[22] = (R->trump_suit >= 0 && R->trump_suit < 4) ? 1.0f : 0.0f;
    out_g[23] = R->must_trump_if_void ? 1.0f : 0.0f;
    out_g[24] = R->must_overtrump ? 1.0f : 0.0f;
    out_g[25] = (R->broken_suit >= 0 && R->broken_suit < 4) ? 1.0f : 0.0f;
    out_g[26] = s->suit_broken ? 1.0f : 0.0f;
    out_g[27] = R->first_trick_no_penalty ? 1.0f : 0.0f;
    out_g[28] = R->team_mode ? 1.0f : 0.0f;
    out_g[29] = R->moon_mode ? 1.0f : 0.0f;
    out_g[30] = (R->moon_mode && !R->team_mode && neg_holders >= 2) ? 1.0f : 0.0f;
    out_g[31] = (float)s->trick_index * (1.0f / 12.0f);
    out_g[32] = (float)s->trick_len * (1.0f / 3.0f);

    float tn = (R->trick_val < -1e-6f) ? -R->trick_val : 0.0f;
    float tp = (R->trick_val >  1e-6f) ?  R->trick_val : 0.0f;
    float tt = R->trick_val;
    if (s->trick_len > 0) {
        int w_idx = utt_trick_winner_idx(s);
        int w_seat = (int)s->trick_players[w_idx];
        int roff = (w_seat - ref) & 3;
        if (roff >= 1 && roff <= 3) out_g[32 + roff] = 1.0f; /* 33..35 */
        for (int i = 0; i < s->trick_len; i++) {
            float v = R->card_val[s->trick_cards[i]];
            tt += v;
            if (v < -1e-6f) tn += -v;
            else if (v > 1e-6f) tp += v;
        }
    }
    out_g[36] = tn;
    out_g[37] = tp;
    out_g[38] = tt;
    float rem_neg = R->neg_mass - neg_taken_sum;
    out_g[39] = (rem_neg > 0.0f) ? rem_neg : 0.0f;
    out_g[40] = (R->trick_val >  1e-6f) ? 1.0f : 0.0f;
    out_g[41] = (R->trick_val < -1e-6f) ? 1.0f : 0.0f;
    out_g[42] = (tt >  1e-6f) ? 1.0f : 0.0f;
    out_g[43] = (tt < -1e-6f) ? 1.0f : 0.0f;
}

/* Suit- & rank-power-equivariant omniscient V encoder -> (52x20, 4x18, 40) */
static void utt_encode_v_one(
    const UTTState *s,
    int ref,
    float out_c[52 * UTT_VC_DIM],
    float out_s[4 * UTT_VS_DIM],
    float out_g[UTT_VG_DIM]
) {
    memset(out_c, 0, 52 * UTT_VC_DIM * sizeof(float));
    memset(out_s, 0, 4 * UTT_VS_DIM * sizeof(float));
    utt_encode_global_common(s, ref, out_g);

    const TrickRules *R = &s->rules;
    const float inv12 = 1.0f / 12.0f;
    const float inv13 = 1.0f / 13.0f;

    int led_su = (s->trick_len > 0) ? ((int)s->trick_cards[0] / 13) : -1;
    int win_card = -1, win_is_tr = 0, win_pw = -1;
    if (s->trick_len > 0) {
        int wi = utt_trick_winner_idx(s);
        win_card = (int)s->trick_cards[wi];
        win_is_tr = (R->trump_suit >= 0 && (win_card / 13) == (int)R->trump_suit) ? 1 : 0;
        win_pw = (int)R->card_power[win_card];
    }

    uint64_t all_hands = s->hands[0] | s->hands[1] | s->hands[2] | s->hands[3];
    uint64_t cur_trick_mask = 0ULL;
    int trick_rel_of[52];
    memset(trick_rel_of, 0, sizeof(trick_rel_of));
    for (int i = 0; i < s->trick_len; i++) {
        int tc = (int)s->trick_cards[i];
        int roff = ((int)s->trick_players[i] - ref) & 3;
        cur_trick_mask |= (1ULL << tc);
        if (roff >= 1 && roff <= 3) trick_rel_of[tc] = roff;
    }

    /* Per-suit stats & boss power */
    int suit_max_pw[4] = { -1, -1, -1, -1 };
    for (int su = 0; su < 4; su++) {
        float *sr = out_s + su * UTT_VS_DIM;
        if (su == (int)R->trump_suit) sr[0] = 1.0f;
        if (su == led_su) sr[1] = 1.0f;
        if (su == (int)R->broken_suit) sr[2] = 1.0f;

        uint64_t rem = all_hands & UTT_SUIT_MASK[su];
        sr[3] = (float)__builtin_popcountll(rem) * inv13;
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
        sr[4] = rneg;
        sr[5] = rpos;

        for (int off = 0; off < 4; off++) {
            uint64_t hsu = s->hands[(ref + off) & 3] & UTT_SUIT_MASK[su];
            int cnt = __builtin_popcountll(hsu);
            sr[6 + off] = (float)cnt * inv13;
            if (cnt == 0) sr[10 + off] = 1.0f;
            if (mpw >= 0 && hsu) {
                uint64_t hm = hsu;
                while (hm) {
                    int c = __builtin_ctzll(hm); hm &= (hm - 1ULL);
                    if ((int)R->card_power[c] == mpw) {
                        sr[14 + off] = 1.0f;
                        break;
                    }
                }
            }
        }
    }

    /* Per-card features (active cards = in hands or current trick) */
    uint64_t active_mask = all_hands | cur_trick_mask;
    uint64_t am = active_mask;
    while (am) {
        int c = __builtin_ctzll(am); am &= (am - 1ULL);
        int su = c / 13;
        int pw = (int)R->card_power[c];
        float *cr = out_c + c * UTT_VC_DIM;
        int in_hand_any = ((all_hands >> c) & 1ULL) ? 1 : 0;

        cr[0] = (float)pw * inv12;
        if (in_hand_any && suit_max_pw[su] >= 0 && pw == suit_max_pw[su]) cr[1] = 1.0f;
        int higher = 0;
        uint64_t rem = all_hands & UTT_SUIT_MASK[su];
        while (rem) {
            int d = __builtin_ctzll(rem); rem &= (rem - 1ULL);
            if ((int)R->card_power[d] > pw) higher++;
        }
        cr[2] = (float)higher * inv12;

        float v = R->card_val[c];
        cr[3] = v;
        if (v < -1e-6f) cr[4] = 1.0f;
        else if (v > 1e-6f) cr[5] = 1.0f;
        if (su == (int)R->trump_suit) cr[6] = 1.0f;
        if (su == led_su) cr[7] = 1.0f;
        if (su == (int)R->broken_suit) cr[8] = 1.0f;

        for (int off = 0; off < 4; off++) {
            if ((s->hands[(ref + off) & 3] >> c) & 1ULL) {
                cr[9 + off] = 1.0f;
                break;
            }
        }
        int troff = trick_rel_of[c];
        if (troff >= 1 && troff <= 3) cr[13 + (troff - 1)] = 1.0f;
        if (c == win_card) cr[16] = 1.0f;
        if (in_hand_any && s->trick_len > 0 && utt_card_beats_cur_winner(s, c, led_su, win_is_tr, win_pw)) {
            cr[17] = 1.0f;
        }
        if (s->trick_index == 0 && s->trick_len == 0 && c == (int)R->forced_opening_card) {
            cr[18] = 1.0f;
        }
        cr[19] = 1.0f; /* active */
    }
}

/* Suit- & rank-power-equivariant info-set P encoder -> (52x24, 4x16, 40) */
static void utt_encode_p_one(
    const UTTState *s,
    int player,
    uint64_t lm,
    float out_c[52 * UTT_PC_DIM],
    float out_s[4 * UTT_PS_DIM],
    float out_g[UTT_PG_DIM]
) {
    memset(out_c, 0, 52 * UTT_PC_DIM * sizeof(float));
    memset(out_s, 0, 4 * UTT_PS_DIM * sizeof(float));
    utt_encode_global_common(s, player, out_g);

    const TrickRules *R = &s->rules;
    const float inv12 = 1.0f / 12.0f;
    const float inv13 = 1.0f / 13.0f;

    uint64_t my_h = s->hands[player];
    uint64_t unplayed_all = UTT_FULL_DECK & ~s->played;
    int led_su = (s->trick_len > 0) ? ((int)s->trick_cards[0] / 13) : -1;
    int win_card = -1, win_is_tr = 0, win_pw = -1, win_is_partner = 0;
    if (s->trick_len > 0) {
        int wi = utt_trick_winner_idx(s);
        win_card = (int)s->trick_cards[wi];
        win_is_tr = (R->trump_suit >= 0 && (win_card / 13) == (int)R->trump_suit) ? 1 : 0;
        win_pw = (int)R->card_power[win_card];
        if (R->team_mode && (((int)s->trick_players[wi] - player) & 3) == 2) {
            win_is_partner = 1;
        }
    }

    uint64_t pb[4] = { s->completed_by[0], s->completed_by[1], s->completed_by[2], s->completed_by[3] };
    int trick_rel_of[52];
    memset(trick_rel_of, 0, sizeof(trick_rel_of));
    for (int i = 0; i < s->trick_len; i++) {
        int tc = (int)s->trick_cards[i];
        int tp = (int)s->trick_players[i];
        pb[tp] |= (1ULL << tc);
        int roff = (tp - player) & 3;
        if (roff >= 1 && roff <= 3) trick_rel_of[tc] = roff;
    }

    int suit_max_pw[4] = { -1, -1, -1, -1 };
    for (int su = 0; su < 4; su++) {
        float *sr = out_s + su * UTT_PS_DIM;
        if (su == (int)R->trump_suit) sr[0] = 1.0f;
        if (su == led_su) sr[1] = 1.0f;
        if (su == (int)R->broken_suit) sr[2] = 1.0f;

        uint64_t unp = unplayed_all & UTT_SUIT_MASK[su];
        sr[3] = (float)__builtin_popcountll(unp) * inv13;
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
        sr[4] = rneg;
        sr[5] = rpos;

        uint64_t my_su = my_h & UTT_SUIT_MASK[su];
        int my_cnt = __builtin_popcountll(my_su);
        sr[6] = (float)my_cnt * inv13;
        if (my_cnt == 0) sr[7] = 1.0f;
        if (mpw >= 0 && my_su) {
            uint64_t hm = my_su;
            while (hm) {
                int c = __builtin_ctzll(hm); hm &= (hm - 1ULL);
                if ((int)R->card_power[c] == mpw) { sr[8] = 1.0f; break; }
            }
        }
        if (unp && (unp & ~my_h) == 0ULL) sr[9] = 1.0f;
        for (int opp = 0; opp < 3; opp++) {
            uint8_t vd = s->voids[(player + opp + 1) & 3];
            if (vd & (1u << su)) sr[10 + opp] = 1.0f;
        }
        if (my_cnt == 1) sr[13] = 1.0f;
        if (my_cnt == 2) sr[14] = 1.0f;
        if (lm & UTT_SUIT_MASK[su]) sr[15] = 1.0f;
    }

    uint64_t passed_m = (s->phase == 1) ? s->pending_pass[player] : s->passed_cards[player];
    uint64_t recv_m = s->received_cards[player];

    for (int c = 0; c < 52; c++) {
        int su = c / 13;
        int pw = (int)R->card_power[c];
        float *cr = out_c + c * UTT_PC_DIM;
        uint64_t bit = 1ULL << c;
        int is_unp = (unplayed_all & bit) ? 1 : 0;
        int in_my = (my_h & bit) ? 1 : 0;

        cr[0] = (float)pw * inv12;
        if (is_unp && suit_max_pw[su] >= 0 && pw == suit_max_pw[su]) cr[1] = 1.0f;
        if (is_unp || trick_rel_of[c] > 0) {
            int higher = 0;
            uint64_t rem = unplayed_all & UTT_SUIT_MASK[su];
            while (rem) {
                int d = __builtin_ctzll(rem); rem &= (rem - 1ULL);
                if ((int)R->card_power[d] > pw) higher++;
            }
            cr[2] = (float)higher * inv12;
        }

        float v = R->card_val[c];
        cr[3] = v;
        if (v < -1e-6f) cr[4] = 1.0f;
        else if (v > 1e-6f) cr[5] = 1.0f;
        if (su == (int)R->trump_suit) cr[6] = 1.0f;
        if (su == led_su) cr[7] = 1.0f;
        if (su == (int)R->broken_suit) cr[8] = 1.0f;

        if (in_my) cr[9] = 1.0f;
        if (lm & bit) cr[10] = 1.0f;
        if (is_unp && !in_my) cr[11] = 1.0f;

        for (int off = 0; off < 4; off++) {
            if (pb[(player + off) & 3] & bit) {
                cr[12 + off] = 1.0f;
                break;
            }
        }
        int troff = trick_rel_of[c];
        if (troff >= 1 && troff <= 3) cr[16 + (troff - 1)] = 1.0f;
        if (c == win_card) cr[19] = 1.0f;
        if (in_my && s->trick_len > 0 && utt_card_beats_cur_winner(s, c, led_su, win_is_tr, win_pw)) {
            if (win_is_partner) cr[23] = 1.0f;  /* beats PARTNER currently winning trick */
            else                cr[20] = 1.0f;  /* beats OPPONENT currently winning trick */
        }
        if (passed_m & bit) cr[21] = 1.0f;
        if (recv_m & bit) cr[22] = 1.0f;
    }
}

/* Dense linear layer helper: out[i] = act(b[i] + dot(w[i], x)) */
static inline void utt_linear_screlu(
    const float * __restrict x,
    const float * __restrict w,
    const float * __restrict b,
    int in_d,
    int out_d,
    float * __restrict out
) {
    for (int i = 0; i < out_d; i++) {
        const float *row = w + (size_t)i * (size_t)in_d;
        float sum = b[i];
        for (int j = 0; j < in_d; j++) sum += row[j] * x[j];
        out[i] = utt_screlu(sum);
    }
}

/* DeepSets V forward pass -> out_rewards_abs[0..3] (expected signed rewards by absolute seat) */
static void utt_eval_value(
    const UTTState *s,
    const float * __restrict wv,
    double out_rewards_abs[4]
) {
    if (wv == NULL) {
        float cur[4];
        utt_compute_rewards(s, cur);
        for (int p = 0; p < 4; p++) out_rewards_abs[p] = (double)cur[p];
        return;
    }

    const float *w_card = wv;
    const float *b_card = w_card + UTT_HC * UTT_VC_DIM;
    const float *w_suit = b_card + UTT_HC;
    const float *b_suit = w_suit + UTT_HS * UTT_VS_IN;
    const float *w_g1   = b_suit + UTT_HS;
    const float *b_g1   = w_g1   + UTT_HG1 * UTT_VG_IN;
    const float *w_g2   = b_g1   + UTT_HG1;
    const float *b_g2   = w_g2   + UTT_HG2 * UTT_HG1;
    const float *w_out  = b_g2   + UTT_HG2;
    const float *b_out  = w_out  + 4 * UTT_HG2;

    int ref = (int)s->current_player;
    float xc[52 * UTT_VC_DIM];
    float xs[4 * UTT_VS_DIM];
    float xg[UTT_VG_DIM];
    utt_encode_v_one(s, ref, xc, xs, xg);

    float suit_pool[4][UTT_HC];
    memset(suit_pool, 0, sizeof(suit_pool));
    const float inv13 = 1.0f / 13.0f;

    for (int c = 0; c < 52; c++) {
        const float *cr = xc + c * UTT_VC_DIM;
        if (cr[19] < 0.5f) continue; /* inactive completed card -> masked 0 */
        float emb[UTT_HC];
        utt_linear_screlu(cr, w_card, b_card, UTT_VC_DIM, UTT_HC, emb);
        int su = c / 13;
        for (int j = 0; j < UTT_HC; j++) suit_pool[su][j] += emb[j] * inv13;
    }

    float suit_emb[4][UTT_HS];
    for (int su = 0; su < 4; su++) {
        float sin_buf[UTT_VS_IN];
        memcpy(sin_buf, suit_pool[su], UTT_HC * sizeof(float));
        memcpy(sin_buf + UTT_HC, xs + su * UTT_VS_DIM, UTT_VS_DIM * sizeof(float));
        utt_linear_screlu(sin_buf, w_suit, b_suit, UTT_VS_IN, UTT_HS, suit_emb[su]);
    }

    float g_in[UTT_VG_IN];
    memset(g_in, 0, sizeof(g_in));
    for (int j = 0; j < UTT_HS; j++) {
        float ssum = 0.0f, smax = suit_emb[0][j];
        for (int su = 0; su < 4; su++) {
            float v = suit_emb[su][j];
            ssum += v;
            if (v > smax) smax = v;
        }
        g_in[j] = ssum * 0.25f;
        g_in[UTT_HS + j] = smax;
    }
    int tr = (int)s->rules.trump_suit;
    if (tr >= 0 && tr < 4) memcpy(g_in + 2 * UTT_HS, suit_emb[tr], UTT_HS * sizeof(float));
    if (s->trick_len > 0) {
        int lsu = (int)s->trick_cards[0] / 13;
        memcpy(g_in + 3 * UTT_HS, suit_emb[lsu], UTT_HS * sizeof(float));
    }
    memcpy(g_in + 4 * UTT_HS, xg, UTT_VG_DIM * sizeof(float));

    float h1[UTT_HG1], h2[UTT_HG2];
    utt_linear_screlu(g_in, w_g1, b_g1, UTT_VG_IN, UTT_HG1, h1);
    utt_linear_screlu(h1, w_g2, b_g2, UTT_HG1, UTT_HG2, h2);

    for (int off = 0; off < 4; off++) {
        const float *row = w_out + (size_t)off * UTT_HG2;
        float sum = b_out[off];
        for (int j = 0; j < UTT_HG2; j++) sum += row[j] * h2[j];
        if (sum < -1.0f) sum = -1.0f;
        if (sum > 1.0f) sum = 1.0f;
        out_rewards_abs[(ref + off) & 3] = (double)sum;
    }
}

/* DeepSets P forward pass -> legal-masked probabilities out_probs[52] */
static void utt_eval_policy_probs(
    const UTTState *s,
    int player,
    uint64_t lm,
    const float * __restrict wp,
    float out_probs[52]
) {
    memset(out_probs, 0, 52 * sizeof(float));
    if (wp == NULL) {
        int cnt = __builtin_popcountll(lm);
        float u = (cnt > 0) ? (1.0f / (float)cnt) : 0.0f;
        uint64_t t = lm;
        while (t) {
            int c = __builtin_ctzll(t); t &= (t - 1ULL);
            out_probs[c] = u;
        }
        return;
    }

    const float *w_card = wp;
    const float *b_card = w_card + UTT_HC * UTT_PC_DIM;
    const float *w_suit = b_card + UTT_HC;
    const float *b_suit = w_suit + UTT_HS * UTT_PS_IN;
    const float *w_g1   = b_suit + UTT_HS;
    const float *b_g1   = w_g1   + UTT_HG1 * UTT_PG_IN;
    const float *w_g2   = b_g1   + UTT_HG1;
    const float *b_g2   = w_g2   + UTT_HG2 * UTT_HG1;
    const float *w_a1   = b_g2   + UTT_HG2;
    const float *b_a1   = w_a1   + UTT_HA * UTT_PA_IN;
    const float *w_a2   = b_a1   + UTT_HA;
    const float *b_a2   = w_a2   + UTT_HA;

    float xc[52 * UTT_PC_DIM];
    float xs[4 * UTT_PS_DIM];
    float xg[UTT_PG_DIM];
    utt_encode_p_one(s, player, lm, xc, xs, xg);

    float card_emb[52][UTT_HC];
    float suit_pool[4][UTT_HC];
    memset(suit_pool, 0, sizeof(suit_pool));
    const float inv13 = 1.0f / 13.0f;

    for (int c = 0; c < 52; c++) {
        utt_linear_screlu(xc + c * UTT_PC_DIM, w_card, b_card, UTT_PC_DIM, UTT_HC, card_emb[c]);
        int su = c / 13;
        for (int j = 0; j < UTT_HC; j++) suit_pool[su][j] += card_emb[c][j] * inv13;
    }

    float suit_emb[4][UTT_HS];
    for (int su = 0; su < 4; su++) {
        float sin_buf[UTT_PS_IN];
        memcpy(sin_buf, suit_pool[su], UTT_HC * sizeof(float));
        memcpy(sin_buf + UTT_HC, xs + su * UTT_PS_DIM, UTT_PS_DIM * sizeof(float));
        utt_linear_screlu(sin_buf, w_suit, b_suit, UTT_PS_IN, UTT_HS, suit_emb[su]);
    }

    float g_in[UTT_PG_IN];
    memset(g_in, 0, sizeof(g_in));
    for (int j = 0; j < UTT_HS; j++) {
        float ssum = 0.0f, smax = suit_emb[0][j];
        for (int su = 0; su < 4; su++) {
            float v = suit_emb[su][j];
            ssum += v;
            if (v > smax) smax = v;
        }
        g_in[j] = ssum * 0.25f;
        g_in[UTT_HS + j] = smax;
    }
    int tr = (int)s->rules.trump_suit;
    if (tr >= 0 && tr < 4) memcpy(g_in + 2 * UTT_HS, suit_emb[tr], UTT_HS * sizeof(float));
    if (s->trick_len > 0) {
        int lsu = (int)s->trick_cards[0] / 13;
        memcpy(g_in + 3 * UTT_HS, suit_emb[lsu], UTT_HS * sizeof(float));
    }
    memcpy(g_in + 4 * UTT_HS, xg, UTT_PG_DIM * sizeof(float));

    float h1[UTT_HG1], h2[UTT_HG2];
    utt_linear_screlu(g_in, w_g1, b_g1, UTT_PG_IN, UTT_HG1, h1);
    utt_linear_screlu(h1, w_g2, b_g2, UTT_HG1, UTT_HG2, h2);

    int cands[13];
    float logits[13];
    int n_c = 0;
    float max_l = -1e30f;
    uint64_t t = lm;
    while (t) {
        int c = __builtin_ctzll(t); t &= (t - 1ULL);
        float a_in[UTT_PA_IN];
        memcpy(a_in, card_emb[c], UTT_HC * sizeof(float));
        memcpy(a_in + UTT_HC, suit_emb[c / 13], UTT_HS * sizeof(float));
        memcpy(a_in + UTT_HC + UTT_HS, h2, UTT_HG2 * sizeof(float));
        float ha[UTT_HA];
        utt_linear_screlu(a_in, w_a1, b_a1, UTT_PA_IN, UTT_HA, ha);
        float lg = b_a2[0];
        for (int j = 0; j < UTT_HA; j++) lg += w_a2[j] * ha[j];
        cands[n_c] = c;
        logits[n_c] = lg;
        if (lg > max_l) max_l = lg;
        n_c++;
    }

    float w_sum = 0.0f;
    for (int i = 0; i < n_c; i++) {
        float ex = expf(logits[i] - max_l);
        logits[i] = ex;
        w_sum += ex;
    }
    float inv_w = (w_sum > 1e-12f) ? (1.0f / w_sum) : (1.0f / (float)n_c);
    for (int i = 0; i < n_c; i++) {
        out_probs[cands[i]] = logits[i] * inv_w;
    }
}

/* Batch encode & eval helpers for Python parity + GPU Colab training! */
void c_utt_encode_v_batch(
    const UTTState *envs, int n, float *out_c, float *out_s, float *out_g
) {
    for (int i = 0; i < n; i++) {
        utt_encode_v_one(
            &envs[i],
            (int)envs[i].current_player,
            out_c + (size_t)i * 52 * UTT_VC_DIM,
            out_s + (size_t)i * 4 * UTT_VS_DIM,
            out_g + (size_t)i * UTT_VG_DIM
        );
    }
}

void c_utt_encode_p_batch(
    const UTTState *envs, int n, float *out_c, float *out_s, float *out_g, uint8_t *out_mask
) {
    for (int i = 0; i < n; i++) {
        uint64_t lm = utt_legal_mask(&envs[i]);
        utt_encode_p_one(
            &envs[i],
            (int)envs[i].current_player,
            lm,
            out_c + (size_t)i * 52 * UTT_PC_DIM,
            out_s + (size_t)i * 4 * UTT_PS_DIM,
            out_g + (size_t)i * UTT_PG_DIM
        );
        if (out_mask) {
            uint8_t *mrow = out_mask + (size_t)i * 52;
            memset(mrow, 0, 52);
            uint64_t t = lm;
            while (t) {
                int c = __builtin_ctzll(t); t &= (t - 1ULL);
                mrow[c] = 1;
            }
        }
    }
}

void c_utt_eval_v_batch(const UTTState *envs, int n, const float *wv, float *out_rel) {
    for (int i = 0; i < n; i++) {
        double abs_r[4];
        utt_eval_value(&envs[i], wv, abs_r);
        int ref = (int)envs[i].current_player;
        for (int off = 0; off < 4; off++) {
            out_rel[i * 4 + off] = (float)abs_r[(ref + off) & 3];
        }
    }
}

void c_utt_eval_p_batch(const UTTState *envs, int n, const float *wp, float *out_probs) {
    memset(out_probs, 0, (size_t)n * 52 * sizeof(float));
    for (int i = 0; i < n; i++) {
        uint64_t lm = utt_legal_mask(&envs[i]);
        utt_eval_policy_probs(&envs[i], (int)envs[i].current_player, lm, wp, out_probs + (size_t)i * 52);
    }
}

/* ---- Universal Passing Planner using V (Works for pass_count = 2 or 3!) ---- */
static uint64_t utt_random_pass_mask(uint64_t hand, int k, UTTRng *r) {
    uint64_t pk = 0ULL;
    for (int i = 0; i < k; i++) {
        uint64_t rem = hand & ~pk;
        int cnt = __builtin_popcountll(rem);
        if (cnt <= 0) break;
        pk |= (1ULL << utt_pick_kth_bit(rem, (int)utt_rng_bound(r, (uint32_t)cnt)));
    }
    return pk;
}

int c_utt_pass_plan(
    const UTTObs *obs,
    const float *wv,
    int num_worlds,
    int32_t *out_best_cards,
    uint64_t seed
) {
    int k_pass = (int)obs->rules.pass_count;
    if (k_pass != 2 && k_pass != 3) return 0;

    int cards[13], n_cards = 0;
    uint64_t hm = obs->my_hand;
    while (hm) {
        int c = __builtin_ctzll(hm); hm &= (hm - 1ULL);
        if (n_cards < 13) cards[n_cards++] = c;
    }
    if (n_cards != 13) return 0;

    int me = (int)obs->player;
    uint8_t pd = obs->rules.pass_direction;
    int target = utt_pass_target_seat(me, pd);

    uint64_t rem_mask = UTT_FULL_DECK & ~obs->my_hand;
    int rem_cards[39], n_rem = 0;
    while (rem_mask) {
        int c = __builtin_ctzll(rem_mask); rem_mask &= (rem_mask - 1ULL);
        rem_cards[n_rem++] = c;
    }
    if (n_rem != 39) return 0;

    uint64_t combo_masks[286];
    uint8_t combo_cards[286][3];
    int nc = 0;
    if (k_pass == 2) {
        for (int i = 0; i < 12; i++) {
            for (int j = i + 1; j < 13; j++) {
                combo_masks[nc] = (1ULL << cards[i]) | (1ULL << cards[j]);
                combo_cards[nc][0] = (uint8_t)cards[i];
                combo_cards[nc][1] = (uint8_t)cards[j];
                nc++;
            }
        }
    } else {
        for (int i = 0; i < 11; i++) {
            for (int j = i + 1; j < 12; j++) {
                for (int k = j + 1; k < 13; k++) {
                    combo_masks[nc] = (1ULL << cards[i]) | (1ULL << cards[j]) | (1ULL << cards[k]);
                    combo_cards[nc][0] = (uint8_t)cards[i];
                    combo_cards[nc][1] = (uint8_t)cards[j];
                    combo_cards[nc][2] = (uint8_t)cards[k];
                    nc++;
                }
            }
        }
    }

    double totals[286];
    memset(totals, 0, sizeof(totals));
    UTTRng r;
    utt_rng_seed(&r, seed);
    if (num_worlds < 1) num_worlds = 1;

    for (int w = 0; w < num_worlds; w++) {
        for (int i = 38; i > 0; i--) {
            int j = (int)utt_rng_bound(&r, (uint32_t)(i + 1));
            int tmp = rem_cards[i]; rem_cards[i] = rem_cards[j]; rem_cards[j] = tmp;
        }
        uint64_t opp_hands[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
        int idx = 0;
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            uint64_t h = 0ULL;
            for (int k = 0; k < 13; k++) h |= (1ULL << rem_cards[idx++]);
            opp_hands[p] = h;
        }
        uint64_t opp_pass[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            opp_pass[p] = utt_random_pass_mask(opp_hands[p], k_pass, &r);
        }
        uint64_t base_hands[4];
        base_hands[me] = obs->my_hand;
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            base_hands[p] = opp_hands[p] & ~opp_pass[p];
        }
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            base_hands[utt_pass_target_seat(p, pd)] |= opp_pass[p];
        }

        UTTState sim;
        memset(&sim, 0, sizeof(UTTState));
        sim.rules = obs->rules;
        utt_finalize_rules(&sim.rules);
        sim.starter = obs->starter;
        sim.moon_shooter = -1;

        for (int ci = 0; ci < nc; ci++) {
            uint64_t pm = combo_masks[ci];
            for (int p = 0; p < 4; p++) sim.hands[p] = base_hands[p];
            sim.hands[me] &= ~pm;
            sim.hands[target] |= pm;

            int st = utt_find_starter(&sim);
            sim.current_player = (uint8_t)st;
            sim.trick_leader = (uint8_t)st;

            double pred[4];
            utt_eval_value(&sim, wv, pred);
            totals[ci] += pred[me]; /* Maximize signed reward! */
        }
    }

    int best_ci = 0;
    double best_val = totals[0];
    for (int ci = 1; ci < nc; ci++) {
        if (totals[ci] > best_val) {
            best_val = totals[ci];
            best_ci = ci;
        }
    }
    for (int k = 0; k < k_pass; k++) out_best_cards[k] = (int32_t)combo_cards[best_ci][k];
    return k_pass;
}

/* ---- Universal SO-ISMCTS PUCT + KataGo Forced Playouts/Pruning + Max^n@9 ---- */

typedef struct {
    int parent;
    int first_child;
    int next_sibling;
    uint64_t child_mask;
    double total_reward;
    float prior;
    int visits;
    uint8_t move;
    uint8_t player_just_moved;
    uint8_t expanded;
} UTTPUCTNode;

static int c_utt_puct_core(
    const UTTObs *obs,
    const float *wv,
    const float *wp,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    double dirichlet_eps,
    int endgame_trick,
    int endgame_worlds,
    uint64_t seed,
    float *out_root_pi
) {
    UTTDetSpec spec;
    utt_build_det_spec(obs, &spec);
    UTTRng r;
    utt_rng_seed(&r, seed);

    UTTState sim;
    if (!utt_determinize_one(obs, &spec, &sim, &r)) return -1;

    uint64_t root_legal = utt_legal_mask(&sim);
    if (!root_legal) return -1;
    int root_cnt = __builtin_popcountll(root_legal);
    if (root_cnt == 1) {
        int only_mv = __builtin_ctzll(root_legal);
        if (out_root_pi != NULL) {
            memset(out_root_pi, 0, 52 * sizeof(float));
            out_root_pi[only_mv] = 1.0f;
        }
        return only_mv;
    }

    if (endgame_trick < UTT_HAND_SIZE && obs->trick_index >= endgame_trick && out_root_pi == NULL) {
        int eg = c_utt_pimc_maxn_act(obs, endgame_worlds, 120000, seed);
        if (eg >= 0) return eg;
    }

    if (num_iterations <= 0) {
        float probs[52];
        utt_eval_policy_probs(&sim, (int)obs->player, root_legal, wp, probs);
        int best = __builtin_ctzll(root_legal);
        float bp = -1.0f;
        uint64_t t = root_legal;
        while (t) {
            int c = __builtin_ctzll(t); t &= (t - 1ULL);
            if (probs[c] > bp) { bp = probs[c]; best = c; }
        }
        if (out_root_pi != NULL) memcpy(out_root_pi, probs, 52 * sizeof(float));
        return best;
    }

    int max_nodes = num_iterations * 14 + 256;
    UTTPUCTNode *pool = (UTTPUCTNode *)malloc((size_t)max_nodes * sizeof(UTTPUCTNode));
    if (!pool) return __builtin_ctzll(root_legal);

    int num_nodes = 1;
    pool[0].parent = -1;
    pool[0].first_child = -1;
    pool[0].next_sibling = -1;
    pool[0].child_mask = 0ULL;
    pool[0].total_reward = 0.0;
    pool[0].prior = 1.0f;
    pool[0].visits = 0;
    pool[0].move = 255;
    pool[0].player_just_moved = 255;
    pool[0].expanded = 1;

    float root_probs[52];
    utt_eval_policy_probs(&sim, (int)obs->player, root_legal, wp, root_probs);

    if (dirichlet_eps > 1e-6 && root_cnt > 1) {
        double noise[13], nsum = 0.0;
        int rc = 0;
        uint64_t rt = root_legal;
        while (rt) {
            rt &= (rt - 1ULL);
            double u = ((double)(utt_rng_next(&r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double g = -log(u);
            noise[rc++] = g;
            nsum += g;
        }
        double inv_ns = (nsum > 1e-12) ? (1.0 / nsum) : (1.0 / (double)rc);
        rt = root_legal;
        for (int i = 0; i < rc; i++) {
            int c = __builtin_ctzll(rt); rt &= (rt - 1ULL);
            root_probs[c] = (float)((1.0 - dirichlet_eps) * root_probs[c] + dirichlet_eps * (noise[i] * inv_ns));
        }
    }

    uint64_t rt = root_legal;
    while (rt) {
        int c = __builtin_ctzll(rt); rt &= (rt - 1ULL);
        int ci = num_nodes++;
        UTTPUCTNode *ch = &pool[ci];
        ch->parent = 0;
        ch->first_child = -1;
        ch->next_sibling = pool[0].first_child;
        ch->child_mask = 0ULL;
        ch->total_reward = 0.0;
        ch->prior = root_probs[c];
        ch->visits = 0;
        ch->move = (uint8_t)c;
        ch->player_just_moved = obs->player;
        ch->expanded = 0;
        pool[0].first_child = ci;
        pool[0].child_mask |= (1ULL << c);
    }

    utt_rng_seed(&r, seed ^ 0x9e3779b97f4a7c15ULL);

    /* MuZero/KataGo per-seat tree Q-scale tracking so c_puct & fpu adapt automatically across games */
    double tree_min[4] = { 1e9, 1e9, 1e9, 1e9 };
    double tree_max[4] = { -1e9, -1e9, -1e9, -1e9 };

    for (int it = 0; it < num_iterations; it++) {
        if (!utt_determinize_one(obs, &spec, &sim, &r)) continue;
        int node_idx = 0;

        while (!sim.done && pool[node_idx].expanded) {
            uint64_t lm = utt_legal_mask(&sim);
            if (!lm) break;

            uint64_t missing = lm & ~pool[node_idx].child_mask;
            if (missing && num_nodes + 13 < max_nodes) {
                float probs[52];
                utt_eval_policy_probs(&sim, (int)sim.current_player, lm, wp, probs);
                uint64_t mt = missing;
                while (mt) {
                    int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                    int ci = num_nodes++;
                    UTTPUCTNode *ch = &pool[ci];
                    ch->parent = node_idx;
                    ch->first_child = -1;
                    ch->next_sibling = pool[node_idx].first_child;
                    ch->child_mask = 0ULL;
                    ch->total_reward = 0.0;
                    ch->prior = probs[mv];
                    ch->visits = 0;
                    ch->move = (uint8_t)mv;
                    ch->player_just_moved = sim.current_player;
                    ch->expanded = 0;
                    pool[node_idx].first_child = ci;
                    pool[node_idx].child_mask |= (1ULL << mv);
                }
            }

            int mover = (int)sim.current_player;
            double q_scale = (tree_max[mover] > tree_min[mover] + 1e-6)
                ? (tree_max[mover] - tree_min[mover])
                : 0.25;
            if (q_scale < 0.06) q_scale = 0.06;
            double eff_cpuct = c_puct * q_scale;

            int legal_visits = 0;
            double legal_prior_sum = 0.0;
            double visited_q_sum = 0.0;
            int visited_cnt = 0;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                UTTPUCTNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    legal_visits += ch->visits;
                    legal_prior_sum += (double)ch->prior;
                    if (ch->visits > 0) {
                        visited_q_sum += ch->total_reward / (double)ch->visits;
                        visited_cnt++;
                    }
                }
            }
            double fpu_val = (visited_cnt > 0)
                ? (visited_q_sum / (double)visited_cnt - fpu_reduction * q_scale)
                : 0.0;
            double sqrt_n = sqrt((double)(legal_visits + 1));
            double inv_p = (legal_prior_sum > 1e-9) ? (1.0 / legal_prior_sum) : 1.0;

            int best_idx = -1;
            double best_score = -1e18;
            int use_forced = (node_idx == 0 && dirichlet_eps > 1e-6 && out_root_pi != NULL && legal_visits > 0);
            int forced_idx = -1;
            double forced_best_pri = -1.0;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                UTTPUCTNode *ch = &pool[ci];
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
                    double score = q + eff_cpuct * p_norm * sqrt_n / (1.0 + (double)ch->visits);
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (forced_idx >= 0) best_idx = forced_idx;
            if (best_idx < 0) break;
            node_idx = best_idx;
            utt_step_one(&sim, pool[node_idx].move);
            if (pool[node_idx].visits == 0) break;
        }

        if (!sim.done && !pool[node_idx].expanded && num_nodes + 13 < max_nodes) {
            uint64_t lm = utt_legal_mask(&sim);
            float probs[52];
            utt_eval_policy_probs(&sim, (int)sim.current_player, lm, wp, probs);
            uint64_t mt = lm;
            while (mt) {
                int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                int ci = num_nodes++;
                UTTPUCTNode *ch = &pool[ci];
                ch->parent = node_idx;
                ch->first_child = -1;
                ch->next_sibling = pool[node_idx].first_child;
                ch->child_mask = 0ULL;
                ch->total_reward = 0.0;
                ch->prior = probs[mv];
                ch->visits = 0;
                ch->move = (uint8_t)mv;
                ch->player_just_moved = sim.current_player;
                ch->expanded = 0;
                pool[node_idx].first_child = ci;
                pool[node_idx].child_mask |= (1ULL << mv);
            }
            pool[node_idx].expanded = 1;
        }

        double rewards[4];
        if (sim.done) {
            float fr[4];
            utt_compute_rewards(&sim, fr);
            for (int p = 0; p < 4; p++) rewards[p] = (double)fr[p];
        } else if (wv == NULL) {
            /* Random rollout fallback for Round-0 bootstrap when wv == NULL */
            while (!sim.done) {
                uint64_t lm = utt_legal_mask(&sim);
                int cnt = __builtin_popcountll(lm);
                utt_step_one(&sim, utt_pick_kth_bit(lm, (int)utt_rng_bound(&r, (uint32_t)cnt)));
            }
            float fr[4];
            utt_compute_rewards(&sim, fr);
            for (int p = 0; p < 4; p++) rewards[p] = (double)fr[p];
        } else {
            utt_eval_value(&sim, wv, rewards);
        }

        while (node_idx != -1) {
            UTTPUCTNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) {
                int mp = (int)nd->player_just_moved;
                nd->total_reward += rewards[mp];
                double q_now = nd->total_reward / (double)nd->visits;
                if (q_now < tree_min[mp]) tree_min[mp] = q_now;
                if (q_now > tree_max[mp]) tree_max[mp] = q_now;
            }
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_ci = -1;
    int best_visits = -1;
    int total_visits = 0;
    double root_p_sum = 0.0;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        UTTPUCTNode *ch = &pool[ci];
        if ((root_legal >> ch->move) & 1ULL) {
            total_visits += ch->visits;
            root_p_sum += (double)ch->prior;
            if (ch->visits > best_visits) {
                best_visits = ch->visits;
                best_move = ch->move;
                best_ci = ci;
            }
        }
    }

    if (out_root_pi != NULL) {
        memset(out_root_pi, 0, 52 * sizeof(float));
        if (dirichlet_eps > 1e-6 && best_ci >= 0 && total_visits > 0) {
            int rm = (int)obs->player;
            double root_qs = (tree_max[rm] > tree_min[rm] + 1e-6) ? (tree_max[rm] - tree_min[rm]) : 0.25;
            if (root_qs < 0.06) root_qs = 0.06;
            double eff_root_cpuct = c_puct * root_qs;

            double inv_rp = (root_p_sum > 1e-9) ? (1.0 / root_p_sum) : 1.0;
            double sqrt_n = sqrt((double)(total_visits + 1));
            UTTPUCTNode *bch = &pool[best_ci];
            double best_q = (bch->visits > 0) ? (bch->total_reward / (double)bch->visits) : 0.0;
            double best_puct = best_q + eff_root_cpuct * ((double)bch->prior * inv_rp) * sqrt_n / (1.0 + (double)bch->visits);

            double pruned[52];
            memset(pruned, 0, sizeof(pruned));
            double p_tot = 0.0;
            for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
                UTTPUCTNode *ch = &pool[ci];
                if (!((root_legal >> ch->move) & 1ULL) || ch->visits <= 0) continue;
                int v_eff = ch->visits;
                if (ci != best_ci) {
                    double p_norm = (double)ch->prior * inv_rp;
                    int n_forced = (int)floor(sqrt(2.0 * p_norm * (double)total_visits));
                    double ch_q = ch->total_reward / (double)ch->visits;
                    int max_sub = (n_forced < v_eff) ? n_forced : v_eff;
                    while (max_sub > 0 && v_eff > 0) {
                        double puct_after = ch_q + eff_root_cpuct * p_norm * sqrt_n / (1.0 + (double)(v_eff - 1));
                        if (puct_after < best_puct) { v_eff--; max_sub--; }
                        else break;
                    }
                    if (v_eff <= 1) v_eff = 0;
                }
                pruned[ch->move] = (double)v_eff;
                p_tot += (double)v_eff;
            }
            if (p_tot > 0.0) {
                double inv_t = 1.0 / p_tot;
                for (int c = 0; c < 52; c++) out_root_pi[c] = (float)(pruned[c] * inv_t);
            } else {
                out_root_pi[best_move] = 1.0f;
            }
        } else if (total_visits > 0) {
            double inv_t = 1.0 / (double)total_visits;
            for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
                UTTPUCTNode *ch = &pool[ci];
                if ((root_legal >> ch->move) & 1ULL) {
                    out_root_pi[ch->move] = (float)((double)ch->visits * inv_t);
                }
            }
        } else {
            out_root_pi[best_move] = 1.0f;
        }
    }

    free(pool);
    return best_move;
}

int c_utt_puct_act(
    const UTTObs *obs,
    const float *wv,
    const float *wp,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    int endgame_trick,
    int endgame_worlds,
    uint64_t seed
) {
    return c_utt_puct_core(
        obs, wv, wp, num_iterations, c_puct, fpu_reduction, 0.0,
        endgame_trick, endgame_worlds, seed, NULL
    );
}

static inline void utt_obs_from_state(const UTTState *s, int seat, UTTObs *obs) {
    memset(obs, 0, sizeof(UTTObs));
    obs->rules = s->rules;
    obs->my_hand = s->hands[seat];
    obs->played = s->played;
    for (int p = 0; p < 4; p++) {
        obs->completed_by[p] = s->completed_by[p];
        obs->card_score[p] = s->card_score[p];
        obs->neg_score[p] = s->neg_score[p];
        obs->pos_score[p] = s->pos_score[p];
        obs->tricks_won[p] = s->tricks_won[p];
        obs->hand_sizes[p] = (uint8_t)__builtin_popcountll(s->hands[p]);
        obs->voids[p] = s->voids[p];
    }
    obs->trick_len = s->trick_len;
    for (int i = 0; i < s->trick_len; i++) {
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
    if (s->phase == 0 && s->rules.pass_count > 0 && s->rules.pass_direction != 0 && s->passed_cards[seat]) {
        obs->pinned_seat = (int8_t)utt_pass_target_seat(seat, s->rules.pass_direction);
        obs->pinned_mask = s->passed_cards[seat];
    } else {
        obs->pinned_seat = -1;
        obs->pinned_mask = 0ULL;
    }
}

/* Multi-Game KataGo Self-Play Data Generator: plays `n_hands` games, each with its own `rules_arr[h]`! */
void c_utt_generate_data(
    const TrickRules *rules_arr,
    int n_hands,
    int full_iters,
    int fast_iters,
    double full_prob,
    const float *wv,
    const float *wp,
    double c_puct,
    double dirichlet_eps,
    int pass_worlds,
    int endgame_trick,
    uint64_t seed,
    float *out_vc,    /* max_v x 52 x 20 */
    float *out_vs,    /* max_v x 4  x 18 */
    float *out_vg,    /* max_v x 40      */
    float *out_vy,    /* max_v x 4       */
    float *out_vaux,  /* max_v x 8 (4 moon flags + 4 tricks/13) */
    int32_t *out_v_count,
    float *out_pc,    /* max_p x 52 x 24 */
    float *out_ps,    /* max_p x 4  x 16 */
    float *out_pg,    /* max_p x 40      */
    uint8_t *out_pm,  /* max_p x 52      */
    float *out_ppi,   /* max_p x 52      */
    int32_t *out_p_count
) {
    UTTRng r;
    utt_rng_seed(&r, seed);
    const float inv13 = 1.0f / 13.0f;
    int32_t v_total = 0;
    int32_t p_total = 0;

    float *h_vc = (float *)malloc((size_t)64 * 52 * UTT_VC_DIM * sizeof(float));
    float *h_vs = (float *)malloc((size_t)64 * 4 * UTT_VS_DIM * sizeof(float));
    float *h_vg = (float *)malloc((size_t)64 * UTT_VG_DIM * sizeof(float));
    int32_t h_vref[64];
    if (!h_vc || !h_vs || !h_vg) {
        free(h_vc); free(h_vs); free(h_vg);
        return;
    }

    for (int h = 0; h < n_hands; h++) {
        UTTState s;
        utt_reset_random(&s, &rules_arr[h], &r);

        if (s.phase == 1) {
            int k_pass = (int)s.rules.pass_count;
            int planned_seat = (int)utt_rng_bound(&r, 4);
            for (int p = 0; p < 4; p++) {
                if (wv != NULL && p == planned_seat && pass_worlds > 0) {
                    UTTObs obs;
                    utt_obs_from_state(&s, p, &obs);
                    int32_t best_c[3] = { 0, 1, 2 };
                    int got = c_utt_pass_plan(&obs, wv, pass_worlds, best_c, utt_rng_next(&r));
                    if (got == k_pass) {
                        uint64_t pm = 0ULL;
                        for (int k = 0; k < k_pass; k++) pm |= (1ULL << best_c[k]);
                        s.pending_pass[p] = pm;
                        continue;
                    }
                }
                s.pending_pass[p] = utt_random_pass_mask(s.hands[p], k_pass, &r);
            }
            utt_finish_pass_swap(&s);
        }

        int n_vrec = 0;
        /* Record all 4 viewpoints at Trick 0 for passing/opening V accuracy */
        for (int rp = 0; rp < 4; rp++) {
            utt_encode_v_one(
                &s, rp,
                h_vc + (size_t)n_vrec * 52 * UTT_VC_DIM,
                h_vs + (size_t)n_vrec * 4 * UTT_VS_DIM,
                h_vg + (size_t)n_vrec * UTT_VG_DIM
            );
            h_vref[n_vrec++] = rp;
        }

        while (!s.done) {
            int p = (int)s.current_player;
            uint64_t lm = utt_legal_mask(&s);
            int lcnt = __builtin_popcountll(lm);
            int mv;

            if (lcnt <= 1) {
                mv = __builtin_ctzll(lm);
            } else if (endgame_trick < UTT_HAND_SIZE && s.trick_index >= endgame_trick) {
                UTTObs obs;
                utt_obs_from_state(&s, p, &obs);
                mv = c_utt_pimc_maxn_act(&obs, 8, 60000, utt_rng_next(&r));
                if (mv < 0 || !((lm >> mv) & 1ULL)) mv = __builtin_ctzll(lm);
            } else {
                UTTObs obs;
                utt_obs_from_state(&s, p, &obs);
                double u_cap = ((double)(utt_rng_next(&r) >> 11)) * (1.0 / 9007199254740992.0);
                int is_full = (u_cap < full_prob) ? 1 : 0;
                int iters = is_full ? full_iters : fast_iters;
                double d_eps = is_full ? dirichlet_eps : 0.0;

                float pi[52];
                mv = c_utt_puct_core(
                    &obs, wv, wp, iters, c_puct, 0.08, d_eps,
                    endgame_trick, 16, utt_rng_next(&r), pi
                );
                if (mv < 0 || !((lm >> mv) & 1ULL)) mv = __builtin_ctzll(lm);

                if (is_full) {
                    utt_encode_p_one(
                        &s, p, lm,
                        out_pc + (size_t)p_total * 52 * UTT_PC_DIM,
                        out_ps + (size_t)p_total * 4 * UTT_PS_DIM,
                        out_pg + (size_t)p_total * UTT_PG_DIM
                    );
                    uint8_t *mrow = out_pm + (size_t)p_total * 52;
                    memset(mrow, 0, 52);
                    uint64_t t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        mrow[c] = 1;
                    }
                    memcpy(out_ppi + (size_t)p_total * 52, pi, 52 * sizeof(float));
                    p_total++;
                }

                /* Mild opening exploration on tricks 0..3 */
                if (s.trick_index < 4 && ((is_full && (utt_rng_next(&r) & 3ULL) == 0ULL) ||
                                          (!is_full && (utt_rng_next(&r) & 7ULL) == 0ULL))) {
                    double u = ((double)(utt_rng_next(&r) >> 11)) * (1.0 / 9007199254740992.0);
                    double acc_p = 0.0;
                    uint64_t t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        acc_p += (double)pi[c];
                        if (u <= acc_p) { mv = c; break; }
                    }
                }
            }

            utt_step_one(&s, mv);

            /* Subsample ~1/2 of intermediate plies? Record every 2nd ply + Trick 0 (~29 V rows/hand!) */
            if (!s.done && (s.ply & 1) == 0 && n_vrec < 64) {
                utt_encode_v_one(
                    &s, (int)s.current_player,
                    h_vc + (size_t)n_vrec * 52 * UTT_VC_DIM,
                    h_vs + (size_t)n_vrec * 4 * UTT_VS_DIM,
                    h_vg + (size_t)n_vrec * UTT_VG_DIM
                );
                h_vref[n_vrec++] = (int)s.current_player;
            }
        }

        float final_rew[4];
        utt_compute_rewards(&s, final_rew);
        for (int i = 0; i < n_vrec; i++) {
            int ref = h_vref[i];
            memcpy(out_vc + (size_t)v_total * 52 * UTT_VC_DIM, h_vc + (size_t)i * 52 * UTT_VC_DIM, 52 * UTT_VC_DIM * sizeof(float));
            memcpy(out_vs + (size_t)v_total * 4 * UTT_VS_DIM,  h_vs + (size_t)i * 4 * UTT_VS_DIM,  4 * UTT_VS_DIM * sizeof(float));
            memcpy(out_vg + (size_t)v_total * UTT_VG_DIM,      h_vg + (size_t)i * UTT_VG_DIM,      UTT_VG_DIM * sizeof(float));
            float *yr = out_vy + (size_t)v_total * 4;
            float *va = out_vaux + (size_t)v_total * 8;
            for (int off = 0; off < 4; off++) {
                int seat = (ref + off) & 3;
                yr[off] = final_rew[seat];
                va[off] = (s.moon_shooter == seat) ? 1.0f : 0.0f;
                va[4 + off] = (float)s.tricks_won[seat] * inv13;
            }
            v_total++;
        }
    }

    free(h_vc); free(h_vs); free(h_vg);
    *out_v_count = v_total;
    *out_p_count = p_total;
}

/* Duplicate-Deal Universal Evaluator: plays `num_deals` paired 4-seat rotated deals for ANY TrickRules.
 * Positive `out_deal_diffs[d]` means Challenger beat Baseline! */
void c_utt_eval_duplicate(
    const TrickRules *base_rules,
    int num_deals,
    const float *wv_c,
    const float *wp_c,
    int iters_c,
    double c_puct_c,
    double fpu_c,
    int pass_worlds_c,
    int eg_trick_c,
    int eg_worlds_c,
    const float *wv_b,
    const float *wp_b,
    int iters_b,
    double c_puct_b,
    double fpu_b,
    int pass_worlds_b,
    int eg_trick_b,
    int eg_worlds_b,
    uint64_t seed,
    float *out_deal_diffs,
    float *out_c_mean,
    float *out_b_mean,
    int32_t *out_c_moons,
    int32_t *out_b_moons
) {
    UTTRng deal_rng;
    utt_rng_seed(&deal_rng, seed);

    double c_sum = 0.0, b_sum = 0.0;
    int32_t c_moons = 0, b_moons = 0;

    for (int d = 0; d < num_deals; d++) {
        uint8_t deck[52];
        for (int i = 0; i < 52; i++) deck[i] = (uint8_t)i;
        for (int i = 51; i > 0; i--) {
            int j = (int)utt_rng_bound(&deal_rng, (uint32_t)(i + 1));
            uint8_t tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp;
        }
        uint64_t deal_hands[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
        for (int p = 0; p < 4; p++) {
            for (int k = 0; k < 13; k++) deal_hands[p] |= (1ULL << deck[p * 13 + k]);
        }
        int starter = (int)utt_rng_bound(&deal_rng, 4);

        TrickRules rules = *base_rules;
        if (rules.pass_count > 0) {
            rules.pass_direction = (uint8_t)(d & 3);
        }
        utt_finalize_rules(&rules);

        double deal_diff_sum = 0.0;

        for (int c_seat = 0; c_seat < 4; c_seat++) {
            UTTState s;
            utt_reset_from_hands(&s, &rules, deal_hands, starter);

            UTTRng act_rng;
            utt_rng_seed(&act_rng, seed ^ ((uint64_t)(d * 4 + c_seat + 1) * 0x9e3779b97f4a7c15ULL));

            if (s.phase == 1) {
                int k_pass = (int)s.rules.pass_count;
                for (int p = 0; p < 4; p++) {
                    int is_c = (p == c_seat);
                    const float *wv = is_c ? wv_c : wv_b;
                    int pw = is_c ? pass_worlds_c : pass_worlds_b;
                    if (pw > 0) {
                        UTTObs obs;
                        utt_obs_from_state(&s, p, &obs);
                        int32_t best_c[3] = { 0, 1, 2 };
                        int got = c_utt_pass_plan(&obs, wv, pw, best_c, utt_rng_next(&act_rng));
                        if (got == k_pass) {
                            uint64_t pm = 0ULL;
                            for (int k = 0; k < k_pass; k++) pm |= (1ULL << best_c[k]);
                            s.pending_pass[p] = pm;
                            continue;
                        }
                    }
                    s.pending_pass[p] = utt_random_pass_mask(s.hands[p], k_pass, &act_rng);
                }
                utt_finish_pass_swap(&s);
            }

            while (!s.done) {
                int p = (int)s.current_player;
                uint64_t lm = utt_legal_mask(&s);
                int mv;
                if (__builtin_popcountll(lm) <= 1) {
                    mv = __builtin_ctzll(lm);
                } else {
                    int is_c = (p == c_seat);
                    UTTObs obs;
                    utt_obs_from_state(&s, p, &obs);
                    mv = c_utt_puct_act(
                        &obs,
                        is_c ? wv_c : wv_b,
                        is_c ? wp_c : wp_b,
                        is_c ? iters_c : iters_b,
                        is_c ? c_puct_c : c_puct_b,
                        is_c ? fpu_c : fpu_b,
                        is_c ? eg_trick_c : eg_trick_b,
                        is_c ? eg_worlds_c : eg_worlds_b,
                        utt_rng_next(&act_rng)
                    );
                    if (mv < 0 || !((lm >> mv) & 1ULL)) mv = __builtin_ctzll(lm);
                }
                utt_step_one(&s, mv);
            }

            float rew[4];
            utt_compute_rewards(&s, rew);
            double c_r = (double)rew[c_seat];
            double b_r = 0.0;
            for (int p = 0; p < 4; p++) {
                if (p != c_seat) b_r += (double)rew[p];
            }
            b_r /= 3.0;
            c_sum += c_r;
            b_sum += b_r;
            deal_diff_sum += (c_r - b_r);

            if (s.moon_shooter >= 0) {
                if (s.moon_shooter == c_seat) c_moons++;
                else b_moons++;
            }
        }

        out_deal_diffs[d] = (float)(deal_diff_sum * 0.25);
    }

    double denom = (num_deals > 0) ? (double)(num_deals * 4) : 1.0;
    *out_c_mean = (float)(c_sum / denom);
    *out_b_mean = (float)(b_sum / denom);
    *out_c_moons = c_moons;
    *out_b_moons = b_moons;
}

/* ============================================================================
 * Phase 2: GPU-Batched Multi-Tree SO-ISMCTS (UTTPuctTree / UTTPuctBatch / UTTSelfPlayPool)
 * Keeps all game state, determinization, PUCT trees, Max^n@9, and feature encoding in C,
 * suspending B parallel trees at neural V/P leaves for one contiguous GPU bf16 batch call!
 * ============================================================================ */

#define UTT_TREE_IDLE         0
#define UTT_TREE_NEED_ROOT_P  1
#define UTT_TREE_NEED_MID_P   2
#define UTT_TREE_NEED_LEAF_VP 3
#define UTT_TREE_NEED_LEAF_V  4
#define UTT_TREE_DONE         5

typedef struct {
    UTTObs obs;
    UTTDetSpec spec;
    UTTState sim;
    UTTPUCTNode *pool;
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
    double tree_min[4];
    double tree_max[4];
    UTTRng rng;
    int best_move;
    float root_pi[52];
} UTTPuctTree;

static void utt_sim_for_root_p_from_obs(const UTTObs *obs, UTTState *sim) {
    memset(sim, 0, sizeof(UTTState));
    sim->rules = obs->rules;
    utt_finalize_rules(&sim->rules);
    sim->hands[obs->player] = obs->my_hand;
    sim->played = obs->played;
    for (int p = 0; p < 4; p++) {
        sim->completed_by[p] = obs->completed_by[p];
        sim->card_score[p] = obs->card_score[p];
        sim->neg_score[p] = obs->neg_score[p];
        sim->pos_score[p] = obs->pos_score[p];
        sim->tricks_won[p] = obs->tricks_won[p];
        sim->voids[p] = obs->voids[p];
    }
    sim->trick_len = obs->trick_len;
    for (int i = 0; i < obs->trick_len; i++) {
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
}

static inline void utt_norm_legal_probs(uint64_t lm, const float in_p[52], float out_p[52]) {
    memset(out_p, 0, 52 * sizeof(float));
    double s = 0.0;
    uint64_t t = lm;
    while (t) {
        int c = __builtin_ctzll(t); t &= (t - 1ULL);
        float v = in_p[c];
        if (v > 0.0f && isfinite(v)) {
            out_p[c] = v;
            s += (double)v;
        }
    }
    if (s > 1e-9) {
        float inv = (float)(1.0 / s);
        t = lm;
        while (t) {
            int c = __builtin_ctzll(t); t &= (t - 1ULL);
            out_p[c] *= inv;
        }
    } else {
        int cnt = __builtin_popcountll(lm);
        float u = (cnt > 0) ? (1.0f / (float)cnt) : 0.0f;
        t = lm;
        while (t) {
            int c = __builtin_ctzll(t); t &= (t - 1ULL);
            out_p[c] = u;
        }
    }
}

static void utt_tree_finalize(UTTPuctTree *t) {
    int best_move = __builtin_ctzll(t->root_legal);
    int best_ci = -1;
    int best_visits = -1;
    int total_visits = 0;
    double root_p_sum = 0.0;
    for (int ci = t->pool[0].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
        UTTPUCTNode *ch = &t->pool[ci];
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
            double root_qs = (t->tree_max[rm] > t->tree_min[rm] + 1e-6)
                ? (t->tree_max[rm] - t->tree_min[rm])
                : 0.25;
            if (root_qs < 0.06) root_qs = 0.06;
            double eff_root_cpuct = t->c_puct * root_qs;

            double inv_rp = (root_p_sum > 1e-9) ? (1.0 / root_p_sum) : 1.0;
            double sqrt_n = sqrt((double)(total_visits + 1));
            UTTPUCTNode *bch = &t->pool[best_ci];
            double best_q = (bch->visits > 0) ? (bch->total_reward / (double)bch->visits) : 0.0;
            double best_puct = best_q + eff_root_cpuct * ((double)bch->prior * inv_rp) * sqrt_n / (1.0 + (double)bch->visits);

            double pruned[52];
            memset(pruned, 0, sizeof(pruned));
            double p_tot = 0.0;
            for (int ci = t->pool[0].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
                UTTPUCTNode *ch = &t->pool[ci];
                if (!((t->root_legal >> ch->move) & 1ULL) || ch->visits <= 0) continue;
                int v_eff = ch->visits;
                if (ci != best_ci) {
                    double p_norm = (double)ch->prior * inv_rp;
                    int n_forced = (int)floor(sqrt(2.0 * p_norm * (double)total_visits));
                    double ch_q = ch->total_reward / (double)ch->visits;
                    int max_sub = (n_forced < v_eff) ? n_forced : v_eff;
                    while (max_sub > 0 && v_eff > 0) {
                        double puct_after = ch_q + eff_root_cpuct * p_norm * sqrt_n / (1.0 + (double)(v_eff - 1));
                        if (puct_after < best_puct) { v_eff--; max_sub--; }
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
                UTTPUCTNode *ch = &t->pool[ci];
                if ((t->root_legal >> ch->move) & 1ULL) {
                    t->root_pi[ch->move] = (float)((double)ch->visits * inv_t);
                }
            }
        } else {
            t->root_pi[best_move] = 1.0f;
        }
    }
    t->state = UTT_TREE_DONE;
}

static inline void utt_tree_backprop(UTTPuctTree *t, const double rewards[4]) {
    int idx = t->node_idx;
    while (idx != -1) {
        UTTPUCTNode *nd = &t->pool[idx];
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

/* Descend from current `t->node_idx` in `t->sim` until needing P, needing V/VP, or hitting terminal. */
static void utt_tree_descend(UTTPuctTree *t) {
    while (!t->sim.done && t->pool[t->node_idx].expanded) {
        uint64_t lm = utt_legal_mask(&t->sim);
        if (!lm) break;

        uint64_t missing = lm & ~t->pool[t->node_idx].child_mask;
        if (missing && t->num_nodes + 13 < t->max_nodes) {
            /* Zero-roundtrip internal SO-ISMCTS discovery: assign lightweight uniform prior
             * (exact Transformer P is still used at root and on every 2nd-visit leaf expansion). */
            int lcnt = __builtin_popcountll(lm);
            float u_pri = (lcnt > 0) ? (1.0f / (float)lcnt) : 0.1f;
            uint64_t mt = missing;
            while (mt && t->num_nodes < t->max_nodes) {
                int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                int ci = t->num_nodes++;
                UTTPUCTNode *ch = &t->pool[ci];
                ch->parent = t->node_idx;
                ch->first_child = -1;
                ch->next_sibling = t->pool[t->node_idx].first_child;
                ch->child_mask = 0ULL;
                ch->total_reward = 0.0;
                ch->prior = u_pri;
                ch->visits = 0;
                ch->move = (uint8_t)mv;
                ch->player_just_moved = t->sim.current_player;
                ch->expanded = 0;
                t->pool[t->node_idx].first_child = ci;
                t->pool[t->node_idx].child_mask |= (1ULL << mv);
            }
        }

        int mover = (int)t->sim.current_player;
        double q_scale = (t->tree_max[mover] > t->tree_min[mover] + 1e-6)
            ? (t->tree_max[mover] - t->tree_min[mover])
            : 0.25;
        if (q_scale < 0.06) q_scale = 0.06;
        double eff_cpuct = t->c_puct * q_scale;

        int legal_visits = 0;
        double legal_prior_sum = 0.0;
        double visited_q_sum = 0.0;
        int visited_cnt = 0;
        for (int ci = t->pool[t->node_idx].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
            UTTPUCTNode *ch = &t->pool[ci];
            if ((lm >> ch->move) & 1ULL) {
                legal_visits += ch->visits;
                legal_prior_sum += (double)ch->prior;
                if (ch->visits > 0) {
                    visited_q_sum += ch->total_reward / (double)ch->visits;
                    visited_cnt++;
                }
            }
        }
        double fpu_val = (visited_cnt > 0)
            ? (visited_q_sum / (double)visited_cnt - t->fpu_reduction * q_scale)
            : 0.0;
        double sqrt_n = sqrt((double)(legal_visits + 1));
        double inv_p = (legal_prior_sum > 1e-9) ? (1.0 / legal_prior_sum) : 1.0;

        int best_idx = -1;
        double best_score = -1e18;
        int use_forced = (t->node_idx == 0 && t->dirichlet_eps > 1e-6 && t->want_pi && legal_visits > 0);
        int forced_idx = -1;
        double forced_best_pri = -1.0;
        for (int ci = t->pool[t->node_idx].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
            UTTPUCTNode *ch = &t->pool[ci];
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
                double score = q + eff_cpuct * p_norm * sqrt_n / (1.0 + (double)ch->visits);
                if (score > best_score) {
                    best_score = score;
                    best_idx = ci;
                }
            }
        }
        if (forced_idx >= 0) best_idx = forced_idx;
        if (best_idx < 0) break;
        t->node_idx = best_idx;
        utt_step_one(&t->sim, t->pool[t->node_idx].move);
        if (t->pool[t->node_idx].visits == 0) break;
    }

    if (t->sim.done) {
        float fr[4];
        utt_compute_rewards(&t->sim, fr);
        double rew[4] = { fr[0], fr[1], fr[2], fr[3] };
        utt_tree_backprop(t, rew);
        t->cur_iter++;
        return; /* Caller will start next iteration! */
    }

    t->pending_v_ref = (int)t->sim.current_player;
    /* KataGo/Lc0 Lazy Expansion: only call P to expand a leaf on its 2nd visit (visits >= 1)!
     * On its 1st visit (visits == 0), evaluate V only -> cuts ~70% of P GPU batches with zero Elo loss! */
    if (!t->pool[t->node_idx].expanded && t->pool[t->node_idx].visits >= 1 && t->num_nodes + 13 < t->max_nodes) {
        t->pending_lm = utt_legal_mask(&t->sim);
        t->state = UTT_TREE_NEED_LEAF_VP;
    } else {
        t->pending_lm = 0ULL;
        t->state = UTT_TREE_NEED_LEAF_V;
    }
}

static void utt_tree_advance(UTTPuctTree *t) {
    while (t->state == UTT_TREE_IDLE) {
        if (t->cur_iter >= t->target_iters) {
            utt_tree_finalize(t);
            return;
        }
        if (!utt_determinize_one(&t->obs, &t->spec, &t->sim, &t->rng)) {
            t->cur_iter++;
            continue;
        }
        t->node_idx = 0;
        utt_tree_descend(t);
        /* If sim was terminal, state stayed IDLE and cur_iter++ -> loop continues! */
    }
}

static void utt_tree_start(
    UTTPuctTree *t,
    const UTTObs *obs,
    int target_iters,
    double c_puct,
    double fpu_reduction,
    double dirichlet_eps,
    int want_pi,
    uint64_t seed
) {
    t->obs = *obs;
    utt_finalize_rules(&t->obs.rules);
    utt_build_det_spec(&t->obs, &t->spec);
    utt_sim_for_root_p_from_obs(&t->obs, &t->sim);

    t->root_legal = utt_legal_mask(&t->sim);
    int rcnt = __builtin_popcountll(t->root_legal);
    memset(t->root_pi, 0, 52 * sizeof(float));

    if (rcnt <= 1) {
        t->best_move = (rcnt == 1) ? __builtin_ctzll(t->root_legal) : 0;
        if (rcnt == 1) t->root_pi[t->best_move] = 1.0f;
        t->state = UTT_TREE_DONE;
        return;
    }

    t->target_iters = target_iters;
    t->cur_iter = 0;
    t->node_idx = 0;
    t->c_puct = c_puct;
    t->fpu_reduction = fpu_reduction;
    t->dirichlet_eps = dirichlet_eps;
    t->want_pi = want_pi;
    for (int p = 0; p < 4; p++) {
        t->tree_min[p] = 1e9;
        t->tree_max[p] = -1e9;
    }
    utt_rng_seed(&t->rng, seed);

    t->num_nodes = 1;
    t->pool[0].parent = -1;
    t->pool[0].first_child = -1;
    t->pool[0].next_sibling = -1;
    t->pool[0].child_mask = 0ULL;
    t->pool[0].total_reward = 0.0;
    t->pool[0].prior = 1.0f;
    t->pool[0].visits = 0;
    t->pool[0].move = 255;
    t->pool[0].player_just_moved = 255;
    t->pool[0].expanded = 1;

    t->pending_lm = t->root_legal;
    t->state = UTT_TREE_NEED_ROOT_P;
}

static void utt_tree_apply(
    UTTPuctTree *t,
    const float *v_rel,   /* length 4 or NULL */
    const float *p_raw    /* length 52 or NULL */
) {
    if (t->state == UTT_TREE_NEED_ROOT_P) {
        float probs[52];
        utt_norm_legal_probs(t->root_legal, p_raw, probs);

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
            t->state = UTT_TREE_DONE;
            return;
        }

        int root_cnt = __builtin_popcountll(t->root_legal);
        if (t->dirichlet_eps > 1e-6 && root_cnt > 1) {
            double noise[13], nsum = 0.0;
            int rc = 0;
            uint64_t rt = t->root_legal;
            while (rt) {
                rt &= (rt - 1ULL);
                double u = ((double)(utt_rng_next(&t->rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                double g = -log(u);
                noise[rc++] = g;
                nsum += g;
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
            UTTPUCTNode *ch = &t->pool[ci];
            ch->parent = 0;
            ch->first_child = -1;
            ch->next_sibling = t->pool[0].first_child;
            ch->child_mask = 0ULL;
            ch->total_reward = 0.0;
            ch->prior = probs[c];
            ch->visits = 0;
            ch->move = (uint8_t)c;
            ch->player_just_moved = t->obs.player;
            ch->expanded = 0;
            t->pool[0].first_child = ci;
            t->pool[0].child_mask |= (1ULL << c);
        }
        t->state = UTT_TREE_IDLE;
        utt_tree_advance(t);
        return;
    }

    if (t->state == UTT_TREE_NEED_MID_P) {
        float probs[52];
        utt_norm_legal_probs(t->pending_lm, p_raw, probs);
        uint64_t missing = t->pending_lm & ~t->pool[t->node_idx].child_mask;
        uint64_t mt = missing;
        while (mt && t->num_nodes < t->max_nodes) {
            int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
            int ci = t->num_nodes++;
            UTTPUCTNode *ch = &t->pool[ci];
            ch->parent = t->node_idx;
            ch->first_child = -1;
            ch->next_sibling = t->pool[t->node_idx].first_child;
            ch->child_mask = 0ULL;
            ch->total_reward = 0.0;
            ch->prior = probs[mv];
            ch->visits = 0;
            ch->move = (uint8_t)mv;
            ch->player_just_moved = t->sim.current_player;
            ch->expanded = 0;
            t->pool[t->node_idx].first_child = ci;
            t->pool[t->node_idx].child_mask |= (1ULL << mv);
        }
        t->state = UTT_TREE_IDLE;
        utt_tree_descend(t);
        if (t->state == UTT_TREE_IDLE) utt_tree_advance(t);
        return;
    }

    if (t->state == UTT_TREE_NEED_LEAF_VP || t->state == UTT_TREE_NEED_LEAF_V) {
        if (t->state == UTT_TREE_NEED_LEAF_VP && !t->pool[t->node_idx].expanded && t->num_nodes + 13 < t->max_nodes) {
            float probs[52];
            utt_norm_legal_probs(t->pending_lm, p_raw, probs);
            uint64_t mt = t->pending_lm;
            while (mt) {
                int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                int ci = t->num_nodes++;
                UTTPUCTNode *ch = &t->pool[ci];
                ch->parent = t->node_idx;
                ch->first_child = -1;
                ch->next_sibling = t->pool[t->node_idx].first_child;
                ch->child_mask = 0ULL;
                ch->total_reward = 0.0;
                ch->prior = probs[mv];
                ch->visits = 0;
                ch->move = (uint8_t)mv;
                ch->player_just_moved = t->sim.current_player;
                ch->expanded = 0;
                t->pool[t->node_idx].first_child = ci;
                t->pool[t->node_idx].child_mask |= (1ULL << mv);
            }
            t->pool[t->node_idx].expanded = 1;
        }
        double rewards[4];
        for (int off = 0; off < 4; off++) {
            double val = (double)v_rel[off];
            if (val < -1.0) val = -1.0;
            if (val > 1.0) val = 1.0;
            rewards[(t->pending_v_ref + off) & 3] = val;
        }
        utt_tree_backprop(t, rewards);
        t->cur_iter++;
        t->state = UTT_TREE_IDLE;
        utt_tree_advance(t);
        return;
    }
}

/* ---- Standalone Batched PUCT Engine (for GPU-batched evaluation / live multi-game play) ---- */

typedef struct {
    int batch_size;
    int max_nodes;
    UTTPuctTree *trees;
    int *v_slot_map;
    int *p_slot_map;
    int last_nv;
    int last_np;
} UTTPuctBatch;

void *c_utt_puct_batch_create(int batch_size, int max_iters) {
    if (batch_size < 1) batch_size = 1;
    int max_nodes = (max_iters > 0 ? max_iters : 1) * 14 + 256;
    UTTPuctBatch *b = (UTTPuctBatch *)calloc(1, sizeof(UTTPuctBatch));
    b->batch_size = batch_size;
    b->max_nodes = max_nodes;
    b->trees = (UTTPuctTree *)calloc((size_t)batch_size, sizeof(UTTPuctTree));
    b->v_slot_map = (int *)calloc((size_t)batch_size, sizeof(int));
    b->p_slot_map = (int *)calloc((size_t)batch_size, sizeof(int));
    for (int i = 0; i < batch_size; i++) {
        b->trees[i].pool = (UTTPUCTNode *)malloc((size_t)max_nodes * sizeof(UTTPUCTNode));
        b->trees[i].max_nodes = max_nodes;
        b->trees[i].state = UTT_TREE_DONE;
    }
    return (void *)b;
}

void c_utt_puct_batch_destroy(void *handle) {
    UTTPuctBatch *b = (UTTPuctBatch *)handle;
    if (!b) return;
    for (int i = 0; i < b->batch_size; i++) free(b->trees[i].pool);
    free(b->trees);
    free(b->v_slot_map);
    free(b->p_slot_map);
    free(b);
}

void c_utt_puct_batch_start(
    void *handle,
    const UTTObs *obs_arr,
    int n_active,
    const int32_t *iters_arr,
    double c_puct,
    double fpu_reduction,
    double dirichlet_eps,
    int endgame_trick,
    int endgame_worlds,
    uint64_t seed
) {
    UTTPuctBatch *b = (UTTPuctBatch *)handle;
    if (n_active > b->batch_size) n_active = b->batch_size;
    UTTRng r;
    utt_rng_seed(&r, seed);
    for (int i = 0; i < b->batch_size; i++) {
        if (i >= n_active) {
            b->trees[i].state = UTT_TREE_DONE;
            b->trees[i].best_move = 0;
            continue;
        }
        const UTTObs *obs = &obs_arr[i];
        if (endgame_trick < UTT_HAND_SIZE && obs->trick_index >= endgame_trick && dirichlet_eps <= 1e-6) {
            int eg = c_utt_pimc_maxn_act(obs, endgame_worlds, 120000, utt_rng_next(&r));
            if (eg >= 0) {
                b->trees[i].best_move = eg;
                memset(b->trees[i].root_pi, 0, 52 * sizeof(float));
                b->trees[i].root_pi[eg] = 1.0f;
                b->trees[i].state = UTT_TREE_DONE;
                continue;
            }
        }
        utt_tree_start(
            &b->trees[i], obs, (int)iters_arr[i],
            c_puct, fpu_reduction, dirichlet_eps, (dirichlet_eps > 1e-6) ? 1 : 0,
            utt_rng_next(&r)
        );
    }
}

void c_utt_puct_batch_prepare(
    void *handle,
    float *out_vc, float *out_vs, float *out_vg, int32_t *out_nv,
    float *out_pc, float *out_ps, float *out_pg, uint8_t *out_pm, int32_t *out_np
) {
    UTTPuctBatch *b = (UTTPuctBatch *)handle;
    int nv = 0, np = 0;
    for (int i = 0; i < b->batch_size; i++) {
        UTTPuctTree *t = &b->trees[i];
        if (t->state == UTT_TREE_NEED_LEAF_V || t->state == UTT_TREE_NEED_LEAF_VP) {
            utt_encode_v_one(
                &t->sim, t->pending_v_ref,
                out_vc + (size_t)nv * 52 * UTT_VC_DIM,
                out_vs + (size_t)nv * 4 * UTT_VS_DIM,
                out_vg + (size_t)nv * UTT_VG_DIM
            );
            b->v_slot_map[nv++] = i;
        }
        if (t->state == UTT_TREE_NEED_ROOT_P || t->state == UTT_TREE_NEED_MID_P || t->state == UTT_TREE_NEED_LEAF_VP) {
            int player = (t->state == UTT_TREE_NEED_ROOT_P) ? (int)t->obs.player : (int)t->sim.current_player;
            utt_encode_p_one(
                &t->sim, player, t->pending_lm,
                out_pc + (size_t)np * 52 * UTT_PC_DIM,
                out_ps + (size_t)np * 4 * UTT_PS_DIM,
                out_pg + (size_t)np * UTT_PG_DIM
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

void c_utt_puct_batch_apply(
    void *handle,
    const float *in_v_rel,  /* last_nv x 4  */
    const float *in_p_probs /* last_np x 52 */
) {
    UTTPuctBatch *b = (UTTPuctBatch *)handle;
    /* Map each slot's V and P pointers cleanly before applying */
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
        utt_tree_apply(&b->trees[i], vp, pp);
    }
    if (use_heap) { free(vi); free(pi); }
}

void c_utt_puct_batch_get_results(void *handle, int n_active, int32_t *out_moves, float *out_pi) {
    UTTPuctBatch *b = (UTTPuctBatch *)handle;
    if (n_active > b->batch_size) n_active = b->batch_size;
    for (int i = 0; i < n_active; i++) {
        out_moves[i] = (int32_t)b->trees[i].best_move;
        if (out_pi != NULL) memcpy(out_pi + (size_t)i * 52, b->trees[i].root_pi, 52 * sizeof(float));
    }
}

/* ---- Continuous-Refill GPU Self-Play Pool (zero tail-latency stragglers!) ---- */

#define UTT_SP_SLOT_DONE      0
#define UTT_SP_SLOT_PASS_EVAL 1
#define UTT_SP_SLOT_TREE      2

typedef struct {
    UTTState game;
    UTTPuctTree tree;
    int mode;
    int is_full_move;

    /* Lightweight V-guided pass evaluation (evaluates `pass_cands` random subsets via GPU V batch!) */
    int pass_seat;
    int pass_cand_idx;
    int pass_num_cands;
    uint64_t pass_base_hands[4];
    uint64_t pass_cand_masks[32];
    uint64_t pass_best_mask;
    float pass_best_val;
    UTTState pass_sim;

    /* Current hand's recorded V states (flushed on hand end with exact final rewards) */
    float *h_vc;
    float *h_vs;
    float *h_vg;
    int h_vref[64];
    int n_vrec;

    /* Current move's saved P features (flushed when full-cap tree finishes) */
    float cur_pc[52 * UTT_PC_DIM];
    float cur_ps[4 * UTT_PS_DIM];
    float cur_pg[UTT_PG_DIM];
    uint8_t cur_pm[52];
    int has_saved_p;

    UTTRng rng;
} UTTSPSlot;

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
    int endgame_trick;

    const TrickRules *rules_queue;
    int total_hands;
    int next_hand_idx;
    int completed_hands;

    UTTSPSlot *slots;
    int *v_slot_map;
    int *v_is_pass;
    int *p_slot_map;
    int last_nv;
    int last_np;

    /* Output sample buffers owned by caller (Python numpy arrays) */
    float *out_vc;
    float *out_vs;
    float *out_vg;
    float *out_vy;
    float *out_vaux;
    int max_v_rows;
    int v_total;

    float *out_pc;
    float *out_ps;
    float *out_pg;
    uint8_t *out_pm;
    float *out_ppi;
    int max_p_rows;
    int p_total;
} UTTSelfPlayPool;

static void utt_sp_record_v_snapshot(UTTSPSlot *sl, int ref) {
    if (sl->n_vrec >= 64) return;
    utt_encode_v_one(
        &sl->game, ref,
        sl->h_vc + (size_t)sl->n_vrec * 52 * UTT_VC_DIM,
        sl->h_vs + (size_t)sl->n_vrec * 4 * UTT_VS_DIM,
        sl->h_vg + (size_t)sl->n_vrec * UTT_VG_DIM
    );
    sl->h_vref[sl->n_vrec++] = ref;
}

static void utt_sp_flush_hand_v(UTTSelfPlayPool *sp, UTTSPSlot *sl) {
    const float inv13 = 1.0f / 13.0f;
    float final_rew[4];
    utt_compute_rewards(&sl->game, final_rew);
    for (int i = 0; i < sl->n_vrec && sp->v_total < sp->max_v_rows; i++) {
        int ref = sl->h_vref[i];
        int vt = sp->v_total++;
        memcpy(sp->out_vc + (size_t)vt * 52 * UTT_VC_DIM, sl->h_vc + (size_t)i * 52 * UTT_VC_DIM, 52 * UTT_VC_DIM * sizeof(float));
        memcpy(sp->out_vs + (size_t)vt * 4 * UTT_VS_DIM,  sl->h_vs + (size_t)i * 4 * UTT_VS_DIM,  4 * UTT_VS_DIM * sizeof(float));
        memcpy(sp->out_vg + (size_t)vt * UTT_VG_DIM,      sl->h_vg + (size_t)i * UTT_VG_DIM,      UTT_VG_DIM * sizeof(float));
        float *yr = sp->out_vy + (size_t)vt * 4;
        float *va = sp->out_vaux + (size_t)vt * 8;
        for (int off = 0; off < 4; off++) {
            int seat = (ref + off) & 3;
            yr[off] = final_rew[seat];
            va[off] = (sl->game.moon_shooter == seat) ? 1.0f : 0.0f;
            va[4 + off] = (float)sl->game.tricks_won[seat] * inv13;
        }
    }
    sl->n_vrec = 0;
}

static void utt_sp_build_pass_sim(UTTSPSlot *sl) {
    int me = sl->pass_seat;
    int target = utt_pass_target_seat(me, sl->game.rules.pass_direction);
    uint64_t pm = sl->pass_cand_masks[sl->pass_cand_idx];
    memset(&sl->pass_sim, 0, sizeof(UTTState));
    sl->pass_sim.rules = sl->game.rules;
    utt_finalize_rules(&sl->pass_sim.rules);
    for (int p = 0; p < 4; p++) sl->pass_sim.hands[p] = sl->pass_base_hands[p];
    sl->pass_sim.hands[me] &= ~pm;
    sl->pass_sim.hands[target] |= pm;
    sl->pass_sim.starter = sl->game.starter;
    sl->pass_sim.moon_shooter = -1;
    int st = utt_find_starter(&sl->pass_sim);
    sl->pass_sim.current_player = (uint8_t)st;
    sl->pass_sim.trick_leader = (uint8_t)st;
}

static void utt_sp_advance_slot(UTTSelfPlayPool *sp, UTTSPSlot *sl);

static void utt_sp_start_next_hand(UTTSelfPlayPool *sp, UTTSPSlot *sl) {
    if (sp->next_hand_idx >= sp->total_hands) {
        sl->mode = UTT_SP_SLOT_DONE;
        return;
    }
    int hidx = sp->next_hand_idx++;
    TrickRules r = sp->rules_queue[hidx];
    utt_finalize_rules(&r);
    utt_reset_random(&sl->game, &r, &sl->rng);
    sl->n_vrec = 0;
    sl->has_saved_p = 0;

    if (sl->game.phase == 1) {
        int k_pass = (int)sl->game.rules.pass_count;
        int pd = (int)sl->game.rules.pass_direction;
        sl->pass_seat = (int)utt_rng_bound(&sl->rng, 4);

        /* Random passes for the other 3 seats */
        for (int p = 0; p < 4; p++) {
            if (p == sl->pass_seat) sl->game.pending_pass[p] = 0ULL;
            else sl->game.pending_pass[p] = utt_random_pass_mask(sl->game.hands[p], k_pass, &sl->rng);
        }

        if (sp->pass_cands > 0 && (k_pass == 2 || k_pass == 3)) {
            int nc = sp->pass_cands;
            if (nc > 32) nc = 32;
            sl->pass_num_cands = nc;
            sl->pass_cand_idx = 0;
            sl->pass_best_val = -1e9f;
            /* Precompute base hands after the 3 opponents' passes */
            sl->pass_base_hands[sl->pass_seat] = sl->game.hands[sl->pass_seat];
            for (int p = 0; p < 4; p++) {
                if (p == sl->pass_seat) continue;
                sl->pass_base_hands[p] = sl->game.hands[p] & ~sl->game.pending_pass[p];
            }
            for (int p = 0; p < 4; p++) {
                if (p == sl->pass_seat) continue;
                sl->pass_base_hands[utt_pass_target_seat(p, (uint8_t)pd)] |= sl->game.pending_pass[p];
            }
            for (int k = 0; k < nc; k++) {
                sl->pass_cand_masks[k] = utt_random_pass_mask(sl->game.hands[sl->pass_seat], k_pass, &sl->rng);
            }
            sl->pass_best_mask = sl->pass_cand_masks[0];
            utt_sp_build_pass_sim(sl);
            sl->mode = UTT_SP_SLOT_PASS_EVAL;
            return;
        }
        sl->game.pending_pass[sl->pass_seat] = utt_random_pass_mask(sl->game.hands[sl->pass_seat], k_pass, &sl->rng);
        utt_finish_pass_swap(&sl->game);
    }

    /* Record all 4 viewpoints at Trick 0 for strong pass/opening V accuracy */
    for (int rp = 0; rp < 4; rp++) utt_sp_record_v_snapshot(sl, rp);
    sl->mode = UTT_SP_SLOT_TREE;
    sl->tree.state = UTT_TREE_DONE;
    utt_sp_advance_slot(sp, sl);
}

static void utt_sp_advance_slot(UTTSelfPlayPool *sp, UTTSPSlot *sl) {
    while (sl->mode == UTT_SP_SLOT_TREE && sl->tree.state == UTT_TREE_DONE) {
        if (sl->game.done) {
            utt_sp_flush_hand_v(sp, sl);
            sp->completed_hands++;
            utt_sp_start_next_hand(sp, sl);
            return;
        }

        int p = (int)sl->game.current_player;
        uint64_t lm = utt_legal_mask(&sl->game);
        int lcnt = __builtin_popcountll(lm);

        if (lcnt <= 1) {
            int mv = (lcnt == 1) ? __builtin_ctzll(lm) : 0;
            utt_step_one(&sl->game, mv);
            if (!sl->game.done && (sl->game.ply & 1) == 0) utt_sp_record_v_snapshot(sl, (int)sl->game.current_player);
            continue;
        }

        if (sp->endgame_trick < UTT_HAND_SIZE && sl->game.trick_index >= sp->endgame_trick) {
            UTTObs obs;
            utt_obs_from_state(&sl->game, p, &obs);
            int mv = c_utt_pimc_maxn_act(&obs, 4, 15000, utt_rng_next(&sl->rng));
            if (mv < 0 || !((lm >> mv) & 1ULL)) mv = __builtin_ctzll(lm);
            utt_step_one(&sl->game, mv);
            if (!sl->game.done && (sl->game.ply & 1) == 0) utt_sp_record_v_snapshot(sl, (int)sl->game.current_player);
            continue;
        }

        /* Launch a PUCT search for this decision */
        double u_cap = ((double)(utt_rng_next(&sl->rng) >> 11)) * (1.0 / 9007199254740992.0);
        int is_full = (u_cap < sp->full_prob) ? 1 : 0;
        sl->is_full_move = is_full;
        int iters = is_full ? sp->full_iters : sp->fast_iters;
        double d_eps = is_full ? sp->dirichlet_eps : 0.0;

        if (is_full && sp->p_total < sp->max_p_rows) {
            utt_encode_p_one(&sl->game, p, lm, sl->cur_pc, sl->cur_ps, sl->cur_pg);
            for (int c = 0; c < 52; c++) sl->cur_pm[c] = (uint8_t)((lm >> c) & 1ULL);
            sl->has_saved_p = 1;
        } else {
            sl->has_saved_p = 0;
        }

        UTTObs obs;
        utt_obs_from_state(&sl->game, p, &obs);
        utt_tree_start(
            &sl->tree, &obs, iters,
            sp->c_puct, sp->fpu_reduction, d_eps, is_full,
            utt_rng_next(&sl->rng)
        );
        /* tree.state is now NEED_ROOT_P -> exit loop and wait for GPU batch! */
        return;
    }
}

void *c_utt_sp_create(
    int batch_size,
    int full_iters,
    int fast_iters,
    double full_prob,
    double c_puct,
    double fpu_reduction,
    double dirichlet_eps,
    int pass_cands,
    int endgame_trick,
    uint64_t seed
) {
    if (batch_size < 1) batch_size = 1;
    int max_iters = (full_iters > fast_iters) ? full_iters : fast_iters;
    int max_nodes = (max_iters > 0 ? max_iters : 1) * 14 + 256;

    UTTSelfPlayPool *sp = (UTTSelfPlayPool *)calloc(1, sizeof(UTTSelfPlayPool));
    sp->batch_size = batch_size;
    sp->max_nodes = max_nodes;
    sp->full_iters = full_iters;
    sp->fast_iters = fast_iters;
    sp->full_prob = full_prob;
    sp->c_puct = c_puct;
    sp->fpu_reduction = fpu_reduction;
    sp->dirichlet_eps = dirichlet_eps;
    sp->pass_cands = pass_cands;
    sp->endgame_trick = endgame_trick;

    sp->slots = (UTTSPSlot *)calloc((size_t)batch_size, sizeof(UTTSPSlot));
    sp->v_slot_map = (int *)calloc((size_t)batch_size, sizeof(int));
    sp->v_is_pass  = (int *)calloc((size_t)batch_size, sizeof(int));
    sp->p_slot_map = (int *)calloc((size_t)batch_size, sizeof(int));

    UTTRng r;
    utt_rng_seed(&r, seed);
    for (int i = 0; i < batch_size; i++) {
        UTTSPSlot *sl = &sp->slots[i];
        sl->tree.pool = (UTTPUCTNode *)malloc((size_t)max_nodes * sizeof(UTTPUCTNode));
        sl->tree.max_nodes = max_nodes;
        sl->h_vc = (float *)malloc((size_t)64 * 52 * UTT_VC_DIM * sizeof(float));
        sl->h_vs = (float *)malloc((size_t)64 * 4  * UTT_VS_DIM * sizeof(float));
        sl->h_vg = (float *)malloc((size_t)64 * UTT_VG_DIM * sizeof(float));
        sl->mode = UTT_SP_SLOT_DONE;
        utt_rng_seed(&sl->rng, utt_rng_next(&r));
    }
    return (void *)sp;
}

void c_utt_sp_destroy(void *handle) {
    UTTSelfPlayPool *sp = (UTTSelfPlayPool *)handle;
    if (!sp) return;
    for (int i = 0; i < sp->batch_size; i++) {
        free(sp->slots[i].tree.pool);
        free(sp->slots[i].h_vc);
        free(sp->slots[i].h_vs);
        free(sp->slots[i].h_vg);
    }
    free(sp->slots);
    free(sp->v_slot_map);
    free(sp->v_is_pass);
    free(sp->p_slot_map);
    free(sp);
}

void c_utt_sp_start_round(
    void *handle,
    const TrickRules *rules_arr,
    int n_hands,
    float *out_vc, float *out_vs, float *out_vg, float *out_vy, float *out_vaux, int max_v_rows,
    float *out_pc, float *out_ps, float *out_pg, uint8_t *out_pm, float *out_ppi, int max_p_rows
) {
    UTTSelfPlayPool *sp = (UTTSelfPlayPool *)handle;
    sp->rules_queue = rules_arr;
    sp->total_hands = n_hands;
    sp->next_hand_idx = 0;
    sp->completed_hands = 0;

    sp->out_vc = out_vc; sp->out_vs = out_vs; sp->out_vg = out_vg;
    sp->out_vy = out_vy; sp->out_vaux = out_vaux; sp->max_v_rows = max_v_rows; sp->v_total = 0;

    sp->out_pc = out_pc; sp->out_ps = out_ps; sp->out_pg = out_pg;
    sp->out_pm = out_pm; sp->out_ppi = out_ppi; sp->max_p_rows = max_p_rows; sp->p_total = 0;

    for (int i = 0; i < sp->batch_size; i++) {
        utt_sp_start_next_hand(sp, &sp->slots[i]);
    }
}

void c_utt_sp_prepare(
    void *handle,
    float *out_vc, float *out_vs, float *out_vg, int32_t *out_nv,
    float *out_pc, float *out_ps, float *out_pg, uint8_t *out_pm, int32_t *out_np
) {
    UTTSelfPlayPool *sp = (UTTSelfPlayPool *)handle;
    int nv = 0, np = 0;
    for (int i = 0; i < sp->batch_size; i++) {
        UTTSPSlot *sl = &sp->slots[i];
        if (sl->mode == UTT_SP_SLOT_DONE) continue;
        if (sl->mode == UTT_SP_SLOT_PASS_EVAL) {
            utt_encode_v_one(
                &sl->pass_sim, sl->pass_seat,
                out_vc + (size_t)nv * 52 * UTT_VC_DIM,
                out_vs + (size_t)nv * 4  * UTT_VS_DIM,
                out_vg + (size_t)nv * UTT_VG_DIM
            );
            sp->v_slot_map[nv] = i;
            sp->v_is_pass[nv] = 1;
            nv++;
            continue;
        }
        UTTPuctTree *t = &sl->tree;
        if (t->state == UTT_TREE_NEED_LEAF_V || t->state == UTT_TREE_NEED_LEAF_VP) {
            utt_encode_v_one(
                &t->sim, t->pending_v_ref,
                out_vc + (size_t)nv * 52 * UTT_VC_DIM,
                out_vs + (size_t)nv * 4  * UTT_VS_DIM,
                out_vg + (size_t)nv * UTT_VG_DIM
            );
            sp->v_slot_map[nv] = i;
            sp->v_is_pass[nv] = 0;
            nv++;
        }
        if (t->state == UTT_TREE_NEED_ROOT_P || t->state == UTT_TREE_NEED_MID_P || t->state == UTT_TREE_NEED_LEAF_VP) {
            int player = (t->state == UTT_TREE_NEED_ROOT_P) ? (int)t->obs.player : (int)t->sim.current_player;
            utt_encode_p_one(
                &t->sim, player, t->pending_lm,
                out_pc + (size_t)np * 52 * UTT_PC_DIM,
                out_ps + (size_t)np * 4  * UTT_PS_DIM,
                out_pg + (size_t)np * UTT_PG_DIM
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

void c_utt_sp_apply(
    void *handle,
    const float *in_v_rel,  /* last_nv x 4  */
    const float *in_p_probs /* last_np x 52 */
) {
    UTTSelfPlayPool *sp = (UTTSelfPlayPool *)handle;
    int v_idx[1024], p_idx[1024];
    int use_heap = (sp->batch_size > 1024);
    int *vi = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : v_idx;
    int *pi = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : p_idx;
    for (int i = 0; i < sp->batch_size; i++) { vi[i] = -1; pi[i] = -1; }
    for (int k = 0; k < sp->last_nv; k++) vi[sp->v_slot_map[k]] = k;
    for (int k = 0; k < sp->last_np; k++) pi[sp->p_slot_map[k]] = k;

    for (int i = 0; i < sp->batch_size; i++) {
        UTTSPSlot *sl = &sp->slots[i];
        if (sl->mode == UTT_SP_SLOT_DONE) continue;

        if (sl->mode == UTT_SP_SLOT_PASS_EVAL) {
            if (vi[i] >= 0) {
                float val = in_v_rel[(size_t)vi[i] * 4 + 0]; /* encoded from pass_seat viewpoint! */
                if (val > sl->pass_best_val) {
                    sl->pass_best_val = val;
                    sl->pass_best_mask = sl->pass_cand_masks[sl->pass_cand_idx];
                }
                sl->pass_cand_idx++;
                if (sl->pass_cand_idx < sl->pass_num_cands) {
                    utt_sp_build_pass_sim(sl);
                } else {
                    sl->game.pending_pass[sl->pass_seat] = sl->pass_best_mask;
                    utt_finish_pass_swap(&sl->game);
                    for (int rp = 0; rp < 4; rp++) utt_sp_record_v_snapshot(sl, rp);
                    sl->mode = UTT_SP_SLOT_TREE;
                    sl->tree.state = UTT_TREE_DONE;
                    utt_sp_advance_slot(sp, sl);
                }
            }
            continue;
        }

        if (vi[i] < 0 && pi[i] < 0) continue;
        const float *vp = (vi[i] >= 0) ? (in_v_rel + (size_t)vi[i] * 4) : NULL;
        const float *pp = (pi[i] >= 0) ? (in_p_probs + (size_t)pi[i] * 52) : NULL;
        utt_tree_apply(&sl->tree, vp, pp);

        if (sl->tree.state == UTT_TREE_DONE) {
            uint64_t lm = utt_legal_mask(&sl->game);
            int mv = sl->tree.best_move;
            if (mv < 0 || !((lm >> mv) & 1ULL)) mv = __builtin_ctzll(lm);

            if (sl->has_saved_p && sp->p_total < sp->max_p_rows) {
                int pt = sp->p_total++;
                memcpy(sp->out_pc + (size_t)pt * 52 * UTT_PC_DIM, sl->cur_pc, 52 * UTT_PC_DIM * sizeof(float));
                memcpy(sp->out_ps + (size_t)pt * 4  * UTT_PS_DIM, sl->cur_ps, 4  * UTT_PS_DIM * sizeof(float));
                memcpy(sp->out_pg + (size_t)pt * UTT_PG_DIM,      sl->cur_pg, UTT_PG_DIM * sizeof(float));
                memcpy(sp->out_pm + (size_t)pt * 52,              sl->cur_pm, 52 * sizeof(uint8_t));
                memcpy(sp->out_ppi + (size_t)pt * 52,             sl->tree.root_pi, 52 * sizeof(float));

                /* Stochastic play on early tricks (0..3) for self-play opening diversity */
                if (sl->game.trick_index <= 3) {
                    double u = ((double)(utt_rng_next(&sl->rng) >> 11)) * (1.0 / 9007199254740992.0);
                    double acc = 0.0;
                    for (int c = 0; c < 52; c++) {
                        if ((lm >> c) & 1ULL) {
                            acc += (double)sl->tree.root_pi[c];
                            if (u <= acc) { mv = c; break; }
                        }
                    }
                }
            }
            sl->has_saved_p = 0;
            utt_step_one(&sl->game, mv);
            if (!sl->game.done && (sl->game.ply & 1) == 0) {
                utt_sp_record_v_snapshot(sl, (int)sl->game.current_player);
            }
            utt_sp_advance_slot(sp, sl);
        }
    }
    if (use_heap) { free(vi); free(pi); }
}

void c_utt_sp_get_counts(void *handle, int32_t *out_completed, int32_t *out_v_total, int32_t *out_p_total) {
    UTTSelfPlayPool *sp = (UTTSelfPlayPool *)handle;
    *out_completed = (int32_t)sp->completed_hands;
    *out_v_total = (int32_t)sp->v_total;
    *out_p_total = (int32_t)sp->p_total;
}

/* Encode all C(13, k_pass) x num_worlds post-pass states for 1-shot batched GPU pass planning! */
int c_utt_encode_pass_batch(
    const UTTObs *obs,
    int num_worlds,
    uint64_t seed,
    float *out_vc,           /* (num_worlds * max_combos) x 52 x UTT_VC_DIM */
    float *out_vs,           /* (num_worlds * max_combos) x 4  x UTT_VS_DIM */
    float *out_vg,           /* (num_worlds * max_combos) x UTT_VG_DIM      */
    int32_t *out_combo_cards /* max_combos x 3 */
) {
    int k_pass = (int)obs->rules.pass_count;
    if (k_pass != 2 && k_pass != 3) return 0;

    int cards[13], n_cards = 0;
    uint64_t hm = obs->my_hand;
    while (hm) {
        int c = __builtin_ctzll(hm); hm &= (hm - 1ULL);
        if (n_cards < 13) cards[n_cards++] = c;
    }
    if (n_cards != 13) return 0;

    int me = (int)obs->player;
    uint8_t pd = obs->rules.pass_direction;
    int target = utt_pass_target_seat(me, pd);

    uint64_t rem_mask = UTT_FULL_DECK & ~obs->my_hand;
    int rem_cards[39], n_rem = 0;
    while (rem_mask) {
        int c = __builtin_ctzll(rem_mask); rem_mask &= (rem_mask - 1ULL);
        rem_cards[n_rem++] = c;
    }
    if (n_rem != 39) return 0;

    uint64_t combo_masks[286];
    int nc = 0;
    if (k_pass == 2) {
        for (int i = 0; i < 12; i++) {
            for (int j = i + 1; j < 13; j++) {
                combo_masks[nc] = (1ULL << cards[i]) | (1ULL << cards[j]);
                out_combo_cards[nc * 3 + 0] = cards[i];
                out_combo_cards[nc * 3 + 1] = cards[j];
                out_combo_cards[nc * 3 + 2] = -1;
                nc++;
            }
        }
    } else {
        for (int i = 0; i < 11; i++) {
            for (int j = i + 1; j < 12; j++) {
                for (int k = j + 1; k < 13; k++) {
                    combo_masks[nc] = (1ULL << cards[i]) | (1ULL << cards[j]) | (1ULL << cards[k]);
                    out_combo_cards[nc * 3 + 0] = cards[i];
                    out_combo_cards[nc * 3 + 1] = cards[j];
                    out_combo_cards[nc * 3 + 2] = cards[k];
                    nc++;
                }
            }
        }
    }

    UTTRng r;
    utt_rng_seed(&r, seed);
    if (num_worlds < 1) num_worlds = 1;

    size_t row = 0;
    for (int w = 0; w < num_worlds; w++) {
        for (int i = 38; i > 0; i--) {
            int j = (int)utt_rng_bound(&r, (uint32_t)(i + 1));
            int tmp = rem_cards[i]; rem_cards[i] = rem_cards[j]; rem_cards[j] = tmp;
        }
        uint64_t opp_hands[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
        int idx = 0;
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            uint64_t h = 0ULL;
            for (int k = 0; k < 13; k++) h |= (1ULL << rem_cards[idx++]);
            opp_hands[p] = h;
        }
        uint64_t opp_pass[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            opp_pass[p] = utt_random_pass_mask(opp_hands[p], k_pass, &r);
        }
        uint64_t base_hands[4];
        base_hands[me] = obs->my_hand;
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            base_hands[p] = opp_hands[p] & ~opp_pass[p];
        }
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            base_hands[utt_pass_target_seat(p, pd)] |= opp_pass[p];
        }

        UTTState sim;
        memset(&sim, 0, sizeof(UTTState));
        sim.rules = obs->rules;
        utt_finalize_rules(&sim.rules);
        sim.starter = obs->starter;
        sim.moon_shooter = -1;

        for (int ci = 0; ci < nc; ci++) {
            uint64_t pm = combo_masks[ci];
            for (int p = 0; p < 4; p++) sim.hands[p] = base_hands[p];
            sim.hands[me] &= ~pm;
            sim.hands[target] |= pm;
            int st = utt_find_starter(&sim);
            sim.current_player = (uint8_t)st;
            sim.trick_leader = (uint8_t)st;

            utt_encode_v_one(
                &sim, me,
                out_vc + row * 52 * UTT_VC_DIM,
                out_vs + row * 4  * UTT_VS_DIM,
                out_vg + row * UTT_VG_DIM
            );
            row++;
        }
    }
    return nc;
}
