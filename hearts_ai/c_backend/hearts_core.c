/*
 * High-performance bitboard Hearts engine, vectorized feature encoder,
 * constraint-aware determinizer, FlatMC, and Single-Observer IS-MCTS.
 *
 * Designed around the generic compiled-backend pattern (contiguous EnvState
 * structs + batch step/encode/mask + arena-allocated MCTS), zero heap churn
 * in hot loops, compiled with `clang -O3 -mcpu=native -shared -fPIC`.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define NUM_PLAYERS 4
#define NUM_SUITS 4
#define NUM_CARDS 52
#define HAND_SIZE 13
#define MAX_HAND_POINTS 26
#define TWO_OF_CLUBS 0
#define QUEEN_OF_SPADES 36

#define NUM_STATE_FEATURES 179
#define NUM_CRITIC_FEATURES 335
#define NUM_RICH_STATE_FEATURES 439
#define NUM_RICH_CRITIC_FEATURES 595
#define NUM_PASS_STATE_FEATURES 289
#define NUM_VPASS_FEATURES 108

static const uint64_t SUIT_MASK[4] = {
    0x1FFFULL,
    0x1FFFULL << 13,
    0x1FFFULL << 26,
    0x1FFFULL << 39,
};
static const uint64_t PENALTY_MASK = (0x1FFFULL << 39) | (1ULL << QUEEN_OF_SPADES);
static const uint64_t FULL_DECK_MASK = (1ULL << 52) - 1ULL;

/* Contiguous ground-truth state struct (fits in ~200 bytes -> L1 cache friendly). */
typedef struct {
    uint64_t hands[4];
    uint64_t played;
    uint64_t completed_by[4];
    uint64_t pending_pass[4];   /* cards picked so far during phase == 1 (pass) */
    uint64_t passed_cards[4];   /* 3 cards each seat passed away (persists during play) */
    uint64_t received_cards[4]; /* 3 cards each seat received (persists during play) */
    uint8_t trick_players[4];
    uint8_t trick_cards[4];
    uint8_t scores[4];
    uint8_t voids[4];        /* bit s (0..3) = player is void in suit s */
    uint8_t current_player;
    uint8_t trick_leader;
    uint8_t trick_index;
    uint8_t trick_len;
    uint8_t hearts_broken;
    uint8_t done;
    int8_t moon_shooter;
    uint8_t ply;
    uint8_t phase;           /* 0 = play, 1 = pass */
    uint8_t pass_direction;  /* 0 = hold, 1 = left, 2 = across, 3 = right */
    uint8_t hist_player[52];
    uint8_t hist_card[52];
} EnvState;

/* Lightweight observation snapshot passed from Python for single-move search. */
typedef struct {
    uint64_t my_hand;
    uint64_t played;
    uint64_t completed_by[4];
    uint64_t pinned_mask;     /* unplayed cards I passed away (guaranteed in pinned_seat's hand) */
    uint64_t pending_pass;    /* cards I already selected during phase == pass (0..2 bits) */
    uint8_t hand_sizes[4];
    uint8_t trick_players[4];
    uint8_t trick_cards[4];
    uint8_t scores[4];
    uint8_t voids[4];
    uint8_t player;
    uint8_t trick_leader;
    uint8_t trick_index;
    uint8_t trick_len;
    uint8_t hearts_broken;
    int8_t pinned_seat;       /* 0..3 when pinned_mask != 0, else -1 */
    uint8_t phase;            /* 0 = play, 1 = pass */
    uint8_t pass_direction;   /* 0 = hold, 1 = left, 2 = across, 3 = right */
    uint16_t match_scores[4]; /* current 100-pt match scores for all 4 seats */
    uint16_t match_target;    /* match target (e.g. 100), or 0 for single-hand mode */
} ObsInput;

/* ---- Fast xoshiro256** PRNG ---- */
typedef struct {
    uint64_t s[4];
} Rng;

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(Rng *r, uint64_t seed) {
    uint64_t x = seed + 0x123456789abcdef0ULL;
    r->s[0] = splitmix64(&x);
    r->s[1] = splitmix64(&x);
    r->s[2] = splitmix64(&x);
    r->s[3] = splitmix64(&x);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next(Rng *r) {
    uint64_t *s = r->s;
    uint64_t res = rotl64(s[1] * 5ULL, 7) * 9ULL;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return res;
}

static inline uint32_t rng_bound(Rng *r, uint32_t n) {
    /* Fast Lemire multiply-high unbiased bounded integer in [0, n). */
    return (uint32_t)(((__uint128_t)(uint32_t)rng_next(r) * (__uint128_t)n) >> 32);
}

/* Pick the k-th set bit (0-indexed) in a non-zero 64-bit mask. */
static inline int pick_kth_bit(uint64_t mask, int k) {
    while (k-- > 0) {
        mask &= (mask - 1ULL);
    }
    return __builtin_ctzll(mask);
}

/* ---- Core Bitboard Rules ---- */

static inline uint64_t legal_mask_u64(const EnvState *s) {
    if (s->done) return 0ULL;
    uint64_t hand = s->hands[s->current_player];
    if (!hand) return 0ULL;

    if (s->phase == 1) {
        return hand & ~s->pending_pass[s->current_player];
    }

    if (s->trick_len == 0) {
        if (s->trick_index == 0) {
            return 1ULL << TWO_OF_CLUBS;
        }
        if (!s->hearts_broken) {
            uint64_t non_h = hand & ~SUIT_MASK[3];
            if (non_h) return non_h;
        }
        return hand;
    }

    int led_suit = s->trick_cards[0] / 13;
    uint64_t same = hand & SUIT_MASK[led_suit];
    if (same) return same;

    if (s->trick_index == 0) {
        uint64_t non_pts = hand & ~PENALTY_MASK;
        if (non_pts) return non_pts;
    }
    return hand;
}

static inline void env_finish_pass_swap(EnvState *s) {
    int d = (int)s->pass_direction;
    uint64_t new_hands[4];
    for (int p = 0; p < 4; p++) {
        int dest = (p + d) & 3;
        s->passed_cards[p] = s->pending_pass[p];
        s->received_cards[dest] = s->pending_pass[p];
    }
    int starter = 0;
    for (int p = 0; p < 4; p++) {
        new_hands[p] = (s->hands[p] & ~s->passed_cards[p]) | s->received_cards[p];
        s->pending_pass[p] = 0ULL;
        if (new_hands[p] & (1ULL << TWO_OF_CLUBS)) starter = p;
    }
    for (int p = 0; p < 4; p++) s->hands[p] = new_hands[p];
    s->phase = 0;
    s->current_player = (uint8_t)starter;
    s->trick_leader = (uint8_t)starter;
}

static inline void env_step_one(EnvState *s, int action) {
    int p = s->current_player;
    uint64_t bit = 1ULL << action;

    if (s->phase == 1) {
        s->pending_pass[p] |= bit;
        if (__builtin_popcountll(s->pending_pass[p]) < 3) {
            return;
        }
        if (p < 3) {
            s->current_player = (uint8_t)(p + 1);
            return;
        }
        env_finish_pass_swap(s);
        return;
    }

    int suit = action / 13;

    if (s->trick_len > 0) {
        int led_suit = s->trick_cards[0] / 13;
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

    if (suit == 3) {
        s->hearts_broken = 1;
    }

    if (s->trick_len < 4) {
        s->current_player = (uint8_t)((p + 1) & 3);
        return;
    }

    /* Complete trick */
    int led_suit = s->trick_cards[0] / 13;
    int winner = s->trick_players[0];
    int best_rank = s->trick_cards[0] % 13;
    int pts = 0;
    for (int i = 0; i < 4; i++) {
        int c = s->trick_cards[i];
        int cp = s->trick_players[i];
        s->completed_by[cp] |= (1ULL << c);
        if (c >= 39) {
            pts += 1;
        } else if (c == QUEEN_OF_SPADES) {
            pts += 13;
        }
        if ((c / 13) == led_suit) {
            int r = c % 13;
            if (r > best_rank) {
                best_rank = r;
                winner = cp;
            }
        }
    }

    s->scores[winner] = (uint8_t)(s->scores[winner] + pts);
    s->trick_len = 0;
    s->trick_index++;
    s->trick_leader = (uint8_t)winner;
    s->current_player = (uint8_t)winner;

    if (s->trick_index == HAND_SIZE) {
        s->done = 1;
        for (int i = 0; i < 4; i++) {
            if (s->scores[i] == MAX_HAND_POINTS) {
                s->moon_shooter = (int8_t)i;
                for (int j = 0; j < 4; j++) {
                    s->scores[j] = (j == i) ? 0 : MAX_HAND_POINTS;
                }
                break;
            }
        }
    }
}

static inline void env_reset_one(EnvState *s, Rng *r) {
    memset(s, 0, sizeof(EnvState));
    s->moon_shooter = -1;

    uint8_t deck[52];
    for (int i = 0; i < 52; i++) deck[i] = (uint8_t)i;
    for (int i = 51; i > 0; i--) {
        uint32_t j = rng_bound(r, (uint32_t)(i + 1));
        uint8_t tmp = deck[i];
        deck[i] = deck[j];
        deck[j] = tmp;
    }

    int starter = 0;
    for (int p = 0; p < 4; p++) {
        uint64_t h = 0ULL;
        for (int k = 0; k < 13; k++) {
            uint8_t c = deck[p * 13 + k];
            h |= (1ULL << c);
            if (c == TWO_OF_CLUBS) starter = p;
        }
        s->hands[p] = h;
    }
    s->current_player = (uint8_t)starter;
    s->trick_leader = (uint8_t)starter;
}

/* ---- Feature Encoders (Bit-exact match with hearts_ai/features.py) ---- */

static inline void write_bitmask_f32(uint64_t mask, float *dst) {
    while (mask) {
        int bit = __builtin_ctzll(mask);
        dst[bit] = 1.0f;
        mask &= (mask - 1ULL);
    }
}

static inline void encode_basic_one(const EnvState *s, int player, float *out) {
    memset(out, 0, NUM_STATE_FEATURES * sizeof(float));
    write_bitmask_f32(s->hands[player], out);
    write_bitmask_f32(s->played, out + 52);

    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            out[104 + s->trick_cards[i]] = 1.0f;
        }
        out[156 + (s->trick_cards[0] / 13)] = 1.0f;
    }

    const double inv12 = 1.0 / 12.0;
    const double inv3 = 1.0 / 3.0;
    const double inv26 = 1.0 / 26.0;
    out[160] = (float)((double)s->trick_index * inv12);
    out[161] = (float)((double)s->trick_len * inv3);
    if (s->hearts_broken) out[162] = 1.0f;

    int s1 = (player + 1) & 3;
    int s2 = (player + 2) & 3;
    int s3 = (player + 3) & 3;
    out[163] = (float)((double)s->scores[player] * inv26);
    out[164] = (float)((double)s->scores[s1] * inv26);
    out[165] = (float)((double)s->scores[s2] * inv26);
    out[166] = (float)((double)s->scores[s3] * inv26);

    uint8_t v1 = s->voids[s1], v2 = s->voids[s2], v3 = s->voids[s3];
    for (int su = 0; su < 4; su++) {
        uint8_t b = (uint8_t)(1u << su);
        if (v1 & b) out[167 + su] = 1.0f;
        if (v2 & b) out[171 + su] = 1.0f;
        if (v3 & b) out[175 + su] = 1.0f;
    }
}

static inline void encode_pass_one(const EnvState *s, int player, float *out) {
    encode_basic_one(s, player, out);
    memset(out + NUM_STATE_FEATURES, 0, (NUM_PASS_STATE_FEATURES - NUM_STATE_FEATURES) * sizeof(float));
    uint64_t pmask = (s->phase == 1) ? s->pending_pass[player] : s->passed_cards[player];
    write_bitmask_f32(pmask, out + 179);
    write_bitmask_f32(s->received_cards[player], out + 231);
    if (s->pass_direction < 4) {
        out[283 + s->pass_direction] = 1.0f;
    }
    if (s->phase == 1) {
        out[287] = 1.0f;
        out[288] = (float)((double)__builtin_popcountll(s->pending_pass[player]) / 3.0);
    }
}

static inline void encode_vpass_one(uint64_t kept_10, uint64_t passed_3, int pass_dir, float *out) {
    memset(out, 0, NUM_VPASS_FEATURES * sizeof(float));
    write_bitmask_f32(kept_10, out);
    write_bitmask_f32(passed_3, out + 52);
    if (pass_dir >= 0 && pass_dir < 4) {
        out[104 + pass_dir] = 1.0f;
    }
}

static inline void encode_critic_one(const EnvState *s, int player, float *out, const float *actor_vec) {
    if (actor_vec != NULL) {
        memcpy(out, actor_vec, NUM_STATE_FEATURES * sizeof(float));
        memset(out + NUM_STATE_FEATURES, 0, (NUM_CRITIC_FEATURES - NUM_STATE_FEATURES) * sizeof(float));
    } else {
        encode_basic_one(s, player, out);
        memset(out + NUM_STATE_FEATURES, 0, (NUM_CRITIC_FEATURES - NUM_STATE_FEATURES) * sizeof(float));
    }
    for (int opp = 0; opp < 3; opp++) {
        int seat = (player + opp + 1) & 3;
        write_bitmask_f32(s->hands[seat], out + NUM_STATE_FEATURES + opp * NUM_CARDS);
    }
}

static inline void encode_rich_one(const EnvState *s, int player, float *out) {
    memset(out, 0, NUM_RICH_STATE_FEATURES * sizeof(float));
    write_bitmask_f32(s->hands[player], out);

    for (int i = 0; i < s->trick_len; i++) {
        int offset = ((int)s->trick_players[i] - player) & 3;
        if (offset != 0) {
            out[offset * NUM_CARDS + s->trick_cards[i]] = 1.0f;
        }
    }

    for (int off = 0; off < 4; off++) {
        int seat = (player + off) & 3;
        write_bitmask_f32(s->completed_by[seat], out + (4 + off) * NUM_CARDS);
    }

    const int s_base = 8 * NUM_CARDS; /* 416 */
    if (s->trick_len > 0) {
        out[s_base + (s->trick_cards[0] / 13)] = 1.0f;
    }
    const double inv12 = 1.0 / 12.0;
    const double inv3 = 1.0 / 3.0;
    const double inv26 = 1.0 / 26.0;
    out[s_base + 4] = (float)((double)s->trick_index * inv12);
    out[s_base + 5] = (float)((double)s->trick_len * inv3);
    if (s->hearts_broken) out[s_base + 6] = 1.0f;

    int s1 = (player + 1) & 3;
    int s2 = (player + 2) & 3;
    int s3 = (player + 3) & 3;
    out[s_base + 7] = (float)((double)s->scores[player] * inv26);
    out[s_base + 8] = (float)((double)s->scores[s1] * inv26);
    out[s_base + 9] = (float)((double)s->scores[s2] * inv26);
    out[s_base + 10] = (float)((double)s->scores[s3] * inv26);

    uint8_t v1 = s->voids[s1], v2 = s->voids[s2], v3 = s->voids[s3];
    for (int su = 0; su < 4; su++) {
        uint8_t b = (uint8_t)(1u << su);
        if (v1 & b) out[s_base + 11 + su] = 1.0f;
        if (v2 & b) out[s_base + 15 + su] = 1.0f;
        if (v3 & b) out[s_base + 19 + su] = 1.0f;
    }
}

static inline void encode_rich_critic_one(const EnvState *s, int player, float *out, const float *rich_vec) {
    float tmp[NUM_RICH_STATE_FEATURES];
    const float *rv = rich_vec;
    if (rv == NULL) {
        encode_rich_one(s, player, tmp);
        rv = tmp;
    }
    const int card_end = 8 * NUM_CARDS;         /* 416 */
    const int critic_card_end = 11 * NUM_CARDS; /* 572 */
    memcpy(out, rv, card_end * sizeof(float));
    memset(out + card_end, 0, (critic_card_end - card_end) * sizeof(float));
    for (int opp = 0; opp < 3; opp++) {
        int seat = (player + opp + 1) & 3;
        write_bitmask_f32(s->hands[seat], out + card_end + opp * NUM_CARDS);
    }
    memcpy(out + critic_card_end, rv + card_end, 23 * sizeof(float));
}

/* ---- Constraint-Aware Fast Determinizer in C ---- */

typedef struct {
    uint8_t cards[52];
    int n_cards;
    int others[3];
    int needed[3];
    uint64_t pinned_for_other[3];
    uint8_t void_bits[3];
    uint64_t forbidden_mask[3];
    int any_void;
} DetSpec;

static void build_det_spec(const ObsInput *obs, DetSpec *spec) {
    uint64_t pinned = (obs->phase == 0 && obs->pinned_seat >= 0 && obs->pinned_seat < 4)
        ? (obs->pinned_mask & ~(obs->my_hand | obs->played))
        : 0ULL;
    uint64_t known = obs->my_hand | obs->played | pinned;
    uint64_t unseen_mask = FULL_DECK_MASK & ~known;
    int n = 0;
    while (unseen_mask) {
        int c = __builtin_ctzll(unseen_mask);
        spec->cards[n++] = (uint8_t)c;
        unseen_mask &= (unseen_mask - 1ULL);
    }
    spec->n_cards = n;

    int k = 0;
    spec->any_void = 0;
    for (int p = 0; p < 4; p++) {
        if (p == obs->player) continue;
        spec->others[k] = p;
        uint64_t p_pin = (p == obs->pinned_seat) ? pinned : 0ULL;
        spec->pinned_for_other[k] = p_pin;
        spec->needed[k] = (int)obs->hand_sizes[p] - __builtin_popcountll(p_pin);
        spec->void_bits[k] = obs->voids[p];
        uint64_t fmask = 0ULL;
        for (int su = 0; su < 4; su++) {
            if (obs->voids[p] & (1u << su)) {
                fmask |= SUIT_MASK[su];
                spec->any_void = 1;
            }
        }
        spec->forbidden_mask[k] = fmask;
        k++;
    }
}

static int backtrack_assign(
    const uint8_t *ordered,
    int idx,
    int n_cards,
    int rem[3],
    const uint8_t void_bits[3],
    uint64_t out_hands[3],
    Rng *r
) {
    if (idx == n_cards) return 1;
    uint8_t c = ordered[idx];
    uint8_t suit_bit = (uint8_t)(1u << (c / 13));

    int cand[3];
    int nc = 0;
    for (int k = 0; k < 3; k++) {
        if (rem[k] > 0 && !(void_bits[k] & suit_bit)) {
            cand[nc++] = k;
        }
    }
    if (nc == 0) return 0;

    /* Randomize candidate order (at most 3 items) */
    for (int i = nc - 1; i > 0; i--) {
        uint32_t j = rng_bound(r, (uint32_t)(i + 1));
        int tmp = cand[i];
        cand[i] = cand[j];
        cand[j] = tmp;
    }

    uint64_t bit = 1ULL << c;
    for (int i = 0; i < nc; i++) {
        int k = cand[i];
        rem[k]--;
        out_hands[k] |= bit;
        if (backtrack_assign(ordered, idx + 1, n_cards, rem, void_bits, out_hands, r)) {
            return 1;
        }
        out_hands[k] &= ~bit;
        rem[k]++;
    }
    return 0;
}

static int determinize_one(const ObsInput *obs, const DetSpec *spec, EnvState *out, Rng *r) {
    memset(out, 0, sizeof(EnvState));
    out->moon_shooter = -1;
    out->hands[obs->player] = obs->my_hand;
    out->played = obs->played;
    for (int p = 0; p < 4; p++) {
        out->completed_by[p] = obs->completed_by[p];
        out->scores[p] = obs->scores[p];
        out->voids[p] = obs->voids[p];
    }
    for (int i = 0; i < obs->trick_len; i++) {
        out->trick_players[i] = obs->trick_players[i];
        out->trick_cards[i] = obs->trick_cards[i];
    }
    out->current_player = obs->player;
    out->trick_leader = obs->trick_leader;
    out->trick_index = obs->trick_index;
    out->trick_len = obs->trick_len;
    out->hearts_broken = obs->hearts_broken;
    out->done = (obs->trick_index == HAND_SIZE) ? 1 : 0;

    int n = spec->n_cards;
    if (n == 0) {
        for (int k = 0; k < 3; k++) {
            out->hands[spec->others[k]] = spec->pinned_for_other[k];
        }
        return 1;
    }

    uint8_t pool[52];
    memcpy(pool, spec->cards, (size_t)n);
    int n0 = spec->needed[0];
    int cut2 = n0 + spec->needed[1];

    int max_tries = spec->any_void ? 32 : 1;
    for (int attempt = 0; attempt < max_tries; attempt++) {
        for (int i = n - 1; i > 0; i--) {
            uint32_t j = rng_bound(r, (uint32_t)(i + 1));
            uint8_t tmp = pool[i];
            pool[i] = pool[j];
            pool[j] = tmp;
        }
        uint64_t h0 = 0ULL, h1 = 0ULL, h2 = 0ULL;
        for (int i = 0; i < n0; i++) h0 |= (1ULL << pool[i]);
        if (h0 & spec->forbidden_mask[0]) continue;
        for (int i = n0; i < cut2; i++) h1 |= (1ULL << pool[i]);
        if (h1 & spec->forbidden_mask[1]) continue;
        for (int i = cut2; i < n; i++) h2 |= (1ULL << pool[i]);
        if (h2 & spec->forbidden_mask[2]) continue;

        out->hands[spec->others[0]] = h0 | spec->pinned_for_other[0];
        out->hands[spec->others[1]] = h1 | spec->pinned_for_other[1];
        out->hands[spec->others[2]] = h2 | spec->pinned_for_other[2];
        return 1;
    }

    /* MRV backtracking fallback (most constrained cards first, random tie-break) */
    uint8_t ordered[52];
    int bucket_start = 0;
    for (int deg = 1; deg <= 3; deg++) {
        int start = bucket_start;
        for (int i = 0; i < n; i++) {
            uint8_t c = spec->cards[i];
            uint8_t sb = (uint8_t)(1u << (c / 13));
            int cnt = 0;
            for (int k = 0; k < 3; k++) {
                if (spec->needed[k] > 0 && !(spec->void_bits[k] & sb)) cnt++;
            }
            if (cnt == deg) ordered[bucket_start++] = c;
        }
        /* Shuffle within same degree */
        for (int i = bucket_start - 1; i > start; i--) {
            uint32_t j = (uint32_t)start + rng_bound(r, (uint32_t)(i - start + 1));
            uint8_t tmp = ordered[i];
            ordered[i] = ordered[j];
            ordered[j] = tmp;
        }
    }

    int rem[3] = {spec->needed[0], spec->needed[1], spec->needed[2]};
    uint64_t h_out[3] = {0ULL, 0ULL, 0ULL};
    if (!backtrack_assign(ordered, 0, n, rem, spec->void_bits, h_out, r)) {
        return 0;
    }
    out->hands[spec->others[0]] = h_out[0] | spec->pinned_for_other[0];
    out->hands[spec->others[1]] = h_out[1] | spec->pinned_for_other[1];
    out->hands[spec->others[2]] = h_out[2] | spec->pinned_for_other[2];
    return 1;
}

/* ---- Exported Vectorized Batch C API ---- */

int hearts_env_sizeof(void) {
    return (int)sizeof(EnvState);
}

void vec_reset(EnvState *envs, int n, uint64_t seed) {
    Rng r;
    rng_seed(&r, seed);
    for (int i = 0; i < n; i++) {
        env_reset_one(&envs[i], &r);
    }
}

void vec_reset_from_hands(EnvState *envs, const uint64_t *hands_flat, int n) {
    for (int i = 0; i < n; i++) {
        EnvState *s = &envs[i];
        memset(s, 0, sizeof(EnvState));
        s->moon_shooter = -1;
        int starter = 0;
        for (int p = 0; p < 4; p++) {
            uint64_t h = hands_flat[i * 4 + p];
            s->hands[p] = h;
            if (h & (1ULL << TWO_OF_CLUBS)) starter = p;
        }
        s->current_player = (uint8_t)starter;
        s->trick_leader = (uint8_t)starter;
    }
}

void vec_reset_passing(EnvState *envs, const int32_t *pass_dirs, int n, uint64_t seed) {
    Rng r;
    rng_seed(&r, seed);
    for (int i = 0; i < n; i++) {
        env_reset_one(&envs[i], &r);
        int pd = (pass_dirs != NULL) ? (pass_dirs[i] & 3) : (i & 3);
        envs[i].pass_direction = (uint8_t)pd;
        if (pd != 0) {
            envs[i].phase = 1;
            envs[i].current_player = 0;
            envs[i].trick_leader = 0;
        }
    }
}

void vec_reset_from_hands_passing(
    EnvState *envs,
    const uint64_t *hands_flat,
    const int32_t *pass_dirs,
    int n
) {
    vec_reset_from_hands(envs, hands_flat, n);
    for (int i = 0; i < n; i++) {
        int pd = (pass_dirs != NULL) ? (pass_dirs[i] & 3) : (i & 3);
        envs[i].pass_direction = (uint8_t)pd;
        if (pd != 0) {
            envs[i].phase = 1;
            envs[i].current_player = 0;
            envs[i].trick_leader = 0;
        }
    }
}

void vec_apply_pass_masks(EnvState *envs, const uint64_t *pass_masks_flat, int n) {
    for (int i = 0; i < n; i++) {
        EnvState *s = &envs[i];
        if (s->phase == 1) {
            for (int p = 0; p < 4; p++) {
                s->pending_pass[p] = pass_masks_flat[i * 4 + p];
            }
            env_finish_pass_swap(s);
        }
    }
}

void vec_get_hands_and_pass_meta(
    const EnvState *envs,
    int n,
    uint64_t *out_hands,
    uint8_t *out_phase,
    uint8_t *out_pass_dir
) {
    for (int i = 0; i < n; i++) {
        const EnvState *s = &envs[i];
        if (out_hands) {
            for (int p = 0; p < 4; p++) out_hands[i * 4 + p] = s->hands[p];
        }
        if (out_phase) out_phase[i] = s->phase;
        if (out_pass_dir) out_pass_dir[i] = s->pass_direction;
    }
}

void vec_step(EnvState *envs, const int32_t *actions, int n) {
    for (int i = 0; i < n; i++) {
        if (!envs[i].done) {
            env_step_one(&envs[i], actions[i]);
        }
    }
}

void vec_step_indexed(EnvState *envs, const int32_t *indices, const int32_t *actions, int k) {
    for (int i = 0; i < k; i++) {
        EnvState *s = &envs[indices[i]];
        if (!s->done) {
            env_step_one(s, actions[i]);
        }
    }
}

/*
 * Batch-encode features + legal masks in ONE C call.
 * feature_mode: 0 = basic (179 / 335), 1 = rich (439 / 595).
 * If indices != NULL, encodes envs[indices[0..k-1]]; else envs[0..k-1].
 * Any of out_obs, out_cobs, out_mask, out_legal_counts, out_players may be NULL.
 */
void vec_encode_and_mask(
    const EnvState *envs,
    const int32_t *indices,
    int k,
    int feature_mode,
    float *out_obs,
    float *out_cobs,
    uint8_t *out_mask,
    int32_t *out_legal_counts,
    int32_t *out_first_legal,
    int32_t *out_players
) {
    const int obs_dim = (feature_mode == 2)
        ? NUM_PASS_STATE_FEATURES
        : ((feature_mode == 1) ? NUM_RICH_STATE_FEATURES : NUM_STATE_FEATURES);
    const int cobs_dim = (feature_mode == 1) ? NUM_RICH_CRITIC_FEATURES : NUM_CRITIC_FEATURES;

    for (int i = 0; i < k; i++) {
        const EnvState *s = indices ? &envs[indices[i]] : &envs[i];
        int p = s->current_player;
        if (out_players) out_players[i] = p;

        float *obs_row = out_obs ? (out_obs + (size_t)i * obs_dim) : NULL;
        if (obs_row) {
            if (feature_mode == 2) {
                encode_pass_one(s, p, obs_row);
            } else if (feature_mode == 1) {
                encode_rich_one(s, p, obs_row);
            } else {
                encode_basic_one(s, p, obs_row);
            }
        }
        if (out_cobs) {
            float *cobs_row = out_cobs + (size_t)i * cobs_dim;
            if (feature_mode == 1) {
                encode_rich_critic_one(s, p, cobs_row, obs_row);
            } else {
                encode_critic_one(s, p, cobs_row, obs_row);
            }
        }
        if (out_mask || out_legal_counts || out_first_legal) {
            uint64_t lm = legal_mask_u64(s);
            if (out_legal_counts) out_legal_counts[i] = __builtin_popcountll(lm);
            if (out_first_legal) out_first_legal[i] = lm ? __builtin_ctzll(lm) : -1;
            if (out_mask) {
                uint8_t *mrow = out_mask + (size_t)i * NUM_CARDS;
                memset(mrow, 0, NUM_CARDS);
                while (lm) {
                    int c = __builtin_ctzll(lm);
                    mrow[c] = 1;
                    lm &= (lm - 1ULL);
                }
            }
        }
    }
}

/* Encode all 4 seats of each env in `indices` (for batched multi-player Critic evaluation). */
void vec_encode_all_seats(
    const EnvState *envs,
    const int32_t *indices,
    int k,
    int feature_mode,
    int asymmetric,
    float *out_buf
) {
    const int dim = asymmetric
        ? ((feature_mode == 1) ? NUM_RICH_CRITIC_FEATURES : NUM_CRITIC_FEATURES)
        : ((feature_mode == 1) ? NUM_RICH_STATE_FEATURES : NUM_STATE_FEATURES);

    size_t row = 0;
    for (int i = 0; i < k; i++) {
        const EnvState *s = indices ? &envs[indices[i]] : &envs[i];
        for (int p = 0; p < 4; p++) {
            float *dst = out_buf + row * (size_t)dim;
            if (asymmetric) {
                if (feature_mode == 1) encode_rich_critic_one(s, p, dst, NULL);
                else encode_critic_one(s, p, dst, NULL);
            } else {
                if (feature_mode == 1) encode_rich_one(s, p, dst);
                else encode_basic_one(s, p, dst);
            }
            row++;
        }
    }
}

void vec_get_scores_and_meta(
    const EnvState *envs,
    int n,
    int32_t *out_scores,
    int32_t *out_players,
    uint8_t *out_done,
    int8_t *out_moons
) {
    for (int i = 0; i < n; i++) {
        const EnvState *s = &envs[i];
        if (out_scores) {
            out_scores[i * 4 + 0] = s->scores[0];
            out_scores[i * 4 + 1] = s->scores[1];
            out_scores[i * 4 + 2] = s->scores[2];
            out_scores[i * 4 + 3] = s->scores[3];
        }
        if (out_players) out_players[i] = s->current_player;
        if (out_done) out_done[i] = s->done;
        if (out_moons) out_moons[i] = s->moon_shooter;
    }
}

/* Batch determinize into contiguous EnvState array (used by C-backed neural search). */
int c_determinize_batch(const ObsInput *obs, EnvState *out_envs, int count, uint64_t seed) {
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);
    for (int i = 0; i < count; i++) {
        if (!determinize_one(obs, &spec, &out_envs[i], &r)) {
            return 0;
        }
    }
    return 1;
}

/* Pure-C benchmark: reset + play `n_hands` complete hands picking first legal card. */
uint64_t c_benchmark_playouts(int n_hands, uint64_t seed) {
    Rng r;
    rng_seed(&r, seed);
    EnvState s;
    uint64_t checksum = 0;
    for (int h = 0; h < n_hands; h++) {
        env_reset_one(&s, &r);
        while (!s.done) {
            uint64_t lm = legal_mask_u64(&s);
            int mv = __builtin_ctzll(lm);
            env_step_one(&s, mv);
        }
        checksum += s.scores[0];
    }
    return checksum;
}

/* ---- Pure-C FlatMC (Zero-Heuristic Paired Random Rollouts) ---- */

int c_flatmc_act(const ObsInput *obs, int num_determinizations, uint64_t seed) {
    EnvState probe;
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    if (!determinize_one(obs, &spec, &probe, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&probe);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int legal_cards[13];
    uint64_t tmp = root_legal;
    for (int i = 0; i < n_legal; i++) {
        legal_cards[i] = __builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
    }

    int totals[13];
    memset(totals, 0, sizeof(totals));
    int me = obs->player;

    /* Reset seed so first world uses fresh sample cleanly */
    rng_seed(&r, seed);
    EnvState world, sim;
    for (int k = 0; k < num_determinizations; k++) {
        if (!determinize_one(obs, &spec, &world, &r)) continue;
        for (int i = 0; i < n_legal; i++) {
            sim = world;
            env_step_one(&sim, legal_cards[i]);
            while (!sim.done) {
                uint64_t lm = legal_mask_u64(&sim);
                int cnt = __builtin_popcountll(lm);
                int mv = (cnt == 1) ? __builtin_ctzll(lm) : pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
                env_step_one(&sim, mv);
            }
            totals[i] += sim.scores[me];
        }
    }

    int best_i = 0;
    for (int i = 1; i < n_legal; i++) {
        if (totals[i] < totals[best_i]) best_i = i;
    }
    return legal_cards[best_i];
}

/* ---- Pure-C Single-Observer IS-MCTS (Flat Arena, Zero Malloc Per Node) ---- */

typedef struct {
    int32_t parent;
    int32_t first_child;
    int32_t next_sibling;
    uint64_t child_mask;
    double total_reward;
    int32_t visits;
    int32_t availability;
    uint8_t move;
    uint8_t player_just_moved;
} MCTSNode;

int c_ismcts_mast_act(
    const ObsInput *obs,
    int num_iterations,
    double exploration,
    double mast_tau,
    double mast_eps,
    uint64_t seed
) {
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState sim;
    if (!determinize_one(obs, &spec, &sim, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&sim);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int max_nodes = num_iterations + 64;
    MCTSNode *pool = (MCTSNode *)malloc((size_t)max_nodes * sizeof(MCTSNode));
    if (!pool) return __builtin_ctzll(root_legal);

    pool[0].parent = -1;
    pool[0].first_child = -1;
    pool[0].next_sibling = -1;
    pool[0].child_mask = 0ULL;
    pool[0].total_reward = 0.0;
    pool[0].visits = 0;
    pool[0].availability = 0;
    pool[0].move = 255;
    pool[0].player_just_moved = 255;
    int num_nodes = 1;

    /* Online MAST statistics: Q_mast[player][action] learned live during this search */
    double mast_sum[4][52];
    int32_t mast_cnt[4][52];
    memset(mast_sum, 0, sizeof(mast_sum));
    memset(mast_cnt, 0, sizeof(mast_cnt));

    uint8_t ep_p[52];
    uint8_t ep_a[52];

    rng_seed(&r, seed);
    const double inv_max = 1.0 / (double)MAX_HAND_POINTS;
    const double inv_tau = (mast_tau > 1e-6) ? (1.0 / mast_tau) : 0.0;
    const uint64_t eps_thresh = (uint64_t)(mast_eps * 1024.0);
    const double inv_u64 = 1.0 / 18446744073709551616.0;

    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_one(obs, &spec, &sim, &r)) continue;
        int node_idx = 0;
        int ep_len = 0;

        /* 1. Selection */
        while (!sim.done) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) break;

            int best_idx = -1;
            double best_score = -1e18;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                MCTSNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    ch->availability++;
                    double mean = ch->total_reward / (double)ch->visits;
                    double bonus = exploration * sqrt(log((double)ch->availability) / (double)ch->visits);
                    double score = mean + bonus;
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (best_idx < 0) break;
            node_idx = best_idx;
            ep_p[ep_len] = sim.current_player;
            ep_a[ep_len] = pool[node_idx].move;
            ep_len++;
            env_step_one(&sim, pool[node_idx].move);
        }

        /* 2. Expansion */
        if (!sim.done && num_nodes < max_nodes) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) {
                int cnt = __builtin_popcountll(untried);
                int mv = (cnt == 1) ? __builtin_ctzll(untried)
                                    : pick_kth_bit(untried, (int)rng_bound(&r, (uint32_t)cnt));
                uint8_t mover = sim.current_player;
                ep_p[ep_len] = mover;
                ep_a[ep_len] = (uint8_t)mv;
                ep_len++;
                env_step_one(&sim, mv);

                int child_idx = num_nodes++;
                MCTSNode *ch = &pool[child_idx];
                ch->parent = node_idx;
                ch->first_child = -1;
                ch->next_sibling = pool[node_idx].first_child;
                ch->child_mask = 0ULL;
                ch->total_reward = 0.0;
                ch->visits = 0;
                ch->availability = 0;
                ch->move = (uint8_t)mv;
                ch->player_just_moved = mover;

                pool[node_idx].first_child = child_idx;
                pool[node_idx].child_mask |= (1ULL << mv);

                for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                    if ((lm >> pool[ci].move) & 1ULL) {
                        pool[ci].availability++;
                    }
                }
                node_idx = child_idx;
            }
        }

        /* 3. MAST Gibbs-Softmax Playout to hand end */
        while (!sim.done) {
            uint64_t lm = legal_mask_u64(&sim);
            int cnt = __builtin_popcountll(lm);
            int mv;
            uint8_t cp = sim.current_player;
            if (cnt == 1) {
                mv = __builtin_ctzll(lm);
            } else if (inv_tau <= 0.0 || (rng_next(&r) & 1023ULL) < eps_thresh) {
                mv = pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
            } else {
                int cands[13];
                double qs[13];
                double max_q = -1e18;
                uint64_t tmp = lm;
                for (int i = 0; i < cnt; i++) {
                    int c = __builtin_ctzll(tmp);
                    tmp &= (tmp - 1ULL);
                    cands[i] = c;
                    int n_c = mast_cnt[cp][c];
                    double q = (n_c > 0) ? (mast_sum[cp][c] / (double)n_c) : 0.75;
                    qs[i] = q;
                    if (q > max_q) max_q = q;
                }
                double weights[13];
                double w_sum = 0.0;
                for (int i = 0; i < cnt; i++) {
                    double w = exp((qs[i] - max_q) * inv_tau);
                    weights[i] = w;
                    w_sum += w;
                }
                double u = ((double)rng_next(&r) * inv_u64) * w_sum;
                double acc = 0.0;
                mv = cands[cnt - 1];
                for (int i = 0; i < cnt; i++) {
                    acc += weights[i];
                    if (u <= acc) {
                        mv = cands[i];
                        break;
                    }
                }
            }
            ep_p[ep_len] = cp;
            ep_a[ep_len] = (uint8_t)mv;
            ep_len++;
            env_step_one(&sim, mv);
        }

        double rewards[4];
        for (int p = 0; p < 4; p++) {
            rewards[p] = 1.0 - ((double)sim.scores[p] * inv_max);
        }

        /* 4a. Update MAST table for all moves played in this simulation */
        for (int k = 0; k < ep_len; k++) {
            int p = ep_p[k];
            int a = ep_a[k];
            mast_sum[p][a] += rewards[p];
            mast_cnt[p][a] += 1;
        }

        /* 4b. Backpropagate tree nodes */
        while (node_idx != -1) {
            MCTSNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) {
                nd->total_reward += rewards[nd->player_just_moved];
            }
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        MCTSNode *ch = &pool[ci];
        if (((root_legal >> ch->move) & 1ULL) && ch->visits > best_visits) {
            best_visits = ch->visits;
            best_move = ch->move;
        }
    }

    free(pool);
    return best_move;
}



/* ============================================================================
 * General L3 Search Upgrades (Zero ML, Zero Hearts Heuristics):
 *   1. Match-Score Utility (100-pt multi-round objective)
 *   2. PIMC-Max^n Exact Endgame Solver (Sturtevant, IJCAI 2003)
 *   3. Recursive / Nested Monte Carlo Playouts (IIMC — Furtak & Buro, IJCAI 2013)
 *   4. Graph IS-MCTS with Information-Set Transposition Table (DAG)
 * ============================================================================ */

static inline void compute_player_rewards(
    const EnvState *sim,
    const ObsInput *obs,
    int use_match_utility,
    double out_r[4]
) {
    const double inv_max = 1.0 / (double)MAX_HAND_POINTS;
    if (!use_match_utility || obs->match_target == 0) {
        for (int p = 0; p < 4; p++) {
            out_r[p] = 1.0 - ((double)sim->scores[p] * inv_max);
        }
        return;
    }

    int target = (int)obs->match_target;
    int ns[4];
    int ms = (int)sim->moon_shooter;
    if (ms >= 0 && ms < 4) {
        /* Standard +26 to opponents; check official Old-Moon (-26 to shooter) rule */
        int plus_s[4];
        int max_plus = 0;
        for (int p = 0; p < 4; p++) {
            plus_s[p] = (int)obs->match_scores[p] + (int)sim->scores[p];
            if (plus_s[p] > max_plus) max_plus = plus_s[p];
        }
        int someone_beats_shooter = 0;
        if (max_plus >= target) {
            for (int p = 0; p < 4; p++) {
                if (p != ms && plus_s[p] < plus_s[ms]) {
                    someone_beats_shooter = 1;
                    break;
                }
            }
        }
        if (someone_beats_shooter) {
            for (int p = 0; p < 4; p++) {
                ns[p] = (int)obs->match_scores[p] - ((p == ms) ? MAX_HAND_POINTS : 0);
            }
        } else {
            for (int p = 0; p < 4; p++) ns[p] = plus_s[p];
        }
    } else {
        for (int p = 0; p < 4; p++) {
            ns[p] = (int)obs->match_scores[p] + (int)sim->scores[p];
        }
    }

    int max_s = ns[0];
    int min_s = ns[0];
    for (int p = 1; p < 4; p++) {
        if (ns[p] > max_s) max_s = ns[p];
        if (ns[p] < min_s) min_s = ns[p];
    }

    if (max_s >= target) {
        /* Terminal match outcome: sole win = 1.00, shared win = 0.90/k, loss in [0.00, 0.02] */
        int n_win = 0;
        for (int p = 0; p < 4; p++) {
            if (ns[p] == min_s) n_win++;
        }
        double win_val = (n_win == 1) ? 1.0 : (0.90 / (double)n_win);
        for (int p = 0; p < 4; p++) {
            if (ns[p] == min_s) {
                out_r[p] = win_val;
            } else {
                double span = (double)(max_s - min_s);
                double rel = (span > 0.0) ? (1.0 - (double)(ns[p] - min_s) / span) : 0.0;
                out_r[p] = 0.02 * rel;
            }
        }
        return;
    }

    /* Non-terminal hand: blend hand-score signal with smooth match-win probability in [0.08, 0.92] */
    double tau = 16.0 + 0.14 * (double)(target - max_s);
    double inv_tau = 1.0 / tau;
    double w[4];
    double w_sum = 0.0;
    for (int p = 0; p < 4; p++) {
        w[p] = exp(-(double)(ns[p] - min_s) * inv_tau);
        w_sum += w[p];
    }
    double inv_w = 1.0 / w_sum;
    for (int p = 0; p < 4; p++) {
        double p_win = w[p] * inv_w;
        double h_val = 1.0 - ((double)sim->scores[p] * inv_max);
        double base = 0.55 * h_val + 0.45 * p_win;
        out_r[p] = 0.08 + 0.84 * base;
    }
}

/* ---- 100% General Level-0 Fast FlatMC Move Picker (for Nested / IIMC Playouts) ---- */

static inline int pick_flatmc_move(
    const EnvState *state,
    const ObsInput *obs,
    int inner_k,
    int use_match_utility,
    Rng *r
) {
    uint64_t lm = legal_mask_u64(state);
    int cnt = __builtin_popcountll(lm);
    if (cnt <= 1) return __builtin_ctzll(lm);

    int cp = state->current_player;
    int best_mv = -1;
    double best_val = -1e18;
    uint64_t tmp = lm;
    while (tmp) {
        int mv = __builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
        double sum_r = 0.0;
        for (int k = 0; k < inner_k; k++) {
            EnvState sim = *state;
            env_step_one(&sim, mv);
            while (!sim.done) {
                uint64_t slm = legal_mask_u64(&sim);
                int scnt = __builtin_popcountll(slm);
                int smv = (scnt == 1) ? __builtin_ctzll(slm)
                                      : pick_kth_bit(slm, (int)rng_bound(r, (uint32_t)scnt));
                env_step_one(&sim, smv);
            }
            double rw[4];
            compute_player_rewards(&sim, obs, use_match_utility, rw);
            sum_r += rw[cp];
        }
        if (sum_r > best_val) {
            best_val = sum_r;
            best_mv = mv;
        }
    }
    return best_mv;
}

static inline void rollout_to_end(
    EnvState *sim,
    const ObsInput *obs,
    int nested_k,
    int nested_plies,
    int use_match_utility,
    Rng *r
) {
    int plies_done = 0;
    while (!sim->done) {
        uint64_t lm = legal_mask_u64(sim);
        int cnt = __builtin_popcountll(lm);
        int mv;
        if (cnt == 1) {
            mv = __builtin_ctzll(lm);
        } else if (nested_k > 0 && (nested_plies <= 0 || plies_done < nested_plies)) {
            mv = pick_flatmc_move(sim, obs, nested_k, use_match_utility, r);
        } else {
            mv = pick_kth_bit(lm, (int)rng_bound(r, (uint32_t)cnt));
        }
        env_step_one(sim, mv);
        plies_done++;
    }
}

/* ---- 2. Compiled C PIMC-Max^n Exact Endgame Solver (with Generation-Stamped TT) ---- */

#define MAXN_TT_BITS 16
#define MAXN_TT_SIZE (1u << MAXN_TT_BITS)
#define MAXN_TT_MASK (MAXN_TT_SIZE - 1u)

typedef struct {
    uint64_t h1;
    uint64_t h2;
    uint32_t gen;
    float vals[4];
} MaxnTTEntry;

typedef struct {
    MaxnTTEntry *tt;
    uint32_t gen;
    int nodes;
    int node_limit;
    int use_match_utility;
    const ObsInput *obs;
    Rng *r;
} MaxnCtx;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline void maxn_state_keys(const EnvState *s, uint64_t *out_h1, uint64_t *out_h2) {
    /* Perfect-information state hash (for exact Max^n within a single determinized world) */
    uint64_t meta = ((uint64_t)s->trick_leader)
                  | ((uint64_t)s->current_player << 2)
                  | ((uint64_t)s->trick_len << 4)
                  | ((uint64_t)s->hearts_broken << 7)
                  | ((uint64_t)s->scores[0] << 8)
                  | ((uint64_t)s->scores[1] << 14)
                  | ((uint64_t)s->scores[2] << 20)
                  | ((uint64_t)s->scores[3] << 26);
    uint64_t tc = 0ULL;
    for (int i = 0; i < s->trick_len; i++) {
        tc |= ((uint64_t)s->trick_cards[i] << (i * 6));
    }
    meta |= (tc << 32);

    uint64_t h1 = mix64(s->hands[0] ^ mix64(s->hands[1] + 0x9e3779b97f4a7c15ULL));
    h1 ^= mix64(s->hands[2] ^ mix64(s->hands[3] + 0x517cc1b727220a95ULL));
    h1 ^= mix64(meta);

    uint64_t h2 = mix64(s->hands[0] + 0x243f6a8885a308d3ULL)
                ^ mix64(s->hands[2] + 0x13198a2e03707344ULL)
                ^ mix64(meta + 0xa4093822299f31d0ULL);
    *out_h1 = h1;
    *out_h2 = h2;
}

static void maxn_search(const EnvState *s, MaxnCtx *ctx, double out_v[4]) {
    if (s->done) {
        compute_player_rewards(s, ctx->obs, ctx->use_match_utility, out_v);
        return;
    }

    ctx->nodes++;
    if (ctx->nodes > ctx->node_limit) {
        /* Safety cap: gracefully finish with 2 fast random playouts if a wide Trick-8 deal explodes */
        double acc[4] = {0.0, 0.0, 0.0, 0.0};
        for (int k = 0; k < 2; k++) {
            EnvState sim = *s;
            rollout_to_end(&sim, ctx->obs, 0, 0, ctx->use_match_utility, ctx->r);
            double rw[4];
            compute_player_rewards(&sim, ctx->obs, ctx->use_match_utility, rw);
            for (int p = 0; p < 4; p++) acc[p] += rw[p];
        }
        for (int p = 0; p < 4; p++) out_v[p] = 0.5 * acc[p];
        return;
    }

    uint64_t h1 = 0, h2 = 0;
    int probe_tt = (s->trick_len == 0 || s->trick_len == 2);
    uint32_t slot = 0;
    if (probe_tt) {
        maxn_state_keys(s, &h1, &h2);
        slot = (uint32_t)(h1 & MAXN_TT_MASK);
        MaxnTTEntry *e = &ctx->tt[slot];
        if (e->gen == ctx->gen && e->h1 == h1 && e->h2 == h2) {
            for (int p = 0; p < 4; p++) out_v[p] = (double)e->vals[p];
            return;
        }
    }

    uint64_t lm = legal_mask_u64(s);
    int cp = s->current_player;
    int cnt = __builtin_popcountll(lm);
    if (cnt == 1) {
        EnvState nxt = *s;
        env_step_one(&nxt, __builtin_ctzll(lm));
        maxn_search(&nxt, ctx, out_v);
        return;
    }

    double best_v[4] = {-1e18, -1e18, -1e18, -1e18};
    uint64_t tmp = lm;
    while (tmp) {
        int mv = __builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
        EnvState nxt = *s;
        env_step_one(&nxt, mv);
        double child_v[4];
        maxn_search(&nxt, ctx, child_v);
        if (child_v[cp] > best_v[cp]) {
            for (int p = 0; p < 4; p++) best_v[p] = child_v[p];
            /* General Max^n immediate shallow prune: achieved theoretical ceiling (1.0) */
            if (best_v[cp] >= 0.999999) break;
        }
    }

    for (int p = 0; p < 4; p++) out_v[p] = best_v[p];
    if (probe_tt && ctx->nodes <= ctx->node_limit) {
        MaxnTTEntry *e = &ctx->tt[slot];
        e->h1 = h1;
        e->h2 = h2;
        e->gen = ctx->gen;
        for (int p = 0; p < 4; p++) e->vals[p] = (float)best_v[p];
    }
}

int c_pimc_maxn_act(
    const ObsInput *obs,
    int num_worlds,
    int use_match_utility,
    int node_limit,
    uint64_t seed
) {
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState world;
    if (!determinize_one(obs, &spec, &world, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&world);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int legal_cards[13];
    uint64_t tmp = root_legal;
    for (int i = 0; i < n_legal; i++) {
        legal_cards[i] = __builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
    }

    MaxnTTEntry *tt = (MaxnTTEntry *)calloc(MAXN_TT_SIZE, sizeof(MaxnTTEntry));
    if (!tt) return legal_cards[0];

    double totals[13];
    memset(totals, 0, sizeof(totals));
    int me = obs->player;

    MaxnCtx ctx;
    ctx.tt = tt;
    ctx.gen = 0;
    ctx.node_limit = (node_limit > 0) ? node_limit : 60000;
    ctx.use_match_utility = use_match_utility;
    ctx.obs = obs;
    ctx.r = &r;

    rng_seed(&r, seed);
    for (int w = 0; w < num_worlds; w++) {
        if (!determinize_one(obs, &spec, &world, &r)) continue;
        ctx.gen++;
        for (int i = 0; i < n_legal; i++) {
            ctx.nodes = 0;
            EnvState nxt = world;
            env_step_one(&nxt, legal_cards[i]);
            double v[4];
            maxn_search(&nxt, &ctx, v);
            totals[i] += v[me];
        }
    }

    free(tt);

    int best_i = 0;
    for (int i = 1; i < n_legal; i++) {
        if (totals[i] > totals[best_i]) best_i = i;
    }
    return legal_cards[best_i];
}

/* ---- 3. Graph IS-MCTS (Information-Set Transposition Table — Exact Acyclic DAG) ---- */

typedef struct {
    uint64_t k1;
    uint64_t k2;
    int32_t first_edge;
    uint64_t edge_mask;
} GraphNode;

typedef struct {
    int32_t to_node;
    int32_t next_edge;
    double total_reward;
    int32_t visits;
    int32_t availability;
    uint8_t move;
    uint8_t player_just_moved;
} GraphEdge;

static inline void infoset_state_keys(const EnvState *s, uint64_t *out_k1, uint64_t *out_k2) {
    /* 100% lossless 128-bit encoding of the public information set (my_hand = obs->my_hand & ~played) */
    uint64_t k1 = s->played
                | ((uint64_t)s->hearts_broken << 52)
                | ((uint64_t)s->trick_leader << 53)
                | ((uint64_t)s->current_player << 55)
                | ((uint64_t)s->trick_len << 57);
    uint64_t k2 = ((uint64_t)s->scores[0])
                | ((uint64_t)s->scores[1] << 5)
                | ((uint64_t)s->scores[2] << 10)
                | ((uint64_t)s->scores[3] << 15)
                | ((uint64_t)s->voids[0] << 20)
                | ((uint64_t)s->voids[1] << 24)
                | ((uint64_t)s->voids[2] << 28)
                | ((uint64_t)s->voids[3] << 32);
    for (int i = 0; i < s->trick_len; i++) {
        k2 |= ((uint64_t)s->trick_cards[i] << (36 + i * 6));
    }
    *out_k1 = k1;
    *out_k2 = k2;
}

static inline int32_t graph_find_or_insert(
    GraphNode *nodes,
    int *num_nodes,
    int max_nodes,
    int32_t *ht,
    uint32_t ht_mask,
    uint64_t k1,
    uint64_t k2
) {
    uint32_t idx = (uint32_t)(mix64(k1 ^ mix64(k2)) & ht_mask);
    while (1) {
        int32_t ni = ht[idx];
        if (ni == -1) {
            if (*num_nodes >= max_nodes) return -1;
            int32_t fresh = (*num_nodes)++;
            nodes[fresh].k1 = k1;
            nodes[fresh].k2 = k2;
            nodes[fresh].first_edge = -1;
            nodes[fresh].edge_mask = 0ULL;
            ht[idx] = fresh;
            return fresh;
        }
        if (nodes[ni].k1 == k1 && nodes[ni].k2 == k2) {
            return ni;
        }
        idx = (idx + 1u) & ht_mask;
    }
}

static int c_ismcts_graph_internal(
    const ObsInput *obs,
    int num_iterations,
    double exploration,
    int use_match_utility,
    int nested_k,
    int nested_plies,
    uint64_t seed
) {
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState sim;
    if (!determinize_one(obs, &spec, &sim, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&sim);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int max_nodes = num_iterations + 64;
    int max_edges = num_iterations + 64;
    uint32_t ht_size = 128u;
    while ((int)ht_size < max_nodes * 2) ht_size <<= 1;
    uint32_t ht_mask = ht_size - 1u;

    GraphNode *nodes = (GraphNode *)malloc((size_t)max_nodes * sizeof(GraphNode));
    GraphEdge *edges = (GraphEdge *)malloc((size_t)max_edges * sizeof(GraphEdge));
    int32_t *ht = (int32_t *)malloc((size_t)ht_size * sizeof(int32_t));
    if (!nodes || !edges || !ht) {
        free(nodes); free(edges); free(ht);
        return __builtin_ctzll(root_legal);
    }
    memset(ht, 0xFF, (size_t)ht_size * sizeof(int32_t)); /* -1 */

    uint64_t rk1, rk2;
    infoset_state_keys(&sim, &rk1, &rk2);
    int num_nodes = 0;
    int num_edges = 0;
    int32_t root_idx = graph_find_or_insert(nodes, &num_nodes, max_nodes, ht, ht_mask, rk1, rk2);

    int32_t path_edges[56];

    rng_seed(&r, seed);
    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_one(obs, &spec, &sim, &r)) continue;
        int32_t node_idx = root_idx;
        int path_len = 0;

        /* 1. Selection along shared DAG */
        while (!sim.done && path_len < 54) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~nodes[node_idx].edge_mask;
            if (untried) break;

            int32_t best_ei = -1;
            double best_score = -1e18;
            for (int32_t ei = nodes[node_idx].first_edge; ei != -1; ei = edges[ei].next_edge) {
                GraphEdge *e = &edges[ei];
                if ((lm >> e->move) & 1ULL) {
                    e->availability++;
                    double mean = e->total_reward / (double)e->visits;
                    double bonus = exploration * sqrt(log((double)e->availability) / (double)e->visits);
                    double score = mean + bonus;
                    if (score > best_score) {
                        best_score = score;
                        best_ei = ei;
                    }
                }
            }
            if (best_ei < 0) break;
            path_edges[path_len++] = best_ei;
            env_step_one(&sim, edges[best_ei].move);
            node_idx = edges[best_ei].to_node;
            if (node_idx < 0) break;
        }

        /* 2. Expansion (merges into existing transposition node if state already seen!) */
        if (!sim.done && node_idx >= 0 && num_edges < max_edges && path_len < 54) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~nodes[node_idx].edge_mask;
            if (untried) {
                int cnt = __builtin_popcountll(untried);
                int mv = (cnt == 1) ? __builtin_ctzll(untried)
                                    : pick_kth_bit(untried, (int)rng_bound(&r, (uint32_t)cnt));
                uint8_t mover = sim.current_player;
                env_step_one(&sim, mv);

                int32_t child_node = -1;
                if (!sim.done) {
                    uint64_t ck1, ck2;
                    infoset_state_keys(&sim, &ck1, &ck2);
                    child_node = graph_find_or_insert(
                        nodes, &num_nodes, max_nodes, ht, ht_mask, ck1, ck2
                    );
                }

                int32_t ei = num_edges++;
                GraphEdge *e = &edges[ei];
                e->to_node = child_node;
                e->next_edge = nodes[node_idx].first_edge;
                e->total_reward = 0.0;
                e->visits = 0;
                e->availability = 0;
                e->move = (uint8_t)mv;
                e->player_just_moved = mover;

                nodes[node_idx].first_edge = ei;
                nodes[node_idx].edge_mask |= (1ULL << mv);

                for (int32_t oci = nodes[node_idx].first_edge; oci != -1; oci = edges[oci].next_edge) {
                    if ((lm >> edges[oci].move) & 1ULL) {
                        edges[oci].availability++;
                    }
                }
                path_edges[path_len++] = ei;
            }
        }

        /* 3. Playout (random or Level-1 nested IIMC) */
        rollout_to_end(&sim, obs, nested_k, nested_plies, use_match_utility, &r);

        double rewards[4];
        compute_player_rewards(&sim, obs, use_match_utility, rewards);

        /* 4. Backpropagate along exact traversed edges */
        for (int i = 0; i < path_len; i++) {
            GraphEdge *e = &edges[path_edges[i]];
            e->visits++;
            e->total_reward += rewards[e->player_just_moved];
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    for (int32_t ei = nodes[root_idx].first_edge; ei != -1; ei = edges[ei].next_edge) {
        GraphEdge *e = &edges[ei];
        if (((root_legal >> e->move) & 1ULL) && e->visits > best_visits) {
            best_visits = e->visits;
            best_move = e->move;
        }
    }

    free(nodes);
    free(edges);
    free(ht);
    return best_move;
}

/* ---- 4. Unified Configurable General L3 Search API (Tree / Graph / Match / Nested / Endgame) ---- */

int c_ismcts_v2_act(
    const ObsInput *obs,
    int num_iterations,
    double exploration,
    int use_match_utility,
    int use_graph,
    int nested_k,
    int nested_plies,
    int endgame_trick,
    int endgame_worlds,
    uint64_t seed
) {
    /* Optional exact PIMC-Max^n endgame switch on Tricks >= endgame_trick */
    if (endgame_trick < HAND_SIZE && obs->trick_index >= endgame_trick) {
        int ew = (endgame_worlds > 0) ? endgame_worlds : 32;
        return c_pimc_maxn_act(obs, ew, use_match_utility, 60000, seed);
    }

    if (use_graph) {
        return c_ismcts_graph_internal(
            obs, num_iterations, exploration, use_match_utility, nested_k, nested_plies, seed
        );
    }

    /* Standard Tree IS-MCTS with configurable match utility & nested IIMC playouts */
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState sim;
    if (!determinize_one(obs, &spec, &sim, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&sim);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int max_nodes = num_iterations + 64;
    MCTSNode *pool = (MCTSNode *)malloc((size_t)max_nodes * sizeof(MCTSNode));
    if (!pool) return __builtin_ctzll(root_legal);

    pool[0].parent = -1;
    pool[0].first_child = -1;
    pool[0].next_sibling = -1;
    pool[0].child_mask = 0ULL;
    pool[0].total_reward = 0.0;
    pool[0].visits = 0;
    pool[0].availability = 0;
    pool[0].move = 255;
    pool[0].player_just_moved = 255;
    int num_nodes = 1;

    rng_seed(&r, seed);
    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_one(obs, &spec, &sim, &r)) continue;
        int node_idx = 0;

        /* 1. Selection */
        while (!sim.done) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) break;

            int best_idx = -1;
            double best_score = -1e18;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                MCTSNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    ch->availability++;
                    double mean = ch->total_reward / (double)ch->visits;
                    double bonus = exploration * sqrt(log((double)ch->availability) / (double)ch->visits);
                    double score = mean + bonus;
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (best_idx < 0) break;
            node_idx = best_idx;
            env_step_one(&sim, pool[node_idx].move);
        }

        /* 2. Expansion */
        if (!sim.done && num_nodes < max_nodes) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) {
                int cnt = __builtin_popcountll(untried);
                int mv = (cnt == 1) ? __builtin_ctzll(untried)
                                    : pick_kth_bit(untried, (int)rng_bound(&r, (uint32_t)cnt));
                uint8_t mover = sim.current_player;
                env_step_one(&sim, mv);

                int child_idx = num_nodes++;
                MCTSNode *ch = &pool[child_idx];
                ch->parent = node_idx;
                ch->first_child = -1;
                ch->next_sibling = pool[node_idx].first_child;
                ch->child_mask = 0ULL;
                ch->total_reward = 0.0;
                ch->visits = 0;
                ch->availability = 0;
                ch->move = (uint8_t)mv;
                ch->player_just_moved = mover;

                pool[node_idx].first_child = child_idx;
                pool[node_idx].child_mask |= (1ULL << mv);

                for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                    if ((lm >> pool[ci].move) & 1ULL) {
                        pool[ci].availability++;
                    }
                }
                node_idx = child_idx;
            }
        }

        /* 3. Playout (random or Level-1 nested IIMC) */
        rollout_to_end(&sim, obs, nested_k, nested_plies, use_match_utility, &r);

        double rewards[4];
        compute_player_rewards(&sim, obs, use_match_utility, rewards);

        /* 4. Backpropagation */
        while (node_idx != -1) {
            MCTSNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) {
                nd->total_reward += rewards[nd->player_just_moved];
            }
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        MCTSNode *ch = &pool[ci];
        if (((root_legal >> ch->move) & 1ULL) && ch->visits > best_visits) {
            best_visits = ch->visits;
            best_move = ch->move;
        }
    }

    free(pool);
    return best_move;
}

/* Paired-World Level-1 Recursive IIMC (Furtak & Buro / Cazenave style: zero tree, paired worlds!) */
int c_iimc_paired_act(
    const ObsInput *obs,
    int num_worlds,
    int inner_k,
    int nested_plies,
    int use_match_utility,
    int endgame_trick,
    int endgame_worlds,
    uint64_t seed
) {
    if (endgame_trick < HAND_SIZE && obs->trick_index >= endgame_trick) {
        int ew = (endgame_worlds > 0) ? endgame_worlds : 32;
        return c_pimc_maxn_act(obs, ew, use_match_utility, 60000, seed);
    }

    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState world;
    if (!determinize_one(obs, &spec, &world, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&world);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int legal_cards[13];
    uint64_t tmp = root_legal;
    for (int i = 0; i < n_legal; i++) {
        legal_cards[i] = __builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
    }

    double totals[13];
    memset(totals, 0, sizeof(totals));
    int me = obs->player;

    rng_seed(&r, seed);
    for (int w = 0; w < num_worlds; w++) {
        if (!determinize_one(obs, &spec, &world, &r)) continue;
        for (int i = 0; i < n_legal; i++) {
            EnvState sim = world;
            env_step_one(&sim, legal_cards[i]);
            rollout_to_end(&sim, obs, inner_k, nested_plies, use_match_utility, &r);
            double rw[4];
            compute_player_rewards(&sim, obs, use_match_utility, rw);
            totals[i] += rw[me];
        }
    }

    int best_i = 0;
    for (int i = 1; i < n_legal; i++) {
        if (totals[i] > totals[best_i]) best_i = i;
    }
    return legal_cards[best_i];
}

int c_ismcts_pass_v2_act(
    const ObsInput *obs,
    int num_iterations,
    double exploration,
    int use_match_utility,
    int nested_k,
    int nested_plies,
    uint64_t seed
) {
    uint64_t root_legal = obs->my_hand & ~obs->pending_pass;
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int already_picked = __builtin_popcountll(obs->pending_pass);
    int rem_picks = 3 - already_picked;
    if (rem_picks <= 0) return __builtin_ctzll(root_legal);

    DetSpec spec;
    build_det_spec(obs, &spec);

    int max_nodes = num_iterations + 64;
    MCTSNode *pool = (MCTSNode *)malloc((size_t)max_nodes * sizeof(MCTSNode));
    if (!pool) return __builtin_ctzll(root_legal);

    pool[0].parent = -1;
    pool[0].first_child = -1;
    pool[0].next_sibling = -1;
    pool[0].child_mask = 0ULL;
    pool[0].total_reward = 0.0;
    pool[0].visits = 0;
    pool[0].availability = 0;
    pool[0].move = 255;
    pool[0].player_just_moved = 255;
    int num_nodes = 1;

    Rng r;
    rng_seed(&r, seed);
    const int me = obs->player;
    const int p_dir = obs->pass_direction;

    EnvState sim;
    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_one(obs, &spec, &sim, &r)) continue;
        uint64_t my_picked = obs->pending_pass;
        int node_idx = 0;
        int depth = 0;

        while (depth < rem_picks) {
            uint64_t lm = obs->my_hand & ~my_picked;
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) {
                int cnt = __builtin_popcountll(untried);
                int mv = (cnt == 1) ? __builtin_ctzll(untried)
                                    : pick_kth_bit(untried, (int)rng_bound(&r, (uint32_t)cnt));
                my_picked |= (1ULL << mv);
                depth++;
                if (num_nodes < max_nodes) {
                    int child_idx = num_nodes++;
                    MCTSNode *ch = &pool[child_idx];
                    ch->parent = node_idx;
                    ch->first_child = -1;
                    ch->next_sibling = pool[node_idx].first_child;
                    ch->child_mask = 0ULL;
                    ch->total_reward = 0.0;
                    ch->visits = 0;
                    ch->availability = 0;
                    ch->move = (uint8_t)mv;
                    ch->player_just_moved = (uint8_t)me;
                    pool[node_idx].first_child = child_idx;
                    pool[node_idx].child_mask |= (1ULL << mv);
                    for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                        if ((lm >> pool[ci].move) & 1ULL) pool[ci].availability++;
                    }
                    node_idx = child_idx;
                }
                break;
            }

            int best_idx = -1;
            double best_score = -1e18;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                MCTSNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    ch->availability++;
                    double mean = ch->total_reward / (double)ch->visits;
                    double bonus = exploration * sqrt(log((double)ch->availability) / (double)ch->visits);
                    double score = mean + bonus;
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (best_idx < 0) break;
            node_idx = best_idx;
            my_picked |= (1ULL << pool[node_idx].move);
            depth++;
        }

        while (depth < rem_picks) {
            uint64_t lm = obs->my_hand & ~my_picked;
            int cnt = __builtin_popcountll(lm);
            int mv = pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
            my_picked |= (1ULL << mv);
            depth++;
        }

        uint64_t passed_masks[4];
        passed_masks[me] = my_picked;
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            uint64_t h = sim.hands[p];
            uint64_t pk = 0ULL;
            for (int k = 0; k < 3; k++) {
                uint64_t rem_h = h & ~pk;
                int cnt = __builtin_popcountll(rem_h);
                int mv = pick_kth_bit(rem_h, (int)rng_bound(&r, (uint32_t)cnt));
                pk |= (1ULL << mv);
            }
            passed_masks[p] = pk;
        }
        uint64_t new_hands[4];
        int starter = 0;
        for (int p = 0; p < 4; p++) {
            int src = (p - p_dir) & 3;
            new_hands[p] = (sim.hands[p] & ~passed_masks[p]) | passed_masks[src];
            if (new_hands[p] & (1ULL << TWO_OF_CLUBS)) starter = p;
        }
        for (int p = 0; p < 4; p++) sim.hands[p] = new_hands[p];
        sim.current_player = (uint8_t)starter;
        sim.trick_leader = (uint8_t)starter;
        sim.trick_index = 0;
        sim.trick_len = 0;
        sim.played = 0ULL;
        sim.hearts_broken = 0;
        sim.done = 0;
        sim.moon_shooter = -1;
        memset(sim.scores, 0, sizeof(sim.scores));
        memset(sim.voids, 0, sizeof(sim.voids));

        rollout_to_end(&sim, obs, nested_k, nested_plies, use_match_utility, &r);

        double rewards[4];
        compute_player_rewards(&sim, obs, use_match_utility, rewards);
        double my_reward = rewards[me];

        while (node_idx != -1) {
            MCTSNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) {
                nd->total_reward += my_reward;
            }
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        MCTSNode *ch = &pool[ci];
        if (((root_legal >> ch->move) & 1ULL) && ch->visits > best_visits) {
            best_visits = ch->visits;
            best_move = ch->move;
        }
    }

    free(pool);
    return best_move;
}

int c_ismcts_act(const ObsInput *obs, int num_iterations, double exploration, uint64_t seed) {
    return c_ismcts_v2_act(obs, num_iterations, exploration, 0, 0, 0, 0, 13, 0, seed);
}

int c_ismcts_pass_act(const ObsInput *obs, int num_iterations, double exploration, uint64_t seed) {
    return c_ismcts_pass_v2_act(obs, num_iterations, exploration, 0, 0, 0, seed);
}

/*
 * Fast Zero-Rule Seed Dataset Generator for Level 4/5 DMC Bootstrap:
 * Plays ``n_hands`` full 3-card-pass Hearts hands in C using FlatMC(inner_k)
 * (10% exploration eps), recording every non-forced decision (obs_289, action,
 * seat-relative 4p final scores) AND every passing seat's (kept_10, passed_3,
 * pass_dir -> seat-relative 4p final scores).
 */
void c_generate_flatmc_seed_data(
    int n_hands,
    int inner_k,
    double explore_eps,
    uint64_t seed,
    float *out_obs,
    int32_t *out_actions,
    float *out_targets_4p,
    float *out_vpass_x,
    float *out_vpass_y_4p,
    int32_t *out_n_steps,
    int32_t *out_n_passes
) {
    Rng r;
    rng_seed(&r, seed);
    ObsInput dummy_obs;
    memset(&dummy_obs, 0, sizeof(dummy_obs));

    const float inv26 = 1.0f / 26.0f;
    const uint64_t eps_thresh = (uint64_t)(explore_eps * 1024.0);

    int32_t total_steps = 0;
    int32_t total_passes = 0;

    float h_obs[64 * NUM_PASS_STATE_FEATURES];
    int32_t h_act[64];
    int32_t h_plr[64];

    for (int h = 0; h < n_hands; h++) {
        EnvState s;
        env_reset_one(&s, &r);
        int pd = h & 3;
        s.pass_direction = (uint8_t)pd;
        if (pd != 0) {
            s.phase = 1;
            s.current_player = 0;
            s.trick_leader = 0;
        }

        uint64_t pre_pass_hands[4];
        for (int p = 0; p < 4; p++) pre_pass_hands[p] = s.hands[p];

        int n_rec = 0;
        while (!s.done) {
            uint64_t lm = legal_mask_u64(&s);
            int cnt = __builtin_popcountll(lm);
            int p = s.current_player;
            int mv;
            if (cnt == 1) {
                mv = __builtin_ctzll(lm);
            } else if (s.phase == 1) {
                /* Uniform random pass during seed explores ALL 10-card hand shapes & voids! */
                mv = pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
            } else if ((rng_next(&r) & 1023ULL) < eps_thresh) {
                mv = pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
            } else {
                mv = pick_flatmc_move(&s, &dummy_obs, inner_k, 0, &r);
            }

            if (cnt > 1 && n_rec < 64) {
                encode_pass_one(&s, p, h_obs + (size_t)n_rec * NUM_PASS_STATE_FEATURES);
                h_act[n_rec] = mv;
                h_plr[n_rec] = p;
                n_rec++;
            }
            env_step_one(&s, mv);
        }

        /* Label every recorded step with seat-relative 4-player final hand scores in [0, 1] */
        for (int i = 0; i < n_rec; i++) {
            int p = h_plr[i];
            memcpy(
                out_obs + (size_t)total_steps * NUM_PASS_STATE_FEATURES,
                h_obs + (size_t)i * NUM_PASS_STATE_FEATURES,
                NUM_PASS_STATE_FEATURES * sizeof(float)
            );
            out_actions[total_steps] = h_act[i];
            float *ty = out_targets_4p + (size_t)total_steps * 4;
            for (int off = 0; off < 4; off++) {
                ty[off] = (float)s.scores[(p + off) & 3] * inv26;
            }
            total_steps++;
        }

        /* Record all 4 seats' post-pass 10-card hands + passed 3 cards for V_pass head */
        if (pd != 0) {
            for (int p = 0; p < 4; p++) {
                uint64_t passed3 = s.passed_cards[p];
                uint64_t kept10 = pre_pass_hands[p] & ~passed3;
                encode_vpass_one(
                    kept10,
                    passed3,
                    pd,
                    out_vpass_x + (size_t)total_passes * NUM_VPASS_FEATURES
                );
                float *vy = out_vpass_y_4p + (size_t)total_passes * 4;
                for (int off = 0; off < 4; off++) {
                    vy[off] = (float)s.scores[(p + off) & 3] * inv26;
                }
                total_passes++;
            }
        }
    }

    *out_n_steps = total_steps;
    *out_n_passes = total_passes;
}

/* ============================================================================
 * Level 4: Stockfish-NNUE-Style Sparse Omniscient Value Net inside C IS-MCTS
 *
 * 100% general pattern for ANY hidden-info board/card game:
 *   - Inside IS-MCTS simulations, all players' hidden states are determinized.
 *   - Sparse binary features (active cards/pieces) use bitboard-indexed SIMD
 *     vector adds (~250-350 ns/eval, fitting entirely in L1 cache: ~114 KB!).
 *   - Evaluates MCTS leaves AND all C(13,3)=286 pass combos in pure C (zero
 *     Python/PyTorch latency at play time!).
 *
 * Feature layout (NNUE_IN = 376, seat-canonical relative to ref = current_player):
 *   [  0 :  52] hands[ref]
 *   [ 52 : 104] hands[(ref+1)&3]
 *   [104 : 156] hands[(ref+2)&3]
 *   [156 : 208] hands[(ref+3)&3]
 *   [208 : 260] current_trick card played by (ref+1)&3 (0..1 bit)
 *   [260 : 312] current_trick card played by (ref+2)&3 (0..1 bit)
 *   [312 : 364] current_trick card played by (ref+3)&3 (0..1 bit)
 *   [364 : 368] led_suit one-hot (0..1 bit)
 *   [368 : 372] scores[(ref+off)&3] / 26.0 (4 dense floats)
 *   [372]       trick_index / 12.0
 *   [373]       trick_len / 3.0
 *   [374]       hearts_broken (0 or 1)
 *   [375]       padding (0.0)
 * ============================================================================ */

#define NNUE_IN  376
#define NNUE_H1  64
#define NNUE_H2  64
#define NNUE_OUT 4
#define NNUE_TOTAL_FLOATS (NNUE_IN * NNUE_H1 + NNUE_H1 + NNUE_H2 * NNUE_H1 + NNUE_H2 + NNUE_OUT * NNUE_H2 + NNUE_OUT)

int c_nnue_total_floats(void) {
    return NNUE_TOTAL_FLOATS;
}

static inline void nnue_encode_dense(const EnvState *s, int ref, float *out) {
    memset(out, 0, NNUE_IN * sizeof(float));
    for (int off = 0; off < 4; off++) {
        write_bitmask_f32(s->hands[(ref + off) & 3], out + off * 52);
    }
    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            int off = ((int)s->trick_players[i] - ref) & 3;
            if (off >= 1 && off <= 3) {
                out[208 + (off - 1) * 52 + s->trick_cards[i]] = 1.0f;
            }
        }
        out[364 + (s->trick_cards[0] / 13)] = 1.0f;
    }
    const float inv26 = 1.0f / 26.0f;
    for (int off = 0; off < 4; off++) {
        out[368 + off] = (float)s->scores[(ref + off) & 3] * inv26;
    }
    out[372] = (float)((double)s->trick_index / 12.0);
    out[373] = (float)((double)s->trick_len / 3.0);
    if (s->hearts_broken) out[374] = 1.0f;
}

static inline void nnue_add_row(float * __restrict acc, const float * __restrict row) {
    for (int j = 0; j < NNUE_H1; j++) {
        acc[j] += row[j];
    }
}

static inline void nnue_add_scaled_row(float * __restrict acc, const float * __restrict row, float scale) {
    for (int j = 0; j < NNUE_H1; j++) {
        acc[j] += scale * row[j];
    }
}

/* Sparse bitboard forward pass -> outputs predicted absolute seat scores[0..3] in [0, 1] (pts/26). */
static inline void nnue_eval_scores(const EnvState *s, const float * __restrict w, double out_scores_norm[4]) {
    const float *w1 = w;
    const float *b1 = w1 + NNUE_IN * NNUE_H1;
    const float *w2 = b1 + NNUE_H1;
    const float *b2 = w2 + NNUE_H2 * NNUE_H1;
    const float *w3 = b2 + NNUE_H2;
    const float *b3 = w3 + NNUE_OUT * NNUE_H2;

    int ref = s->current_player;
    float h1[NNUE_H1];
    memcpy(h1, b1, NNUE_H1 * sizeof(float));

    /* 1. Sparse bitboard adds for all 4 hands (at most 52 active bits!) */
    for (int off = 0; off < 4; off++) {
        uint64_t m = s->hands[(ref + off) & 3];
        const float *base = w1 + (size_t)(off * 52) * NNUE_H1;
        while (m) {
            int c = __builtin_ctzll(m);
            m &= (m - 1ULL);
            nnue_add_row(h1, base + (size_t)c * NNUE_H1);
        }
    }

    /* 2. Sparse adds for current trick (0..3 cards) + led suit + hearts_broken */
    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            int off = ((int)s->trick_players[i] - ref) & 3;
            if (off >= 1 && off <= 3) {
                int feat = 208 + (off - 1) * 52 + s->trick_cards[i];
                nnue_add_row(h1, w1 + (size_t)feat * NNUE_H1);
            }
        }
        int ls_feat = 364 + (s->trick_cards[0] / 13);
        nnue_add_row(h1, w1 + (size_t)ls_feat * NNUE_H1);
    }
    if (s->hearts_broken) {
        nnue_add_row(h1, w1 + (size_t)374 * NNUE_H1);
    }

    /* 3. Dense scalars (only 6 floats, skipping zeros!) */
    const float inv26 = 1.0f / 26.0f;
    for (int off = 0; off < 4; off++) {
        uint8_t sc = s->scores[(ref + off) & 3];
        if (sc > 0) {
            nnue_add_scaled_row(h1, w1 + (size_t)(368 + off) * NNUE_H1, (float)sc * inv26);
        }
    }
    if (s->trick_index > 0) {
        nnue_add_scaled_row(h1, w1 + (size_t)372 * NNUE_H1, (float)((double)s->trick_index / 12.0));
    }
    if (s->trick_len > 0) {
        nnue_add_scaled_row(h1, w1 + (size_t)373 * NNUE_H1, (float)((double)s->trick_len / 3.0));
    }

    /* ReLU on h1 */
    for (int j = 0; j < NNUE_H1; j++) {
        if (h1[j] < 0.0f) h1[j] = 0.0f;
    }

    /* Layer 2: 64 -> 64 ReLU */
    float h2[NNUE_H2];
    for (int i = 0; i < NNUE_H2; i++) {
        const float *row = w2 + (size_t)i * NNUE_H1;
        float sum = b2[i];
        for (int j = 0; j < NNUE_H1; j++) {
            sum += row[j] * h1[j];
        }
        h2[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    /* Output Layer: 64 -> 4 (un-rotate relative seats back to absolute 0..3) */
    for (int off = 0; off < 4; off++) {
        const float *row = w3 + (size_t)off * NNUE_H2;
        float sum = b3[off];
        for (int j = 0; j < NNUE_H2; j++) {
            sum += row[j] * h2[j];
        }
        if (sum < 0.0f) sum = 0.0f;
        if (sum > 1.0f) sum = 1.0f;
        out_scores_norm[(ref + off) & 3] = (double)sum;
    }
}

/* Exposed parity check helper: evaluate one EnvState using sparse NNUE */
void c_nnue_eval_batch(const EnvState *envs, int n, const float *w, float *out_preds_rel) {
    for (int i = 0; i < n; i++) {
        double abs_sc[4];
        nnue_eval_scores(&envs[i], w, abs_sc);
        int ref = envs[i].current_player;
        for (int off = 0; off < 4; off++) {
            out_preds_rel[i * 4 + off] = (float)abs_sc[(ref + off) & 3];
        }
    }
}

/* Pure-C 286-Combo Passing using NNUE over `num_worlds` determinized deals (~2-3 ms!) */
int c_nnue_pass_plan(
    const ObsInput *obs,
    const float *w,
    int num_worlds,
    int32_t out_best_three[3],
    uint64_t seed
) {
    uint64_t my_h = obs->my_hand;
    if (__builtin_popcountll(my_h) != 13) return 0;

    uint8_t cards[13];
    uint64_t tmp = my_h;
    for (int i = 0; i < 13; i++) {
        cards[i] = (uint8_t)__builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
    }

    /* Enumerate all C(13, 3) = 286 pass masks */
    uint64_t combo_masks[286];
    uint8_t combo_cards[286][3];
    int nc = 0;
    for (int i = 0; i < 13; i++) {
        for (int j = i + 1; j < 13; j++) {
            for (int k = j + 1; k < 13; k++) {
                combo_masks[nc] = (1ULL << cards[i]) | (1ULL << cards[j]) | (1ULL << cards[k]);
                combo_cards[nc][0] = cards[i];
                combo_cards[nc][1] = cards[j];
                combo_cards[nc][2] = cards[k];
                nc++;
            }
        }
    }

    double totals[286];
    memset(totals, 0, sizeof(totals));

    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);
    const int me = obs->player;
    const int p_dir = obs->pass_direction;

    EnvState base, sim;
    for (int wi = 0; wi < num_worlds; wi++) {
        if (!determinize_one(obs, &spec, &base, &r)) continue;

        /* Opponents pass 3 random cards in this sampled world (fixed across all 286 combos -> paired!) */
        uint64_t opp_pass[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            uint64_t h = base.hands[p];
            uint64_t pk = 0ULL;
            for (int k = 0; k < 3; k++) {
                uint64_t rem = h & ~pk;
                int cnt = __builtin_popcountll(rem);
                int mv = pick_kth_bit(rem, (int)rng_bound(&r, (uint32_t)cnt));
                pk |= (1ULL << mv);
            }
            opp_pass[p] = pk;
        }
        int src_for_me = (me - p_dir) & 3;
        int dst_from_me = (me + p_dir) & 3;

        /* Pre-apply opponent swaps (leaving only me <-> dst_from_me dependent on combo) */
        uint64_t pre_hands[4];
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            int src = (p - p_dir) & 3;
            uint64_t recv = (src == me) ? 0ULL : opp_pass[src];
            pre_hands[p] = (base.hands[p] & ~opp_pass[p]) | recv;
        }
        uint64_t my_recv = opp_pass[src_for_me];

        memset(&sim, 0, sizeof(EnvState));
        sim.moon_shooter = -1;

        for (int ci = 0; ci < 286; ci++) {
            uint64_t my_p = combo_masks[ci];
            for (int p = 0; p < 4; p++) sim.hands[p] = pre_hands[p];
            sim.hands[me] = (my_h & ~my_p) | my_recv;
            sim.hands[dst_from_me] |= my_p;

            int starter = 0;
            for (int p = 0; p < 4; p++) {
                if (sim.hands[p] & (1ULL << TWO_OF_CLUBS)) {
                    starter = p;
                    break;
                }
            }
            sim.current_player = (uint8_t)starter;
            sim.trick_leader = (uint8_t)starter;

            double pred[4];
            nnue_eval_scores(&sim, w, pred);
            totals[ci] += pred[me];
        }
    }

    int best_ci = 0;
    for (int ci = 1; ci < 286; ci++) {
        if (totals[ci] < totals[best_ci]) best_ci = ci;
    }
    out_best_three[0] = combo_cards[best_ci][0];
    out_best_three[1] = combo_cards[best_ci][1];
    out_best_three[2] = combo_cards[best_ci][2];
    return 1;
}

/* Pure-C Single-Observer IS-MCTS with 300ns Sparse NNUE Leaf Evaluation (Zero Random Rollouts!) */
int c_ismcts_nnue_act(
    const ObsInput *obs,
    const float *w,
    int num_iterations,
    double exploration,
    double rollout_blend,
    int endgame_trick,
    int endgame_worlds,
    uint64_t seed
) {
    if (endgame_trick < HAND_SIZE && obs->trick_index >= endgame_trick) {
        int ew = (endgame_worlds > 0) ? endgame_worlds : 32;
        return c_pimc_maxn_act(obs, ew, 0, 60000, seed);
    }

    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState sim;
    if (!determinize_one(obs, &spec, &sim, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&sim);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int max_nodes = num_iterations + 64;
    MCTSNode *pool = (MCTSNode *)malloc((size_t)max_nodes * sizeof(MCTSNode));
    if (!pool) return __builtin_ctzll(root_legal);

    pool[0].parent = -1;
    pool[0].first_child = -1;
    pool[0].next_sibling = -1;
    pool[0].child_mask = 0ULL;
    pool[0].total_reward = 0.0;
    pool[0].visits = 0;
    pool[0].availability = 0;
    pool[0].move = 255;
    pool[0].player_just_moved = 255;
    int num_nodes = 1;

    rng_seed(&r, seed);
    const double inv_max = 1.0 / (double)MAX_HAND_POINTS;

    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_one(obs, &spec, &sim, &r)) continue;
        int node_idx = 0;

        /* 1. Selection */
        while (!sim.done) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) break;

            int best_idx = -1;
            double best_score = -1e18;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                MCTSNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    ch->availability++;
                    double mean = ch->total_reward / (double)ch->visits;
                    double bonus = exploration * sqrt(log((double)ch->availability) / (double)ch->visits);
                    double score = mean + bonus;
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (best_idx < 0) break;
            node_idx = best_idx;
            env_step_one(&sim, pool[node_idx].move);
        }

        /* 2. Expansion */
        if (!sim.done && num_nodes < max_nodes) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) {
                int cnt = __builtin_popcountll(untried);
                int mv = (cnt == 1) ? __builtin_ctzll(untried)
                                    : pick_kth_bit(untried, (int)rng_bound(&r, (uint32_t)cnt));
                uint8_t mover = sim.current_player;
                env_step_one(&sim, mv);

                int child_idx = num_nodes++;
                MCTSNode *ch = &pool[child_idx];
                ch->parent = node_idx;
                ch->first_child = -1;
                ch->next_sibling = pool[node_idx].first_child;
                ch->child_mask = 0ULL;
                ch->total_reward = 0.0;
                ch->visits = 0;
                ch->availability = 0;
                ch->move = (uint8_t)mv;
                ch->player_just_moved = mover;

                pool[node_idx].first_child = child_idx;
                pool[node_idx].child_mask |= (1ULL << mv);

                for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                    if ((lm >> pool[ci].move) & 1ULL) {
                        pool[ci].availability++;
                    }
                }
                node_idx = child_idx;
            }
        }

        /* 3. Instant ~300ns Sparse NNUE Leaf Evaluation (optional blend with rollout) */
        double rewards[4];
        if (sim.done) {
            for (int p = 0; p < 4; p++) {
                rewards[p] = 1.0 - ((double)sim.scores[p] * inv_max);
            }
        } else {
            double pred[4];
            nnue_eval_scores(&sim, w, pred);
            if (rollout_blend > 1e-6) {
                while (!sim.done) {
                    uint64_t lm = legal_mask_u64(&sim);
                    int cnt = __builtin_popcountll(lm);
                    int mv = (cnt == 1) ? __builtin_ctzll(lm)
                                        : pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
                    env_step_one(&sim, mv);
                }
                double wb = rollout_blend;
                double wn = 1.0 - wb;
                for (int p = 0; p < 4; p++) {
                    double r_roll = 1.0 - ((double)sim.scores[p] * inv_max);
                    double r_nnue = 1.0 - pred[p];
                    rewards[p] = wn * r_nnue + wb * r_roll;
                }
            } else {
                for (int p = 0; p < 4; p++) {
                    rewards[p] = 1.0 - pred[p];
                }
            }
        }

        /* 4. Backpropagation */
        while (node_idx != -1) {
            MCTSNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) {
                nd->total_reward += rewards[nd->player_just_moved];
            }
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        MCTSNode *ch = &pool[ci];
        if (((root_legal >> ch->move) & 1ULL) && ch->visits > best_visits) {
            best_visits = ch->visits;
            best_move = ch->move;
        }
    }

    free(pool);
    return best_move;
}

/* Helper to build an ObsInput directly from a ground-truth EnvState inside C self-play */
static inline void obs_from_env(const EnvState *s, int p, ObsInput *obs) {
    memset(obs, 0, sizeof(ObsInput));
    obs->my_hand = s->hands[p];
    obs->played = s->played;
    for (int i = 0; i < 4; i++) {
        obs->completed_by[i] = s->completed_by[i];
        obs->hand_sizes[i] = (uint8_t)__builtin_popcountll(s->hands[i]);
        obs->scores[i] = s->scores[i];
        obs->voids[i] = s->voids[i];
    }
    for (int i = 0; i < s->trick_len; i++) {
        obs->trick_players[i] = s->trick_players[i];
        obs->trick_cards[i] = s->trick_cards[i];
    }
    obs->player = (uint8_t)p;
    obs->trick_leader = s->trick_leader;
    obs->trick_index = s->trick_index;
    obs->trick_len = s->trick_len;
    obs->hearts_broken = s->hearts_broken;
    obs->phase = s->phase;
    obs->pass_direction = s->pass_direction;
    if (s->phase == 0 && s->pass_direction != 0 && s->passed_cards[p] != 0ULL) {
        obs->pinned_mask = s->passed_cards[p];
        obs->pinned_seat = (int8_t)((p + s->pass_direction) & 3);
    } else {
        obs->pinned_seat = -1;
    }
}

/*
 * Fast Pure-C NNUE Bootstrap Data Generator:
 *   mode == 0: plays hands using FlatMC(param) (fast non-random Round-0 seed!)
 *   mode == 1: plays hands using IS-MCTS(NNUE, N=param) + 286-combo NNUE passing!
 * Records (NNUE_IN=376 features, 4-player relative final scores) at Trick 0..11
 * (including Trick 0 with extra weight so NNUE learns sharp 13-card passing eval!).
 */
void c_generate_nnue_data(
    int n_hands,
    int mode,
    int param,
    const float *w,
    double explore_eps,
    uint64_t seed,
    float *out_x,
    float *out_y,
    int32_t *out_count
) {
    Rng r;
    rng_seed(&r, seed);
    const float inv26 = 1.0f / 26.0f;
    const uint64_t eps_thresh = (uint64_t)(explore_eps * 1024.0);
    ObsInput dummy_obs;
    memset(&dummy_obs, 0, sizeof(dummy_obs));

    int32_t total = 0;
    float h_x[64 * NNUE_IN];
    int32_t h_ref[64];

    for (int h = 0; h < n_hands; h++) {
        EnvState s;
        env_reset_one(&s, &r);
        int pd = h & 3;
        s.pass_direction = (uint8_t)pd;

        /* Execute passing phase (random in mode 0, NNUE 286-combo with 20% random explore in mode 1) */
        if (pd != 0) {
            s.phase = 1;
            s.current_player = 0;
            s.trick_leader = 0;
            uint64_t pass_masks[4];
            for (int p = 0; p < 4; p++) {
                if (mode >= 1 && w != NULL && (rng_next(&r) & 1023ULL) >= 205ULL) {
                    ObsInput obs;
                    obs_from_env(&s, p, &obs);
                    int32_t best3[3];
                    if (c_nnue_pass_plan(&obs, w, 12, best3, rng_next(&r))) {
                        pass_masks[p] = (1ULL << best3[0]) | (1ULL << best3[1]) | (1ULL << best3[2]);
                        continue;
                    }
                }
                uint64_t hh = s.hands[p];
                uint64_t pk = 0ULL;
                for (int k = 0; k < 3; k++) {
                    uint64_t rem = hh & ~pk;
                    int cnt = __builtin_popcountll(rem);
                    pk |= (1ULL << pick_kth_bit(rem, (int)rng_bound(&r, (uint32_t)cnt)));
                }
                pass_masks[p] = pk;
            }
            for (int p = 0; p < 4; p++) s.pending_pass[p] = pass_masks[p];
            env_finish_pass_swap(&s);
        }

        int n_rec = 0;
        /* Record Trick 0 from all 4 rotational perspectives (4x sharper 286-combo pass eval!) */
        for (int rp = 0; rp < 4; rp++) {
            nnue_encode_dense(&s, rp, h_x + (size_t)n_rec * NNUE_IN);
            h_ref[n_rec] = rp;
            n_rec++;
        }

        while (!s.done) {
            uint64_t lm = legal_mask_u64(&s);
            int cnt = __builtin_popcountll(lm);
            int p = s.current_player;
            int mv;
            if (cnt == 1) {
                mv = __builtin_ctzll(lm);
            } else if ((rng_next(&r) & 1023ULL) < eps_thresh) {
                mv = pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
            } else if (mode == 0) {
                mv = pick_flatmc_move(&s, &dummy_obs, param, 0, &r);
            } else {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                int eg_trick = (mode == 2) ? 9 : 13;
                mv = c_ismcts_nnue_act(&obs, w, param, 0.35, 0.0, eg_trick, 8, rng_next(&r));
                if (mv < 0) mv = __builtin_ctzll(lm);
            }

            /* Record trick boundaries + non-forced mid-trick states */
            if (n_rec < 64 && (s.trick_len == 0 || cnt > 1)) {
                nnue_encode_dense(&s, p, h_x + (size_t)n_rec * NNUE_IN);
                h_ref[n_rec] = p;
                n_rec++;
            }
            env_step_one(&s, mv);
        }

        for (int i = 0; i < n_rec; i++) {
            int ref = h_ref[i];
            memcpy(out_x + (size_t)total * NNUE_IN, h_x + (size_t)i * NNUE_IN, NNUE_IN * sizeof(float));
            float *ty = out_y + (size_t)total * 4;
            for (int off = 0; off < 4; off++) {
                ty[off] = (float)s.scores[(ref + off) & 3] * inv26;
            }
            total++;
        }
    }

    *out_count = total;
}

/* ============================================================================
 * Level 6: Pure-C Sparse NNUE-PV (True Mini-AlphaZero in C: Policy + Value + PUCT)
 *
 * 100% general hidden-info AlphaZero pattern:
 *   - Value Net (V): 376 -> 128 ReLU -> 64 ReLU -> 4  (omniscient determinized leaf + 286-pass)
 *   - Policy Net (P): 289 -> 128 ReLU -> 64 ReLU -> 52 (pure imperfect-info prior for PUCT + solo play!)
 *   - PUCT Selection with sibling-relative FPU (KataGo/Leela style) + optional root Dirichlet noise
 *   - AlphaGo leaf blend (NNUE-V + fast rollout) + exact PIMC-Max^n endgame solver!
 * ============================================================================ */

#define PV_V_IN  376
#define PV_P_IN  289
#define PV_H1    128
#define PV_H2    64
#define PV_V_OUT 4
#define PV_P_OUT 52

#define PV_V_FLOATS (PV_V_IN * PV_H1 + PV_H1 + PV_H2 * PV_H1 + PV_H2 + PV_V_OUT * PV_H2 + PV_V_OUT)
#define PV_P_FLOATS (PV_P_IN * PV_H1 + PV_H1 + PV_H2 * PV_H1 + PV_H2 + PV_P_OUT * PV_H2 + PV_P_OUT)

int c_pv_v_floats(void) { return PV_V_FLOATS; }
int c_pv_p_floats(void) { return PV_P_FLOATS; }

static inline void pv_add_row128(float * __restrict acc, const float * __restrict row) {
    for (int j = 0; j < PV_H1; j++) acc[j] += row[j];
}

static inline void pv_add_scaled128(float * __restrict acc, const float * __restrict row, float scale) {
    for (int j = 0; j < PV_H1; j++) acc[j] += scale * row[j];
}

/* Sparse bitboard forward pass for 128x64 Omniscient Value Net -> abs scores[0..3] in [0, 1] */
static inline void pv_eval_value(const EnvState *s, const float * __restrict wv, double out_abs[4]) {
    const float *w1 = wv;
    const float *b1 = w1 + PV_V_IN * PV_H1;
    const float *w2 = b1 + PV_H1;
    const float *b2 = w2 + PV_H2 * PV_H1;
    const float *w3 = b2 + PV_H2;
    const float *b3 = w3 + PV_V_OUT * PV_H2;

    int ref = s->current_player;
    float h1[PV_H1];
    memcpy(h1, b1, PV_H1 * sizeof(float));

    for (int off = 0; off < 4; off++) {
        uint64_t m = s->hands[(ref + off) & 3];
        const float *base = w1 + (size_t)(off * 52) * PV_H1;
        while (m) {
            int c = __builtin_ctzll(m);
            m &= (m - 1ULL);
            pv_add_row128(h1, base + (size_t)c * PV_H1);
        }
    }
    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            int off = ((int)s->trick_players[i] - ref) & 3;
            if (off >= 1 && off <= 3) {
                int feat = 208 + (off - 1) * 52 + s->trick_cards[i];
                pv_add_row128(h1, w1 + (size_t)feat * PV_H1);
            }
        }
        pv_add_row128(h1, w1 + (size_t)(364 + (s->trick_cards[0] / 13)) * PV_H1);
    }
    if (s->hearts_broken) pv_add_row128(h1, w1 + (size_t)374 * PV_H1);

    const float inv26 = 1.0f / 26.0f;
    for (int off = 0; off < 4; off++) {
        uint8_t sc = s->scores[(ref + off) & 3];
        if (sc > 0) pv_add_scaled128(h1, w1 + (size_t)(368 + off) * PV_H1, (float)sc * inv26);
    }
    if (s->trick_index > 0) pv_add_scaled128(h1, w1 + (size_t)372 * PV_H1, (float)((double)s->trick_index / 12.0));
    if (s->trick_len > 0) pv_add_scaled128(h1, w1 + (size_t)373 * PV_H1, (float)((double)s->trick_len / 3.0));

    for (int j = 0; j < PV_H1; j++) {
        if (h1[j] < 0.0f) h1[j] = 0.0f;
    }

    float h2[PV_H2];
    for (int i = 0; i < PV_H2; i++) {
        const float *row = w2 + (size_t)i * PV_H1;
        float sum = b2[i];
        for (int j = 0; j < PV_H1; j++) sum += row[j] * h1[j];
        h2[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    for (int off = 0; off < 4; off++) {
        const float *row = w3 + (size_t)off * PV_H2;
        float sum = b3[off];
        for (int j = 0; j < PV_H2; j++) sum += row[j] * h2[j];
        if (sum < 0.0f) sum = 0.0f;
        if (sum > 1.0f) sum = 1.0f;
        out_abs[(ref + off) & 3] = (double)sum;
    }
}

/* Sparse bitboard forward pass for 128x64 Imperfect-Info Policy Net -> masked softmax probs over `lm` */
static inline void pv_eval_policy_probs(
    const EnvState *s,
    int player,
    uint64_t lm,
    const float * __restrict wp,
    float out_probs[52]
) {
    if (wp == NULL) {
        int cnt = __builtin_popcountll(lm);
        float u = (cnt > 0) ? (1.0f / (float)cnt) : 0.0f;
        uint64_t t = lm;
        while (t) {
            int c = __builtin_ctzll(t);
            t &= (t - 1ULL);
            out_probs[c] = u;
        }
        return;
    }

    const float *w1 = wp;
    const float *b1 = w1 + PV_P_IN * PV_H1;
    const float *w2 = b1 + PV_H1;
    const float *b2 = w2 + PV_H2 * PV_H1;
    const float *w3 = b2 + PV_H2;
    const float *b3 = w3 + PV_P_OUT * PV_H2;

    float h1[PV_H1];
    memcpy(h1, b1, PV_H1 * sizeof(float));

    /* [0:52] my_hand, [52:104] played */
    uint64_t m = s->hands[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv_add_row128(h1, w1 + (size_t)c * PV_H1);
    }
    m = s->played;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv_add_row128(h1, w1 + (size_t)(52 + c) * PV_H1);
    }
    /* [104:156] current trick, [156:160] led_suit */
    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            pv_add_row128(h1, w1 + (size_t)(104 + s->trick_cards[i]) * PV_H1);
        }
        pv_add_row128(h1, w1 + (size_t)(156 + (s->trick_cards[0] / 13)) * PV_H1);
    }
    /* [160:167] progress, pos, hearts_broken, scores */
    if (s->trick_index > 0) pv_add_scaled128(h1, w1 + (size_t)160 * PV_H1, (float)((double)s->trick_index / 12.0));
    if (s->trick_len > 0) pv_add_scaled128(h1, w1 + (size_t)161 * PV_H1, (float)((double)s->trick_len / 3.0));
    if (s->hearts_broken) pv_add_row128(h1, w1 + (size_t)162 * PV_H1);

    const float inv26 = 1.0f / 26.0f;
    for (int off = 0; off < 4; off++) {
        uint8_t sc = s->scores[(player + off) & 3];
        if (sc > 0) pv_add_scaled128(h1, w1 + (size_t)(163 + off) * PV_H1, (float)sc * inv26);
    }
    /* [167:179] opponent voids */
    for (int opp = 0; opp < 3; opp++) {
        uint8_t vd = s->voids[(player + opp + 1) & 3];
        if (vd) {
            for (int su = 0; su < 4; su++) {
                if (vd & (1u << su)) {
                    pv_add_row128(h1, w1 + (size_t)(167 + opp * 4 + su) * PV_H1);
                }
            }
        }
    }
    /* [179:231] pending_pass or passed_cards, [231:283] received_cards */
    m = (s->phase == 1) ? s->pending_pass[player] : s->passed_cards[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv_add_row128(h1, w1 + (size_t)(179 + c) * PV_H1);
    }
    m = s->received_cards[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv_add_row128(h1, w1 + (size_t)(231 + c) * PV_H1);
    }
    /* [283:287] pass_direction, [287] phase, [288] pending_frac */
    if (s->pass_direction < 4) pv_add_row128(h1, w1 + (size_t)(283 + s->pass_direction) * PV_H1);
    if (s->phase == 1) {
        pv_add_row128(h1, w1 + (size_t)287 * PV_H1);
        int pc = __builtin_popcountll(s->pending_pass[player]);
        if (pc > 0) pv_add_scaled128(h1, w1 + (size_t)288 * PV_H1, (float)((double)pc / 3.0));
    }

    for (int j = 0; j < PV_H1; j++) {
        if (h1[j] < 0.0f) h1[j] = 0.0f;
    }

    float h2[PV_H2];
    for (int i = 0; i < PV_H2; i++) {
        const float *row = w2 + (size_t)i * PV_H1;
        float sum = b2[i];
        for (int j = 0; j < PV_H1; j++) sum += row[j] * h1[j];
        h2[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    /* Compute logits ONLY for legal cards in `lm` -> super fast! */
    int cands[13];
    float logits[13];
    int n_c = 0;
    float max_l = -1e30f;
    uint64_t t = lm;
    while (t) {
        int c = __builtin_ctzll(t);
        t &= (t - 1ULL);
        const float *row = w3 + (size_t)c * PV_H2;
        float sum = b3[c];
        for (int j = 0; j < PV_H2; j++) sum += row[j] * h2[j];
        cands[n_c] = c;
        logits[n_c] = sum;
        if (sum > max_l) max_l = sum;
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

/* Parity check helpers for PV_V and PV_P */
void c_pv_eval_v_batch(const EnvState *envs, int n, const float *wv, float *out_rel) {
    for (int i = 0; i < n; i++) {
        double abs_sc[4];
        pv_eval_value(&envs[i], wv, abs_sc);
        int ref = envs[i].current_player;
        for (int off = 0; off < 4; off++) out_rel[i * 4 + off] = (float)abs_sc[(ref + off) & 3];
    }
}

void c_pv_eval_p_batch(const EnvState *envs, int n, const float *wp, float *out_probs) {
    memset(out_probs, 0, (size_t)n * 52 * sizeof(float));
    for (int i = 0; i < n; i++) {
        uint64_t lm = legal_mask_u64(&envs[i]);
        pv_eval_policy_probs(&envs[i], envs[i].current_player, lm, wp, out_probs + (size_t)i * 52);
    }
}

/* Pure-C 286-Combo Passing using wider 128x64 NNUE-V */
int c_pv_pass_plan(
    const ObsInput *obs,
    const float *wv,
    int num_worlds,
    int32_t out_best_three[3],
    uint64_t seed
) {
    uint64_t my_h = obs->my_hand;
    if (__builtin_popcountll(my_h) != 13) return 0;

    uint8_t cards[13];
    uint64_t tmp = my_h;
    for (int i = 0; i < 13; i++) {
        cards[i] = (uint8_t)__builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
    }

    uint64_t combo_masks[286];
    uint8_t combo_cards[286][3];
    int nc = 0;
    for (int i = 0; i < 13; i++) {
        for (int j = i + 1; j < 13; j++) {
            for (int k = j + 1; k < 13; k++) {
                combo_masks[nc] = (1ULL << cards[i]) | (1ULL << cards[j]) | (1ULL << cards[k]);
                combo_cards[nc][0] = cards[i];
                combo_cards[nc][1] = cards[j];
                combo_cards[nc][2] = cards[k];
                nc++;
            }
        }
    }

    double totals[286];
    memset(totals, 0, sizeof(totals));

    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);
    const int me = obs->player;
    const int p_dir = obs->pass_direction;

    EnvState base, sim;
    for (int wi = 0; wi < num_worlds; wi++) {
        if (!determinize_one(obs, &spec, &base, &r)) continue;

        uint64_t opp_pass[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            uint64_t h = base.hands[p];
            uint64_t pk = 0ULL;
            for (int k = 0; k < 3; k++) {
                uint64_t rem = h & ~pk;
                int cnt = __builtin_popcountll(rem);
                pk |= (1ULL << pick_kth_bit(rem, (int)rng_bound(&r, (uint32_t)cnt)));
            }
            opp_pass[p] = pk;
        }
        int src_for_me = (me - p_dir) & 3;
        int dst_from_me = (me + p_dir) & 3;

        uint64_t pre_hands[4];
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            int src = (p - p_dir) & 3;
            uint64_t recv = (src == me) ? 0ULL : opp_pass[src];
            pre_hands[p] = (base.hands[p] & ~opp_pass[p]) | recv;
        }
        uint64_t my_recv = opp_pass[src_for_me];

        memset(&sim, 0, sizeof(EnvState));
        sim.moon_shooter = -1;

        for (int ci = 0; ci < 286; ci++) {
            uint64_t my_p = combo_masks[ci];
            for (int p = 0; p < 4; p++) sim.hands[p] = pre_hands[p];
            sim.hands[me] = (my_h & ~my_p) | my_recv;
            sim.hands[dst_from_me] |= my_p;

            int starter = 0;
            for (int p = 0; p < 4; p++) {
                if (sim.hands[p] & (1ULL << TWO_OF_CLUBS)) { starter = p; break; }
            }
            sim.current_player = (uint8_t)starter;
            sim.trick_leader = (uint8_t)starter;

            double pred[4];
            pv_eval_value(&sim, wv, pred);
            totals[ci] += pred[me];
        }
    }

    int best_ci = 0;
    for (int ci = 1; ci < 286; ci++) {
        if (totals[ci] < totals[best_ci]) best_ci = ci;
    }
    out_best_three[0] = combo_cards[best_ci][0];
    out_best_three[1] = combo_cards[best_ci][1];
    out_best_three[2] = combo_cards[best_ci][2];
    return 1;
}

/* Gamma(alpha=0.5) / rough Dirichlet noise sampler for AlphaZero root exploration */
static inline double sample_exp1(Rng *r) {
    double u = ((double)(rng_next(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(u);
}

typedef struct {
    int32_t parent;
    int32_t first_child;
    int32_t next_sibling;
    uint64_t child_mask;
    double total_reward;
    float prior;
    int32_t visits;
    uint8_t move;
    uint8_t player_just_moved;
    uint8_t expanded;
} PUCTNode;

/*
 * Pure-C Mini-AlphaZero PUCT IS-MCTS:
 *   - Policy Prior (NNUE-P) guides PUCT with KataGo sibling-relative FPU
 *   - Value Net (NNUE-V) + AlphaGo rollout blend evaluates leaves (~700 ns)
 *   - Exact PIMC-Max^n solves endgame Tricks >= endgame_trick
 *   - Optionally writes normalized root visit distribution into `out_root_pi[52]`!
 */
static int c_puct_nnue_core(
    const ObsInput *obs,
    const float *wv,
    const float *wp,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    double rollout_blend,
    double dirichlet_eps,
    int endgame_trick,
    int endgame_worlds,
    uint64_t seed,
    float *out_root_pi,
    uint64_t my_passed_mask,
    uint64_t my_received_mask
) {
    if (endgame_trick < HAND_SIZE && obs->trick_index >= endgame_trick && out_root_pi == NULL) {
        int ew = (endgame_worlds > 0) ? endgame_worlds : 32;
        return c_pimc_maxn_act(obs, ew, 0, 60000, seed);
    }

    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState sim;
    if (!determinize_one(obs, &spec, &sim, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&sim);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) {
        int mv = root_legal ? __builtin_ctzll(root_legal) : -1;
        if (out_root_pi && mv >= 0) {
            memset(out_root_pi, 0, 52 * sizeof(float));
            out_root_pi[mv] = 1.0f;
        }
        return mv;
    }

    /* Pool capacity: each expansion creates up to ~5 lazy children on average */
    int max_nodes = num_iterations * 6 + 64;
    PUCTNode *pool = (PUCTNode *)malloc((size_t)max_nodes * sizeof(PUCTNode));
    if (!pool) return __builtin_ctzll(root_legal);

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
    int num_nodes = 1;

    /* Pre-expand ALL legal root moves ONCE using NNUE-P (zero leakage, exact imperfect info!) */
    sim.passed_cards[obs->player] = my_passed_mask;
    sim.received_cards[obs->player] = my_received_mask;
    sim.pass_direction = obs->pass_direction;
    float root_probs[52];
    pv_eval_policy_probs(&sim, obs->player, root_legal, wp, root_probs);

    if (dirichlet_eps > 1e-6 && n_legal > 1) {
        double noise[13];
        int rcards[13];
        double n_sum = 0.0;
        uint64_t t = root_legal;
        for (int i = 0; i < n_legal; i++) {
            rcards[i] = __builtin_ctzll(t);
            t &= (t - 1ULL);
            /* Gamma(1) = Exp(1) gives clean flat Dirichlet(1) root exploration */
            noise[i] = sample_exp1(&r);
            n_sum += noise[i];
        }
        double inv_ns = 1.0 / n_sum;
        for (int i = 0; i < n_legal; i++) {
            int c = rcards[i];
            root_probs[c] = (float)((1.0 - dirichlet_eps) * root_probs[c] + dirichlet_eps * (noise[i] * inv_ns));
        }
    }

    uint64_t rt = root_legal;
    while (rt) {
        int c = __builtin_ctzll(rt);
        rt &= (rt - 1ULL);
        int ci = num_nodes++;
        PUCTNode *ch = &pool[ci];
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

    rng_seed(&r, seed ^ 0x9e3779b97f4a7c15ULL);
    const double inv_max = 1.0 / (double)MAX_HAND_POINTS;

    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_one(obs, &spec, &sim, &r)) continue;
        sim.passed_cards[obs->player] = my_passed_mask;
        sim.received_cards[obs->player] = my_received_mask;
        sim.pass_direction = obs->pass_direction;

        int node_idx = 0;

        /* 1. PUCT Selection down expanded nodes */
        while (!sim.done && pool[node_idx].expanded) {
            uint64_t lm = legal_mask_u64(&sim);
            if (!lm) break;

            /* Lazily attach any legal move in THIS determinization not yet in child_mask */
            uint64_t missing = lm & ~pool[node_idx].child_mask;
            if (missing && num_nodes + 13 < max_nodes) {
                float probs[52];
                pv_eval_policy_probs(&sim, sim.current_player, lm, wp, probs);
                uint64_t mt = missing;
                while (mt) {
                    int mv = __builtin_ctzll(mt);
                    mt &= (mt - 1ULL);
                    int ci = num_nodes++;
                    PUCTNode *ch = &pool[ci];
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

            /* Compute legal visit sum, prior sum, and sibling-relative FPU */
            int legal_visits = 0;
            double legal_prior_sum = 0.0;
            double visited_q_sum = 0.0;
            int visited_cnt = 0;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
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
                ? (visited_q_sum / (double)visited_cnt - fpu_reduction)
                : 0.75;
            double sqrt_n = sqrt((double)(legal_visits + 1));
            double inv_p = (legal_prior_sum > 1e-9) ? (1.0 / legal_prior_sum) : 1.0;

            int best_idx = -1;
            double best_score = -1e18;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    double q = (ch->visits > 0) ? (ch->total_reward / (double)ch->visits) : fpu_val;
                    double p_norm = (double)ch->prior * inv_p;
                    double score = q + c_puct * p_norm * sqrt_n / (1.0 + (double)ch->visits);
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (best_idx < 0) break;
            node_idx = best_idx;
            env_step_one(&sim, pool[node_idx].move);
            if (pool[node_idx].visits == 0) break; /* Unvisited child -> evaluate leaf! */
        }

        /* 2. Expand newly reached internal leaf if space permits */
        if (!sim.done && !pool[node_idx].expanded && num_nodes + 13 < max_nodes) {
            uint64_t lm = legal_mask_u64(&sim);
            float probs[52];
            pv_eval_policy_probs(&sim, sim.current_player, lm, wp, probs);
            uint64_t mt = lm;
            while (mt) {
                int mv = __builtin_ctzll(mt);
                mt &= (mt - 1ULL);
                int ci = num_nodes++;
                PUCTNode *ch = &pool[ci];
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

        /* 3. Leaf Evaluation: 128x64 Sparse NNUE-V + AlphaGo rollout blend */
        double rewards[4];
        if (sim.done) {
            for (int p = 0; p < 4; p++) rewards[p] = 1.0 - ((double)sim.scores[p] * inv_max);
        } else {
            double pred[4];
            pv_eval_value(&sim, wv, pred);
            if (rollout_blend > 1e-6) {
                while (!sim.done) {
                    uint64_t lm = legal_mask_u64(&sim);
                    int cnt = __builtin_popcountll(lm);
                    int mv = (cnt == 1) ? __builtin_ctzll(lm)
                                        : pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
                    env_step_one(&sim, mv);
                }
                double wb = rollout_blend;
                double wn = 1.0 - wb;
                for (int p = 0; p < 4; p++) {
                    rewards[p] = wn * (1.0 - pred[p]) + wb * (1.0 - ((double)sim.scores[p] * inv_max));
                }
            } else {
                for (int p = 0; p < 4; p++) rewards[p] = 1.0 - pred[p];
            }
        }

        /* 4. Backpropagation */
        while (node_idx != -1) {
            PUCTNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) {
                nd->total_reward += rewards[nd->player_just_moved];
            }
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    int total_v = 0;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        PUCTNode *ch = &pool[ci];
        if ((root_legal >> ch->move) & 1ULL) {
            total_v += ch->visits;
            if (ch->visits > best_visits) {
                best_visits = ch->visits;
                best_move = ch->move;
            }
        }
    }

    if (out_root_pi != NULL) {
        memset(out_root_pi, 0, 52 * sizeof(float));
        if (total_v > 0) {
            float inv_tv = 1.0f / (float)total_v;
            for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
                if ((root_legal >> ch->move) & 1ULL) {
                    out_root_pi[ch->move] = (float)ch->visits * inv_tv;
                }
            }
        } else {
            out_root_pi[best_move] = 1.0f;
        }
    }

    free(pool);
    return best_move;
}

int c_puct_nnue_act(
    const ObsInput *obs,
    const float *wv,
    const float *wp,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    double rollout_blend,
    int endgame_trick,
    int endgame_worlds,
    uint64_t my_passed_mask,
    uint64_t my_received_mask,
    uint64_t seed
) {
    return c_puct_nnue_core(
        obs, wv, wp, num_iterations, c_puct, fpu_reduction, rollout_blend, 0.0,
        endgame_trick, endgame_worlds, seed, NULL, my_passed_mask, my_received_mask
    );
}

/* Pure-C AlphaZero Expert Iteration Self-Play Generator:
 * Records BOTH Value states (376 -> 4p scores, incl. 4x Trick-0 rotational aug)
 * AND Policy states (289 + legal_mask_52 -> MCTS visit distribution pi_52)! */
void c_generate_pv_selfplay_data(
    int n_hands,
    int num_iterations,
    const float *wv,
    const float *wp,
    double c_puct,
    double rollout_blend,
    double dirichlet_eps,
    int endgame_trick,
    uint64_t seed,
    float *out_vx,
    float *out_vy,
    int32_t *out_v_count,
    float *out_px,
    uint8_t *out_pmask,
    float *out_ppi,
    int32_t *out_p_count
) {
    Rng r;
    rng_seed(&r, seed);
    const float inv26 = 1.0f / 26.0f;

    int32_t v_total = 0;
    int32_t p_total = 0;

    float h_vx[64 * PV_V_IN];
    int32_t h_vref[64];

    for (int h = 0; h < n_hands; h++) {
        EnvState s;
        env_reset_one(&s, &r);
        int pd = h & 3;
        s.pass_direction = (uint8_t)pd;

        /* 286-combo NNUE-V passing (with 20% random combo exploration for broad Trick-0 coverage) */
        if (pd != 0) {
            s.phase = 1;
            s.current_player = 0;
            s.trick_leader = 0;
            uint64_t pass_masks[4];
            for (int p = 0; p < 4; p++) {
                if (wv != NULL && (rng_next(&r) & 1023ULL) >= 205ULL) {
                    ObsInput obs;
                    obs_from_env(&s, p, &obs);
                    int32_t best3[3];
                    if (c_pv_pass_plan(&obs, wv, 12, best3, rng_next(&r))) {
                        pass_masks[p] = (1ULL << best3[0]) | (1ULL << best3[1]) | (1ULL << best3[2]);
                        continue;
                    }
                }
                uint64_t hh = s.hands[p];
                uint64_t pk = 0ULL;
                for (int k = 0; k < 3; k++) {
                    uint64_t rem = hh & ~pk;
                    int cnt = __builtin_popcountll(rem);
                    pk |= (1ULL << pick_kth_bit(rem, (int)rng_bound(&r, (uint32_t)cnt)));
                }
                pass_masks[p] = pk;
            }
            for (int p = 0; p < 4; p++) s.pending_pass[p] = pass_masks[p];
            env_finish_pass_swap(&s);
        }

        int n_vrec = 0;
        for (int rp = 0; rp < 4; rp++) {
            nnue_encode_dense(&s, rp, h_vx + (size_t)n_vrec * PV_V_IN);
            h_vref[n_vrec] = rp;
            n_vrec++;
        }

        while (!s.done) {
            uint64_t lm = legal_mask_u64(&s);
            int cnt = __builtin_popcountll(lm);
            int p = s.current_player;
            int mv;
            if (cnt == 1) {
                mv = __builtin_ctzll(lm);
            } else if (endgame_trick < HAND_SIZE && s.trick_index >= endgame_trick) {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                mv = c_pimc_maxn_act(&obs, 8, 0, 60000, rng_next(&r));
                if (mv < 0) mv = __builtin_ctzll(lm);
            } else {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                float pi[52];
                mv = c_puct_nnue_core(
                    &obs, wv, wp, num_iterations, c_puct, 0.08, rollout_blend, dirichlet_eps,
                    13, 0, rng_next(&r), pi, s.passed_cards[p], s.received_cards[p]
                );
                if (mv < 0) mv = __builtin_ctzll(lm);

                /* Record AlphaZero Policy target (289 obs, 52 mask, 52 MCTS visit probs) */
                encode_pass_one(&s, p, out_px + (size_t)p_total * PV_P_IN);
                uint8_t *mrow = out_pmask + (size_t)p_total * 52;
                memset(mrow, 0, 52);
                uint64_t t = lm;
                while (t) {
                    int c = __builtin_ctzll(t); t &= (t - 1ULL);
                    mrow[c] = 1;
                }
                memcpy(out_ppi + (size_t)p_total * 52, pi, 52 * sizeof(float));
                p_total++;

                /* Sample proportionally to visit counts early (Tricks 0-3) for diverse opening play! */
                if (s.trick_index < 4 && (rng_next(&r) & 3ULL) == 0ULL) {
                    double u = ((double)(rng_next(&r) >> 11)) * (1.0 / 9007199254740992.0);
                    double acc = 0.0;
                    t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        acc += (double)pi[c];
                        if (u <= acc) { mv = c; break; }
                    }
                }
            }

            if (n_vrec < 64 && (s.trick_len == 0 || cnt > 1)) {
                nnue_encode_dense(&s, p, h_vx + (size_t)n_vrec * PV_V_IN);
                h_vref[n_vrec] = p;
                n_vrec++;
            }
            env_step_one(&s, mv);
        }

        for (int i = 0; i < n_vrec; i++) {
            int ref = h_vref[i];
            memcpy(out_vx + (size_t)v_total * PV_V_IN, h_vx + (size_t)i * PV_V_IN, PV_V_IN * sizeof(float));
            float *ty = out_vy + (size_t)v_total * 4;
            for (int off = 0; off < 4; off++) ty[off] = (float)s.scores[(ref + off) & 3] * inv26;
            v_total++;
        }
    }

    *out_v_count = v_total;
    *out_p_count = p_total;
}

/* ============================================================================
 * L3-Pro: Zero-ML Hearts-Specialist Engine (5 Independent Modular Upgrades)
 *   1. Fast C Bitboard Smart-Light Playouts (with 10% eps noise + optional Moon-Blocker)
 *   2. C Rollout-Verified Combo Passing (SmartV2 candidates + Smart-Light rollouts)
 *   3. Hearts Epistemic Card-Counting Determinizer (Best-of-K soft rejection)
 *   4. Hearts-Exact Fast PIMC-Max^n (Adjacent-card equiv + 0-pts cutoff + Moon-dead bound)
 *   5. Late-Match-Only (>= 75 pts) Match Utility
 * ============================================================================ */

static inline int pick_smart_light_move(
    const EnvState *s,
    int use_moon_blocker,
    Rng *r
) {
    uint64_t lm = legal_mask_u64(s);
    int cnt = __builtin_popcountll(lm);
    if (cnt <= 1) return __builtin_ctzll(lm);

    /* 10% random exploration to prevent deterministic rollout blind spots */
    if ((rng_next(r) & 1023ULL) < 102ULL) {
        return pick_kth_bit(lm, (int)rng_bound(r, (uint32_t)cnt));
    }

    int cp = s->current_player;
    int q_live = ((s->played & (1ULL << QUEEN_OF_SPADES)) == 0ULL);

    /* Optional Moon-Blocker: if one opponent has >= 14 pts and everyone else has 0 */
    int threat = -1;
    if (use_moon_blocker) {
        int tot = s->scores[0] + s->scores[1] + s->scores[2] + s->scores[3];
        if (tot >= 14) {
            for (int p = 0; p < 4; p++) {
                if (p != cp && s->scores[p] == tot) { threat = p; break; }
            }
        }
    }

    /* Case 1: Leading */
    if (s->trick_len == 0) {
        if (threat >= 0) {
            uint64_t hs = lm & SUIT_MASK[3];
            if (hs) {
                int top_h = 63 - __builtin_clzll(hs);
                if ((top_h % 13) >= 11) return top_h; /* Lead K♥/A♥ to break moon */
            }
        }
        uint64_t spades = lm & SUIT_MASK[2];
        if (q_live && spades) {
            uint64_t high_sp = s->hands[cp] & ((1ULL << 36) | (1ULL << 37) | (1ULL << 38)); /* Q/K/A♠ */
            uint64_t low_sp = spades & ~((1ULL << 36) | (1ULL << 37) | (1ULL << 38));
            if (low_sp && !high_sp) {
                return 63 - __builtin_clzll(low_sp); /* Flush Q♠ with highest low Spade */
            }
            if (high_sp && __builtin_popcountll(spades) < 4) {
                uint64_t non_sp = lm & ~SUIT_MASK[2];
                if (non_sp) lm = non_sp;
            }
        }
        /* Pick lowest rank across remaining legal suits */
        int best_c = -1, best_r = 99;
        uint64_t t = lm;
        while (t) {
            int c = __builtin_ctzll(t); t &= (t - 1ULL);
            int rk = c % 13;
            if (rk < best_r) { best_r = rk; best_c = c; }
        }
        return best_c;
    }

    int led_suit = s->trick_cards[0] / 13;
    int top_rank = s->trick_cards[0] % 13;
    int cur_winner = s->trick_players[0];
    int trick_pts = 0;
    for (int i = 0; i < s->trick_len; i++) {
        int c = s->trick_cards[i];
        if (c >= 39) trick_pts += 1;
        else if (c == QUEEN_OF_SPADES) trick_pts += 13;
        if ((c / 13) == led_suit) {
            int rk = c % 13;
            if (rk > top_rank) { top_rank = rk; cur_winner = s->trick_players[i]; }
        }
    }

    /* Case 2: Following suit */
    if ((lm & SUIT_MASK[led_suit]) == lm) {
        /* Trick 0 is guaranteed 0 points -> dump highest Club! */
        if (s->trick_index == 0) {
            return 63 - __builtin_clzll(lm);
        }
        /* Moon-Blocker: win point trick if possible to kill threat's moon! */
        if (threat >= 0 && (trick_pts > 0 || led_suit == 3)) {
            int top_c = 63 - __builtin_clzll(lm);
            if ((top_c % 13) > top_rank) return top_c;
        }
        /* 4th seat on a 0-point trick -> safely dump highest non-Q♠ card */
        if (s->trick_len == 3 && trick_pts == 0) {
            uint64_t safe = lm & ~(1ULL << QUEEN_OF_SPADES);
            if (safe) return 63 - __builtin_clzll(safe);
        }
        /* Highest card strictly under top_rank */
        int suit_base = led_suit * 13;
        uint64_t under_mask = lm & (((1ULL << top_rank) - 1ULL) << suit_base);
        if (under_mask) {
            return 63 - __builtin_clzll(under_mask);
        }
        /* Forced to overtake: lowest non-Q♠ if possible */
        if (q_live && (lm & (1ULL << QUEEN_OF_SPADES)) && cnt > 1) {
            uint64_t non_q = lm & ~(1ULL << QUEEN_OF_SPADES);
            return __builtin_ctzll(non_q);
        }
        return __builtin_ctzll(lm);
    }

    /* Case 3: Void in led suit (discarding) */
    if (threat >= 0 && cur_winner == threat) {
        /* Never feed points to moon shooter! */
        uint64_t zero_pts = lm & ~PENALTY_MASK;
        if (zero_pts) {
            int best_c = -1, best_r = -1;
            uint64_t t = zero_pts;
            while (t) {
                int c = __builtin_ctzll(t); t &= (t - 1ULL);
                int rk = c % 13;
                if (rk > best_r) { best_r = rk; best_c = c; }
            }
            return best_c;
        }
    }
    if (lm & (1ULL << QUEEN_OF_SPADES)) return QUEEN_OF_SPADES;
    if (q_live) {
        if (lm & (1ULL << 38)) return 38; /* A♠ */
        if (lm & (1ULL << 37)) return 37; /* K♠ */
    }
    uint64_t hs = lm & SUIT_MASK[3];
    if (hs) return 63 - __builtin_clzll(hs); /* Highest Heart */

    /* Highest card from shortest remaining suit (creates voids!) */
    int best_c = -1;
    int best_score = -999;
    for (int su = 0; su < 3; su++) {
        uint64_t sm = lm & SUIT_MASK[su];
        if (!sm) continue;
        int slen = __builtin_popcountll(s->hands[cp] & SUIT_MASK[su]);
        int top_c = 63 - __builtin_clzll(sm);
        int sc = (top_c % 13) * 4 - slen * 6;
        if (sc > best_score) { best_score = sc; best_c = top_c; }
    }
    return (best_c >= 0) ? best_c : (63 - __builtin_clzll(lm));
}

/* Epistemic Soft-Rejection Determinizer (Best-of-K consistent with negative evidence + pass clues) */
static int determinize_epistemic(
    const ObsInput *obs,
    const DetSpec *spec,
    const uint64_t unlikely_cards[4],
    const uint8_t likely_voids[4],
    int k_samples,
    EnvState *out,
    Rng *r
) {
    /* Keep 15% pure uniform fallback so opponent bluffs / moon traps are never 100% blind */
    if (k_samples <= 1 || (rng_next(r) & 1023ULL) < 154ULL) {
        return determinize_one(obs, spec, out, r);
    }

    int any_clue = 0;
    for (int p = 0; p < 4; p++) {
        if (p != obs->player && (unlikely_cards[p] != 0ULL || likely_voids[p] != 0)) {
            any_clue = 1;
            break;
        }
    }
    if (!any_clue) {
        return determinize_one(obs, spec, out, r);
    }

    EnvState cand;
    int best_pen = 1000000;
    int found = 0;
    for (int k = 0; k < k_samples; k++) {
        if (!determinize_one(obs, spec, &cand, r)) continue;
        int pen = 0;
        for (int p = 0; p < 4; p++) {
            if (p == obs->player) continue;
            uint64_t h = cand.hands[p];
            uint64_t bad = h & unlikely_cards[p];
            if (bad) pen += 4 * __builtin_popcountll(bad);
            uint8_t lv = likely_voids[p];
            if (lv) {
                for (int su = 0; su < 4; su++) {
                    if (lv & (1u << su)) {
                        pen += 2 * __builtin_popcountll(h & SUIT_MASK[su]);
                    }
                }
            }
        }
        if (!found || pen < best_pen) {
            best_pen = pen;
            *out = cand;
            found = 1;
            if (best_pen == 0) break;
        }
    }
    return found;
}

/* Hearts-Exact Fast Max^n (Adjacent-Card Equivalence + 0-Pts Cutoff + Moon-Impossible Bound) */
static void fast_maxn_search(const EnvState *s, MaxnCtx *ctx, double out_v[4]) {
    if (s->done) {
        compute_player_rewards(s, ctx->obs, ctx->use_match_utility, out_v);
        return;
    }

    /* Exact Pruner 1: Zero remaining penalty points in deck at trick boundary -> instant leaf! */
    if (s->trick_len == 0 && (((~s->played) & PENALTY_MASK) == 0ULL)) {
        EnvState term = *s;
        term.done = 1;
        /* Check moon just in case */
        for (int i = 0; i < 4; i++) {
            if (term.scores[i] == MAX_HAND_POINTS) {
                term.moon_shooter = (int8_t)i;
                for (int j = 0; j < 4; j++) term.scores[j] = (j == i) ? 0 : MAX_HAND_POINTS;
                break;
            }
        }
        compute_player_rewards(&term, ctx->obs, ctx->use_match_utility, out_v);
        return;
    }

    ctx->nodes++;
    if (ctx->nodes > ctx->node_limit) {
        /* Fallback to 2 Smart-Light rollouts if a wide Trick-7 deal hits node cap */
        double acc[4] = {0.0, 0.0, 0.0, 0.0};
        for (int k = 0; k < 2; k++) {
            EnvState sim = *s;
            while (!sim.done) {
                int mv = pick_smart_light_move(&sim, 1, ctx->r);
                env_step_one(&sim, mv);
            }
            double rw[4];
            compute_player_rewards(&sim, ctx->obs, ctx->use_match_utility, rw);
            for (int p = 0; p < 4; p++) acc[p] += rw[p];
        }
        for (int p = 0; p < 4; p++) out_v[p] = 0.5 * acc[p];
        return;
    }

    uint64_t h1 = 0, h2 = 0;
    int probe_tt = (s->trick_len == 0 || s->trick_len == 2);
    uint32_t slot = 0;
    if (probe_tt) {
        maxn_state_keys(s, &h1, &h2);
        slot = (uint32_t)(h1 & MAXN_TT_MASK);
        MaxnTTEntry *e = &ctx->tt[slot];
        if (e->gen == ctx->gen && e->h1 == h1 && e->h2 == h2) {
            for (int p = 0; p < 4; p++) out_v[p] = (double)e->vals[p];
            return;
        }
    }

    uint64_t lm = legal_mask_u64(s);
    int cp = s->current_player;
    int cnt = __builtin_popcountll(lm);
    if (cnt == 1) {
        EnvState nxt = *s;
        env_step_one(&nxt, __builtin_ctzll(lm));
        fast_maxn_search(&nxt, ctx, out_v);
        return;
    }

    /* Exact Pruner 2: Moon-Impossible Upper Bound in single-hand mode */
    double upper_cp = 0.999999;
    if (!ctx->use_match_utility) {
        int scorers = (s->scores[0] > 0) + (s->scores[1] > 0) + (s->scores[2] > 0) + (s->scores[3] > 0);
        if (scorers >= 2) {
            upper_cp = 1.0 - ((double)s->scores[cp] / 26.0) - 1e-6;
        }
    }

    /* Precompute top_rank when following suit for exact adjacent-card equivalence */
    int following = 0;
    int top_rank = -1;
    if (s->trick_len > 0) {
        int ls = s->trick_cards[0] / 13;
        if ((lm & SUIT_MASK[ls]) == lm) {
            following = 1;
            top_rank = s->trick_cards[0] % 13;
            for (int i = 1; i < s->trick_len; i++) {
                if ((s->trick_cards[i] / 13) == ls) {
                    int rk = s->trick_cards[i] % 13;
                    if (rk > top_rank) top_rank = rk;
                }
            }
        }
    }

    /* Exact Pruner 3: Adjacent-Card Equivalence (skip cards 100% identical to previous card!) */
    int filtered[13];
    int n_filt = 0;
    int prev_c = -1;
    uint64_t tmp = lm;
    while (tmp) {
        int c = __builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
        if (prev_c >= 0 && (c / 13) == (prev_c / 13) && c != QUEEN_OF_SPADES && prev_c != QUEEN_OF_SPADES) {
            int same_side = !following || (((prev_c % 13) > top_rank) == ((c % 13) > top_rank));
            if (same_side) {
                /* Check if every card strictly between prev_c and c is already played! */
                uint64_t between = ((1ULL << c) - (1ULL << (prev_c + 1)));
                if ((between & ~s->played) == 0ULL) {
                    continue; /* 100% strategically identical -> skip! */
                }
            }
        }
        filtered[n_filt++] = c;
        prev_c = c;
    }

    double best_v[4] = {-1e18, -1e18, -1e18, -1e18};
    for (int i = 0; i < n_filt; i++) {
        EnvState nxt = *s;
        env_step_one(&nxt, filtered[i]);
        double child_v[4];
        fast_maxn_search(&nxt, ctx, child_v);
        if (child_v[cp] > best_v[cp]) {
            for (int p = 0; p < 4; p++) best_v[p] = child_v[p];
            if (best_v[cp] >= upper_cp) break;
        }
    }

    for (int p = 0; p < 4; p++) out_v[p] = best_v[p];
    if (probe_tt && ctx->nodes <= ctx->node_limit) {
        MaxnTTEntry *e = &ctx->tt[slot];
        e->h1 = h1;
        e->h2 = h2;
        e->gen = ctx->gen;
        for (int p = 0; p < 4; p++) e->vals[p] = (float)best_v[p];
    }
}

int c_fast_pimc_maxn_act(
    const ObsInput *obs,
    const uint64_t unlikely_cards[4],
    const uint8_t likely_voids[4],
    int epistemic_k,
    int num_worlds,
    int use_match_utility,
    int node_limit,
    uint64_t seed
) {
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState world;
    if (!determinize_one(obs, &spec, &world, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&world);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int legal_cards[13];
    uint64_t tmp = root_legal;
    for (int i = 0; i < n_legal; i++) {
        legal_cards[i] = __builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
    }

    MaxnTTEntry *tt = (MaxnTTEntry *)calloc(MAXN_TT_SIZE, sizeof(MaxnTTEntry));
    if (!tt) return legal_cards[0];

    double totals[13];
    memset(totals, 0, sizeof(totals));
    int me = obs->player;

    MaxnCtx ctx;
    ctx.tt = tt;
    ctx.gen = 0;
    ctx.node_limit = (node_limit > 0) ? node_limit : 40000;
    ctx.use_match_utility = use_match_utility;
    ctx.obs = obs;
    ctx.r = &r;

    rng_seed(&r, seed);
    for (int w = 0; w < num_worlds; w++) {
        if (!determinize_epistemic(obs, &spec, unlikely_cards, likely_voids, epistemic_k, &world, &r)) continue;
        ctx.gen++;
        for (int i = 0; i < n_legal; i++) {
            ctx.nodes = 0;
            EnvState nxt = world;
            env_step_one(&nxt, legal_cards[i]);
            double v[4];
            fast_maxn_search(&nxt, &ctx, v);
            totals[i] += v[me];
        }
    }

    free(tt);

    int best_i = 0;
    for (int i = 1; i < n_legal; i++) {
        if (totals[i] > totals[best_i]) best_i = i;
    }
    return legal_cards[best_i];
}

/* Simple fast C SmartV2-style 3-card pass for opponents inside pass rollouts */
static inline uint64_t c_smartv2_pass_mask(uint64_t hand) {
    uint64_t chosen = 0ULL;
    uint64_t sp = hand & SUIT_MASK[2];
    int n_sp = __builtin_popcountll(sp);
    uint64_t low_sp = sp & ~((1ULL << 36) | (1ULL << 37) | (1ULL << 38));
    int n_low = __builtin_popcountll(low_sp);
    int q_safe = (n_sp >= 4 && n_low >= 2);
    int ak_safe = (n_sp >= 3 && n_low >= 1);
    if (!q_safe && (sp & (1ULL << 36))) chosen |= (1ULL << 36);
    if (!ak_safe) {
        if ((sp & (1ULL << 38)) && __builtin_popcountll(chosen) < 3) chosen |= (1ULL << 38);
        if ((sp & (1ULL << 37)) && __builtin_popcountll(chosen) < 3) chosen |= (1ULL << 37);
    }
    /* Shortest voidable Clubs/Diamonds */
    int rem = 3 - __builtin_popcountll(chosen);
    if (rem > 0) {
        uint64_t cm = (hand & SUIT_MASK[0]) & ~chosen;
        uint64_t dm = (hand & SUIT_MASK[1]) & ~chosen;
        int nc = __builtin_popcountll(cm), nd = __builtin_popcountll(dm);
        int c_ok = (nc >= 1 && nc <= rem);
        int d_ok = (nd >= 1 && nd <= rem);
        if (c_ok && (!d_ok || nc <= nd)) { chosen |= cm; rem -= nc; }
        else if (d_ok) { chosen |= dm; rem -= nd; }
        /* Second void if room */
        if (rem > 0 && c_ok && d_ok) {
            if (!(chosen & cm) && nc <= rem) { chosen |= cm; rem -= nc; }
            else if (!(chosen & dm) && nd <= rem) { chosen |= dm; rem -= nd; }
        }
    }
    /* Fill remaining by highest danger score */
    while (__builtin_popcountll(chosen) < 3) {
        uint64_t avail = hand & ~chosen;
        int best_c = -1;
        double best_sc = -1e9;
        while (avail) {
            int c = __builtin_ctzll(avail); avail &= (avail - 1ULL);
            int su = c / 13, rk = c % 13;
            double sc;
            if (su == 2) {
                if (c == 36) sc = q_safe ? -20.0 : 100.0;
                else if (rk >= 11) sc = ak_safe ? (-20.0 + 0.2 * rk) : (85.0 + rk);
                else sc = ak_safe ? (-20.0 + 0.2 * rk) : (2.0 + rk);
            } else if (su == 3) {
                sc = (rk >= 8) ? (42.0 + 3.0 * rk) : (5.0 + rk);
            } else {
                int slen = __builtin_popcountll(hand & SUIT_MASK[su]);
                sc = 28.0 + 2.4 * rk - 1.5 * slen;
            }
            if (sc > best_sc) { best_sc = sc; best_c = c; }
        }
        if (best_c < 0) break;
        chosen |= (1ULL << best_c);
    }
    return chosen;
}

/* Rollout-Verified Combo Passing in C: tests candidate 3-card masks with paired Smart-Light playouts */
int c_l3_pro_pass_plan(
    const ObsInput *obs,
    const uint64_t *cand_masks,
    int num_cands,
    int num_worlds,
    int use_late_match,
    int32_t out_best_three[3],
    uint64_t seed
) {
    if (num_cands <= 0) return 0;
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    int me = obs->player;
    int p_dir = obs->pass_direction;
    uint64_t my_h = obs->my_hand;

    int eff_mu = 0;
    if (use_late_match && obs->match_target > 0) {
        int max_ms = 0;
        for (int p = 0; p < 4; p++) if (obs->match_scores[p] > max_ms) max_ms = obs->match_scores[p];
        if (max_ms >= 75) eff_mu = 1;
    }

    double totals[64];
    int nc = (num_cands < 64) ? num_cands : 64;
    memset(totals, 0, sizeof(totals));

    EnvState base, sim;
    for (int wi = 0; wi < num_worlds; wi++) {
        if (!determinize_one(obs, &spec, &base, &r)) continue;
        uint64_t opp_pass[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        for (int p = 0; p < 4; p++) {
            if (p != me) opp_pass[p] = c_smartv2_pass_mask(base.hands[p]);
        }
        int src_for_me = (me - p_dir) & 3;
        int dst_from_me = (me + p_dir) & 3;
        uint64_t pre_hands[4];
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            int src = (p - p_dir) & 3;
            uint64_t recv = (src == me) ? 0ULL : opp_pass[src];
            pre_hands[p] = (base.hands[p] & ~opp_pass[p]) | recv;
        }
        uint64_t my_recv = opp_pass[src_for_me];

        for (int ci = 0; ci < nc; ci++) {
            memset(&sim, 0, sizeof(EnvState));
            sim.moon_shooter = -1;
            uint64_t mp = cand_masks[ci];
            for (int p = 0; p < 4; p++) sim.hands[p] = pre_hands[p];
            sim.hands[me] = (my_h & ~mp) | my_recv;
            sim.hands[dst_from_me] |= mp;
            int starter = 0;
            for (int p = 0; p < 4; p++) {
                if (sim.hands[p] & (1ULL << TWO_OF_CLUBS)) { starter = p; break; }
            }
            sim.current_player = (uint8_t)starter;
            sim.trick_leader = (uint8_t)starter;

            while (!sim.done) {
                int mv = pick_smart_light_move(&sim, use_late_match, &r);
                env_step_one(&sim, mv);
            }
            double rw[4];
            compute_player_rewards(&sim, obs, eff_mu, rw);
            totals[ci] += rw[me];
        }
    }

    int best_ci = 0;
    for (int ci = 1; ci < nc; ci++) {
        if (totals[ci] > totals[best_ci]) best_ci = ci;
    }
    uint64_t bm = cand_masks[best_ci];
    int k = 0;
    while (bm && k < 3) {
        out_best_three[k++] = __builtin_ctzll(bm);
        bm &= (bm - 1ULL);
    }
    return (k == 3);
}

/* Unified Modular L3-Pro Hearts-Specialist Search (all 5 flags independently toggleable!) */
int c_l3_pro_act(
    const ObsInput *obs,
    const uint64_t unlikely_cards[4],
    const uint8_t likely_voids[4],
    int num_iterations,
    double exploration,
    int use_smart_rollout,
    int epistemic_k,
    int endgame_trick,
    int endgame_worlds,
    int use_fast_maxn,
    int use_late_match_moon,
    uint64_t seed
) {
    int eff_mu = 0;
    if (use_late_match_moon && obs->match_target > 0) {
        int max_ms = 0;
        for (int p = 0; p < 4; p++) if (obs->match_scores[p] > max_ms) max_ms = obs->match_scores[p];
        if (max_ms >= 75) eff_mu = 1;
    }

    if (endgame_trick < HAND_SIZE && obs->trick_index >= endgame_trick) {
        int ew = (endgame_worlds > 0) ? endgame_worlds : 32;
        if (use_fast_maxn) {
            return c_fast_pimc_maxn_act(obs, unlikely_cards, likely_voids, epistemic_k, ew, eff_mu, 40000, seed);
        }
        return c_pimc_maxn_act(obs, ew, eff_mu, 60000, seed);
    }

    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState sim;
    if (!determinize_one(obs, &spec, &sim, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&sim);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int max_nodes = num_iterations + 64;
    MCTSNode *pool = (MCTSNode *)malloc((size_t)max_nodes * sizeof(MCTSNode));
    if (!pool) return __builtin_ctzll(root_legal);

    pool[0].parent = -1;
    pool[0].first_child = -1;
    pool[0].next_sibling = -1;
    pool[0].child_mask = 0ULL;
    pool[0].total_reward = 0.0;
    pool[0].visits = 0;
    pool[0].availability = 0;
    pool[0].move = 255;
    pool[0].player_just_moved = 255;
    int num_nodes = 1;

    rng_seed(&r, seed);
    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_epistemic(obs, &spec, unlikely_cards, likely_voids, epistemic_k, &sim, &r)) continue;
        int node_idx = 0;

        /* 1. Selection */
        while (!sim.done) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) break;

            int best_idx = -1;
            double best_score = -1e18;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                MCTSNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    ch->availability++;
                    double mean = ch->total_reward / (double)ch->visits;
                    double bonus = exploration * sqrt(log((double)ch->availability) / (double)ch->visits);
                    double score = mean + bonus;
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (best_idx < 0) break;
            node_idx = best_idx;
            env_step_one(&sim, pool[node_idx].move);
        }

        /* 2. Expansion */
        if (!sim.done && num_nodes < max_nodes) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) {
                int cnt = __builtin_popcountll(untried);
                int mv = (cnt == 1) ? __builtin_ctzll(untried)
                                    : pick_kth_bit(untried, (int)rng_bound(&r, (uint32_t)cnt));
                uint8_t mover = sim.current_player;
                env_step_one(&sim, mv);

                int child_idx = num_nodes++;
                MCTSNode *ch = &pool[child_idx];
                ch->parent = node_idx;
                ch->first_child = -1;
                ch->next_sibling = pool[node_idx].first_child;
                ch->child_mask = 0ULL;
                ch->total_reward = 0.0;
                ch->visits = 0;
                ch->availability = 0;
                ch->move = (uint8_t)mv;
                ch->player_just_moved = mover;

                pool[node_idx].first_child = child_idx;
                pool[node_idx].child_mask |= (1ULL << mv);
                for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                    if ((lm >> pool[ci].move) & 1ULL) pool[ci].availability++;
                }
                node_idx = child_idx;
            }
        }

        /* 3. Playout: Fast Bitboard Smart-Light OR uniform random */
        if (use_smart_rollout) {
            while (!sim.done) {
                int mv = pick_smart_light_move(&sim, use_late_match_moon, &r);
                env_step_one(&sim, mv);
            }
        } else {
            while (!sim.done) {
                uint64_t lm = legal_mask_u64(&sim);
                int cnt = __builtin_popcountll(lm);
                int mv = (cnt == 1) ? __builtin_ctzll(lm)
                                    : pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
                env_step_one(&sim, mv);
            }
        }

        double rewards[4];
        compute_player_rewards(&sim, obs, eff_mu, rewards);

        /* 4. Backpropagation */
        while (node_idx != -1) {
            MCTSNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) {
                nd->total_reward += rewards[nd->player_just_moved];
            }
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        MCTSNode *ch = &pool[ci];
        if (((root_legal >> ch->move) & 1ULL) && ch->visits > best_visits) {
            best_visits = ch->visits;
            best_move = ch->move;
        }
    }

    free(pool);
    return best_move;
}

/* ============================================================================
 * L3-Grandmaster: Zero-ML Classic Hearts Engine (4 Modular Upgrades on L3-Pro)
 *   1. Omniscient Static Hearts Evaluator (~60ns/eval, Stockfish/GIB style)
 *   2. Hearts Heuristic PUCT Move Priors (deep focused tree search)
 *   3. Moon-Shooter + Moon-Blocker Rollouts
 *   4. Zero-Cost Direct Q♠ Negative-Evidence Filter + Exact FastMaxn@9
 * ============================================================================ */

/* ~60ns Omniscient Static Hearts Position Evaluator (all 4 hands known inside determinization!) */
static inline void eval_hearts_omniscient(const EnvState *s, double out_r[4]) {
    if (s->done) {
        for (int p = 0; p < 4; p++) out_r[p] = 1.0 - ((double)s->scores[p] / 26.0);
        return;
    }

    double est[4];
    int total_scored = 0;
    for (int p = 0; p < 4; p++) {
        est[p] = (double)s->scores[p];
        total_scored += s->scores[p];
    }

    /* Count side-suit voids (Clubs/Diamonds) that are still live in other hands */
    uint64_t all_hands = s->hands[0] | s->hands[1] | s->hands[2] | s->hands[3];
    int live_clubs = (all_hands & SUIT_MASK[0]) != 0ULL;
    int live_diams = (all_hands & SUIT_MASK[1]) != 0ULL;

    int side_voids[4];
    int side_honors[4];
    int sp_cnt[4];
    int low_sp_cnt[4];
    int q_holder = -1;
    uint64_t q_void_suits = 0ULL;

    for (int p = 0; p < 4; p++) {
        uint64_t h = s->hands[p];
        int vc = (live_clubs && ((h & SUIT_MASK[0]) == 0ULL)) ? 1 : 0;
        int vd = (live_diams && ((h & SUIT_MASK[1]) == 0ULL)) ? 1 : 0;
        side_voids[p] = vc + vd;

        /* High honors (Q/K/A) in Clubs & Diamonds */
        uint64_t cd_hi = h & (((1ULL << 10) | (1ULL << 11) | (1ULL << 12))
                            | (((1ULL << 10) | (1ULL << 11) | (1ULL << 12)) << 13));
        side_honors[p] = __builtin_popcountll(cd_hi);

        uint64_t sp = h & SUIT_MASK[2];
        sp_cnt[p] = __builtin_popcountll(sp);
        low_sp_cnt[p] = __builtin_popcountll(sp & ~((1ULL << 36) | (1ULL << 37) | (1ULL << 38)));

        if (h & (1ULL << QUEEN_OF_SPADES)) {
            q_holder = p;
            if (vc) q_void_suits |= SUIT_MASK[0];
            if (vd) q_void_suits |= SUIT_MASK[1];
        }
    }

    /* 1A. Allocate Q♠ (13.0 expected points) if still unplayed */
    if ((s->played & (1ULL << QUEEN_OF_SPADES)) == 0ULL) {
        double qr[4] = {0.15, 0.15, 0.15, 0.15};
        for (int p = 0; p < 4; p++) {
            uint64_t h = s->hands[p];
            double v_disc = (side_voids[p] >= 2) ? 0.25 : ((side_voids[p] == 1) ? 0.45 : 1.0);
            if (p == q_holder) {
                int ls = low_sp_cnt[p];
                double base = (ls == 0) ? 6.5 : ((ls == 1) ? 3.4 : ((ls == 2) ? 1.5 : 0.35));
                qr[p] += base * v_disc;
            } else {
                int has_a = (h & (1ULL << 38)) != 0ULL;
                int has_k = (h & (1ULL << 37)) != 0ULL;
                if (has_a || has_k) {
                    double ak_base = 0.0;
                    if (sp_cnt[p] <= 1) ak_base = has_a ? 6.5 : 5.2;
                    else if (sp_cnt[p] == 2) ak_base = has_a ? 4.8 : 3.8;
                    else if (sp_cnt[p] == 3) ak_base = has_a ? 2.0 : 1.5;
                    else ak_base = 0.45;
                    qr[p] += ak_base * v_disc;
                }
                /* If Q♠ holder is void in Clubs/Diamonds and seat p holds Q/K/A in that suit -> trap! */
                if (q_void_suits) {
                    uint64_t hi_in_qvoid = h & q_void_suits &
                        (((1ULL << 10) | (1ULL << 11) | (1ULL << 12))
                       | (((1ULL << 10) | (1ULL << 11) | (1ULL << 12)) << 13));
                    if (hi_in_qvoid) {
                        qr[p] += 1.8 * (double)__builtin_popcountll(hi_in_qvoid);
                    }
                }
            }
        }
        double q_sum = qr[0] + qr[1] + qr[2] + qr[3];
        double inv_qs = 13.0 / q_sum;
        for (int p = 0; p < 4; p++) est[p] += qr[p] * inv_qs;
    }

    /* 1B. Allocate remaining unplayed Hearts (exact conservation of points!) */
    uint64_t rem_h_mask = (~s->played) & SUIT_MASK[3];
    int rem_hearts = __builtin_popcountll(rem_h_mask);
    if (rem_hearts > 0) {
        double hr[4];
        double h_sum = 0.0;
        const uint64_t LOW_H = 0x3FULL << 39;   /* 2♥..7♥ */
        const uint64_t MID_H = 0x7ULL << 45;    /* 8♥..10♥ */
        const uint64_t HI_H  = 0xFULL << 48;    /* J♥..A♥ */
        for (int p = 0; p < 4; p++) {
            uint64_t h = s->hands[p];
            int lo = __builtin_popcountll(h & LOW_H);
            int md = __builtin_popcountll(h & MID_H);
            int hi = __builtin_popcountll(h & HI_H);
            double uncov = (1.5 * hi + 0.55 * md) - (1.05 * lo);
            if (uncov < 0.0) uncov = 0.0;
            double liab = 0.25 + uncov + 0.30 * (double)side_honors[p] - 0.45 * (double)side_voids[p];
            if (liab < 0.12) liab = 0.12;
            hr[p] = liab;
            h_sum += liab;
        }
        double scale_h = (double)rem_hearts / h_sum;
        for (int p = 0; p < 4; p++) est[p] += hr[p] * scale_h;
    }

    /* 1C. Live Moon-Shot Potential: if one seat has ALL scored points (>= 12) + strong Heart control */
    if (total_scored >= 12) {
        int shooter = -1;
        for (int p = 0; p < 4; p++) {
            if (s->scores[p] == total_scored) { shooter = p; break; }
        }
        if (shooter >= 0) {
            uint64_t sh = s->hands[shooter];
            /* Check if shooter holds highest remaining Heart (or no Hearts left!) */
            int controls_hearts = (rem_hearts == 0);
            if (!controls_hearts) {
                int top_rem_h = 63 - __builtin_clzll(rem_h_mask);
                if (sh & (1ULL << top_rem_h)) controls_hearts = 1;
            }
            if (controls_hearts) {
                /* Estimate moon probability from progress & boss card dominance */
                int n_cards = __builtin_popcountll(sh);
                int hi_honors = 0;
                for (int su = 0; su < 4; su++) {
                    hi_honors += __builtin_popcountll(sh & (((1ULL << 10) | (1ULL << 11) | (1ULL << 12)) << (su * 13)));
                }
                double frac = (double)total_scored / 26.0;
                double dom = (n_cards > 0) ? ((double)hi_honors / (double)n_cards) : 1.0;
                double m_prob = frac * (0.45 + 0.55 * dom);
                if (m_prob > 0.85) m_prob = 0.85;
                if (m_prob > 0.15) {
                    for (int p = 0; p < 4; p++) {
                        double moon_sc = (p == shooter) ? 0.0 : 26.0;
                        est[p] = (1.0 - m_prob) * est[p] + m_prob * moon_sc;
                    }
                }
            }
        }
    }

    for (int p = 0; p < 4; p++) {
        double r = 1.0 - (est[p] / 26.0);
        if (r < 0.0) r = 0.0;
        if (r > 1.0) r = 1.0;
        out_r[p] = r;
    }
}

/* Moon-Aware Smart-Light Playout Move Picker (adds Moon-Shooter + Moon-Blocker!) */
static inline int pick_smart_moon_move(const EnvState *s, Rng *r) {
    uint64_t lm = legal_mask_u64(s);
    int cnt = __builtin_popcountll(lm);
    if (cnt <= 1) return __builtin_ctzll(lm);

    int cp = s->current_player;
    int tot = s->scores[0] + s->scores[1] + s->scores[2] + s->scores[3];

    /* Moon-Shooter mode: if I have >= 16 pts and everyone else has 0! */
    if (tot >= 16 && s->scores[cp] == tot) {
        if (s->trick_len == 0) {
            /* Lead highest card (preferring Hearts if legal to drain opponents) */
            uint64_t hs = lm & SUIT_MASK[3];
            if (hs) return 63 - __builtin_clzll(hs);
            int best_c = -1, best_r = -1;
            uint64_t t = lm;
            while (t) {
                int c = __builtin_ctzll(t); t &= (t - 1ULL);
                if ((c % 13) > best_r) { best_r = c % 13; best_c = c; }
            }
            return best_c;
        }
        int ls = s->trick_cards[0] / 13;
        if ((lm & SUIT_MASK[ls]) == lm) {
            int top_r = s->trick_cards[0] % 13;
            for (int i = 1; i < s->trick_len; i++) {
                if ((s->trick_cards[i] / 13) == ls && (s->trick_cards[i] % 13) > top_r) {
                    top_r = s->trick_cards[i] % 13;
                }
            }
            int hi_c = 63 - __builtin_clzll(lm);
            if ((hi_c % 13) > top_r) return hi_c; /* Win the trick! */
            return __builtin_ctzll(lm);          /* Can't win -> save high cards */
        }
        /* Void: dump lowest non-point trash card (keep Hearts & Q♠!) */
        uint64_t safe = lm & ~PENALTY_MASK;
        uint64_t pool = safe ? safe : lm;
        int best_c = -1, best_r = 99;
        uint64_t t = pool;
        while (t) {
            int c = __builtin_ctzll(t); t &= (t - 1ULL);
            if ((c % 13) < best_r) { best_r = c % 13; best_c = c; }
        }
        return best_c;
    }

    return pick_smart_light_move(s, 1, r);
}

/* Fast Hearts Heuristic PUCT Priors over legal mask `lm` (zero ML, ~40ns!) */
static inline void hearts_heuristic_priors(const EnvState *s, uint64_t lm, float out_probs[52]) {
    int cands[13];
    float logits[13];
    int n_c = 0;

    int cp = s->current_player;
    int q_live = ((s->played & (1ULL << QUEEN_OF_SPADES)) == 0ULL);
    int tot = s->scores[0] + s->scores[1] + s->scores[2] + s->scores[3];
    int shooting = (tot >= 16 && s->scores[cp] == tot);
    int threat = -1;
    if (!shooting && tot >= 14) {
        for (int p = 0; p < 4; p++) {
            if (p != cp && s->scores[p] == tot) { threat = p; break; }
        }
    }

    /* Precompute trick info if not leading */
    int ls = -1, top_r = -1, cur_w = -1, trick_pts = 0, following = 0;
    if (s->trick_len > 0) {
        ls = s->trick_cards[0] / 13;
        top_r = s->trick_cards[0] % 13;
        cur_w = s->trick_players[0];
        for (int i = 0; i < s->trick_len; i++) {
            int tc = s->trick_cards[i];
            if (tc >= 39) trick_pts += 1;
            else if (tc == QUEEN_OF_SPADES) trick_pts += 13;
            if ((tc / 13) == ls && (tc % 13) > top_r) {
                top_r = tc % 13;
                cur_w = s->trick_players[i];
            }
        }
        following = ((lm & SUIT_MASK[ls]) == lm);
    }

    uint64_t my_h = s->hands[cp];
    int n_sp = __builtin_popcountll(my_h & SUIT_MASK[2]);
    int has_qka = (my_h & ((1ULL << 36) | (1ULL << 37) | (1ULL << 38))) != 0ULL;
    int n_hi_h = __builtin_popcountll(my_h & (0xFULL << 48));
    int n_lo_h = __builtin_popcountll(my_h & (0x7FULL << 39));
    int avoid_break = (!s->hearts_broken && n_hi_h >= 2 && n_lo_h < n_hi_h);

    float max_l = -1e30f;
    uint64_t t = lm;
    while (t) {
        int c = __builtin_ctzll(t);
        t &= (t - 1ULL);
        int su = c / 13;
        int rk = c % 13;
        float sc = 0.0f;

        if (s->trick_len == 0) {
            /* Leading */
            if (shooting) {
                sc = 0.25f * (float)rk + ((su == 3) ? 1.0f : 0.0f);
            } else {
                sc = 1.6f - 0.18f * (float)rk;
                if (q_live && su == 2) {
                    if (!has_qka && rk < 10) sc += 1.6f + 0.25f * (float)rk; /* Flush Q♠! */
                    else if (has_qka && n_sp < 4) sc -= 2.2f;
                }
                if (q_live && rk >= 6) {
                    /* Avoid leading HIGH into a suit where an opponent is void */
                    int v_opps = 0;
                    for (int p = 0; p < 4; p++) {
                        if (p != cp && (s->voids[p] & (1u << su))) v_opps++;
                    }
                    if (v_opps > 0) sc -= 1.4f;
                }
                if (threat >= 0 && su == 3 && rk >= 11) sc += 2.5f;
            }
        } else if (following) {
            /* Following suit */
            if (s->trick_index == 0) {
                sc = 0.28f * (float)rk;
            } else if (shooting) {
                sc = (rk > top_r) ? (2.5f + 0.20f * (float)rk) : (-0.15f * (float)rk);
            } else if (threat >= 0 && (trick_pts > 0 || ls == 3)) {
                sc = (rk > top_r) ? (2.8f + 0.20f * (float)rk) : (0.10f * (float)rk);
            } else if (s->trick_len == 3 && trick_pts == 0) {
                sc = (c == QUEEN_OF_SPADES) ? -4.5f : (0.26f * (float)rk);
            } else if (rk < top_r) {
                sc = 2.4f + 0.22f * (float)rk; /* Highest safe duck */
            } else {
                sc = -0.22f * (float)rk - ((c == QUEEN_OF_SPADES) ? 3.2f : 0.0f);
            }
        } else {
            /* Void (discarding) */
            if (shooting) {
                sc = ((su == 3 || c == QUEEN_OF_SPADES) ? -3.0f : (1.5f - 0.18f * (float)rk));
            } else if (threat >= 0 && cur_w == threat) {
                sc = ((su == 3 || c == QUEEN_OF_SPADES) ? -4.0f : (0.20f * (float)rk));
            } else {
                if (c == QUEEN_OF_SPADES) sc = 5.0f;
                else if (q_live && c == 38) sc = 4.1f;
                else if (q_live && c == 37) sc = 3.8f;
                else if (su == 3) sc = 1.6f + 0.24f * (float)rk - (avoid_break ? 1.2f : 0.0f);
                else {
                    int slen = __builtin_popcountll(my_h & SUIT_MASK[su]);
                    sc = 1.0f + 0.18f * (float)rk - 0.40f * (float)slen;
                }
            }
        }

        cands[n_c] = c;
        logits[n_c] = sc;
        if (sc > max_l) max_l = sc;
        n_c++;
    }

    float w_sum = 0.0f;
    for (int i = 0; i < n_c; i++) {
        float ex = expf((logits[i] - max_l) * 0.85f);
        logits[i] = ex;
        w_sum += ex;
    }
    float inv_w = 1.0f / w_sum;
    for (int i = 0; i < n_c; i++) out_probs[cands[i]] = logits[i] * inv_w;
}

/* Zero-Cost Direct Q♠ Negative-Evidence Determinizer (adds forbidden Q♠ directly to DetSpec!) */
static inline int determinize_q_filtered(
    const ObsInput *obs,
    const DetSpec *base_spec,
    const DetSpec *q_spec,
    int has_q_filter,
    EnvState *out,
    Rng *r
) {
    /* 88% filtered (fast direct constraint!), 12% uniform fallback for moon/bluff safety */
    if (has_q_filter && (rng_next(r) & 1023ULL) >= 123ULL) {
        if (determinize_one(obs, q_spec, out, r)) return 1;
    }
    return determinize_one(obs, base_spec, out, r);
}

/* Unified L3-Grandmaster C Search (Zero ML! All 4 new weapons independently toggleable!) */
int c_l3_gm_act(
    const ObsInput *obs,
    uint8_t unlikely_q_seats_mask,   /* bit p = seat p was void on Trick >= 1 & didn't dump Q♠ */
    int num_iterations,
    double exploration,
    double eval_blend,               /* 0.0 = pure SmartRoll; 0.5 = 50% StaticEval + 50% SmartRoll */
    int use_heuristic_puct,          /* 0 = UCB1; 1 = PUCT with Hearts Heuristic Priors */
    int use_moon_rollout,            /* 0 = Smart-Light; 1 = Moon-Shooter + Moon-Blocker Smart-Light */
    int use_q_filter,                /* 0 = uniform det; 1 = 0-cost direct Q♠ exclusion */
    int endgame_trick,               /* 13 = off; 9 = Hearts-exact FastMaxn@9 */
    int endgame_worlds,
    uint64_t seed
) {
    DetSpec base_spec;
    build_det_spec(obs, &base_spec);
    DetSpec q_spec = base_spec;
    int has_q_filter = 0;
    if (use_q_filter && unlikely_q_seats_mask != 0 && ((obs->played & (1ULL << QUEEN_OF_SPADES)) == 0ULL)
        && ((obs->my_hand & (1ULL << QUEEN_OF_SPADES)) == 0ULL)) {
        /* Make sure at least 1 opponent is still allowed to hold Q♠! */
        int allowed_opps = 0;
        for (int k = 0; k < 3; k++) {
            int p = q_spec.others[k];
            int forbid = (unlikely_q_seats_mask & (1u << p)) != 0;
            if (!forbid && !(q_spec.void_bits[k] & (1u << 2)) && q_spec.needed[k] > 0) {
                allowed_opps++;
            }
        }
        if (allowed_opps >= 1) {
            for (int k = 0; k < 3; k++) {
                int p = q_spec.others[k];
                if (unlikely_q_seats_mask & (1u << p)) {
                    q_spec.forbidden_mask[k] |= (1ULL << QUEEN_OF_SPADES);
                    q_spec.any_void = 1;
                    has_q_filter = 1;
                }
            }
        }
    }

    if (endgame_trick < HAND_SIZE && obs->trick_index >= endgame_trick) {
        int ew = (endgame_worlds > 0) ? endgame_worlds : 32;
        uint64_t uc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint8_t lv[4] = {0, 0, 0, 0};
        if (has_q_filter) {
            for (int p = 0; p < 4; p++) {
                if (unlikely_q_seats_mask & (1u << p)) uc[p] = (1ULL << QUEEN_OF_SPADES);
            }
        }
        return c_fast_pimc_maxn_act(obs, uc, lv, has_q_filter ? 3 : 1, ew, 0, 40000, seed);
    }

    Rng r;
    rng_seed(&r, seed);
    EnvState sim;
    if (!determinize_one(obs, &base_spec, &sim, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&sim);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    const double inv_max = 1.0 / (double)MAX_HAND_POINTS;

    if (use_heuristic_puct) {
        /* PUCT tree powered by Hearts Heuristic Move Priors + KataGo sibling-relative FPU */
        int max_nodes = num_iterations * 6 + 64;
        PUCTNode *pool = (PUCTNode *)malloc((size_t)max_nodes * sizeof(PUCTNode));
        if (!pool) return __builtin_ctzll(root_legal);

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
        int num_nodes = 1;

        float root_probs[52];
        hearts_heuristic_priors(&sim, root_legal, root_probs);
        uint64_t rt = root_legal;
        while (rt) {
            int c = __builtin_ctzll(rt); rt &= (rt - 1ULL);
            int ci = num_nodes++;
            PUCTNode *ch = &pool[ci];
            ch->parent = 0; ch->first_child = -1; ch->next_sibling = pool[0].first_child;
            ch->child_mask = 0ULL; ch->total_reward = 0.0; ch->prior = root_probs[c];
            ch->visits = 0; ch->move = (uint8_t)c; ch->player_just_moved = obs->player; ch->expanded = 0;
            pool[0].first_child = ci; pool[0].child_mask |= (1ULL << c);
        }

        rng_seed(&r, seed ^ 0x9e3779b97f4a7c15ULL);
        for (int it = 0; it < num_iterations; it++) {
            if (!determinize_q_filtered(obs, &base_spec, &q_spec, has_q_filter, &sim, &r)) continue;
            int node_idx = 0;

            while (!sim.done && pool[node_idx].expanded) {
                uint64_t lm = legal_mask_u64(&sim);
                if (!lm) break;
                uint64_t missing = lm & ~pool[node_idx].child_mask;
                if (missing && num_nodes + 13 < max_nodes) {
                    float probs[52];
                    hearts_heuristic_priors(&sim, lm, probs);
                    uint64_t mt = missing;
                    while (mt) {
                        int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                        int ci = num_nodes++;
                        PUCTNode *ch = &pool[ci];
                        ch->parent = node_idx; ch->first_child = -1; ch->next_sibling = pool[node_idx].first_child;
                        ch->child_mask = 0ULL; ch->total_reward = 0.0; ch->prior = probs[mv];
                        ch->visits = 0; ch->move = (uint8_t)mv; ch->player_just_moved = sim.current_player; ch->expanded = 0;
                        pool[node_idx].first_child = ci; pool[node_idx].child_mask |= (1ULL << mv);
                    }
                }
                int lv = 0, vc = 0;
                double lp = 0.0, vq = 0.0;
                for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                    PUCTNode *ch = &pool[ci];
                    if ((lm >> ch->move) & 1ULL) {
                        lv += ch->visits; lp += (double)ch->prior;
                        if (ch->visits > 0) { vq += ch->total_reward / (double)ch->visits; vc++; }
                    }
                }
                double fpu = (vc > 0) ? (vq / (double)vc - 0.08) : 0.75;
                double sqn = sqrt((double)(lv + 1));
                double inv_p = (lp > 1e-9) ? (1.0 / lp) : 1.0;

                int best_idx = -1;
                double best_sc = -1e18;
                for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                    PUCTNode *ch = &pool[ci];
                    if ((lm >> ch->move) & 1ULL) {
                        double q = (ch->visits > 0) ? (ch->total_reward / (double)ch->visits) : fpu;
                        double sc = q + exploration * ((double)ch->prior * inv_p) * sqn / (1.0 + (double)ch->visits);
                        if (sc > best_sc) { best_sc = sc; best_idx = ci; }
                    }
                }
                if (best_idx < 0) break;
                node_idx = best_idx;
                env_step_one(&sim, pool[node_idx].move);
                if (pool[node_idx].visits == 0) break;
            }

            if (!sim.done && !pool[node_idx].expanded && num_nodes + 13 < max_nodes) {
                uint64_t lm = legal_mask_u64(&sim);
                float probs[52];
                hearts_heuristic_priors(&sim, lm, probs);
                uint64_t mt = lm;
                while (mt) {
                    int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                    int ci = num_nodes++;
                    PUCTNode *ch = &pool[ci];
                    ch->parent = node_idx; ch->first_child = -1; ch->next_sibling = pool[node_idx].first_child;
                    ch->child_mask = 0ULL; ch->total_reward = 0.0; ch->prior = probs[mv];
                    ch->visits = 0; ch->move = (uint8_t)mv; ch->player_just_moved = sim.current_player; ch->expanded = 0;
                    pool[node_idx].first_child = ci; pool[node_idx].child_mask |= (1ULL << mv);
                }
                pool[node_idx].expanded = 1;
            }

            double rewards[4];
            if (sim.done) {
                for (int p = 0; p < 4; p++) rewards[p] = 1.0 - ((double)sim.scores[p] * inv_max);
            } else {
                double ev[4];
                if (eval_blend > 1e-6) eval_hearts_omniscient(&sim, ev);
                if (eval_blend >= 0.999) {
                    for (int p = 0; p < 4; p++) rewards[p] = ev[p];
                } else {
                    while (!sim.done) {
                        int mv = use_moon_rollout ? pick_smart_moon_move(&sim, &r)
                                                  : pick_smart_light_move(&sim, 0, &r);
                        env_step_one(&sim, mv);
                    }
                    for (int p = 0; p < 4; p++) {
                        double rr = 1.0 - ((double)sim.scores[p] * inv_max);
                        rewards[p] = (eval_blend > 1e-6) ? (eval_blend * ev[p] + (1.0 - eval_blend) * rr) : rr;
                    }
                }
            }

            while (node_idx != -1) {
                PUCTNode *nd = &pool[node_idx];
                nd->visits++;
                if (nd->player_just_moved < 4) nd->total_reward += rewards[nd->player_just_moved];
                node_idx = nd->parent;
            }
        }

        int best_move = __builtin_ctzll(root_legal);
        int best_visits = -1;
        for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
            PUCTNode *ch = &pool[ci];
            if (((root_legal >> ch->move) & 1ULL) && ch->visits > best_visits) {
                best_visits = ch->visits;
                best_move = ch->move;
            }
        }
        free(pool);
        return best_move;
    }

    /* Standard UCB1 tree with configurable Static Eval Blend, Moon Rollout, and 0-Cost Q♠ Filter */
    int max_nodes = num_iterations + 64;
    MCTSNode *pool = (MCTSNode *)malloc((size_t)max_nodes * sizeof(MCTSNode));
    if (!pool) return __builtin_ctzll(root_legal);

    pool[0].parent = -1; pool[0].first_child = -1; pool[0].next_sibling = -1;
    pool[0].child_mask = 0ULL; pool[0].total_reward = 0.0; pool[0].visits = 0;
    pool[0].availability = 0; pool[0].move = 255; pool[0].player_just_moved = 255;
    int num_nodes = 1;

    rng_seed(&r, seed);
    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_q_filtered(obs, &base_spec, &q_spec, has_q_filter, &sim, &r)) continue;
        int node_idx = 0;

        while (!sim.done) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) break;
            int best_idx = -1;
            double best_score = -1e18;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                MCTSNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    ch->availability++;
                    double mean = ch->total_reward / (double)ch->visits;
                    double score = mean + exploration * sqrt(log((double)ch->availability) / (double)ch->visits);
                    if (score > best_score) { best_score = score; best_idx = ci; }
                }
            }
            if (best_idx < 0) break;
            node_idx = best_idx;
            env_step_one(&sim, pool[node_idx].move);
        }

        if (!sim.done && num_nodes < max_nodes) {
            uint64_t lm = legal_mask_u64(&sim);
            uint64_t untried = lm & ~pool[node_idx].child_mask;
            if (untried) {
                int cnt = __builtin_popcountll(untried);
                int mv = (cnt == 1) ? __builtin_ctzll(untried)
                                    : pick_kth_bit(untried, (int)rng_bound(&r, (uint32_t)cnt));
                uint8_t mover = sim.current_player;
                env_step_one(&sim, mv);
                int ci = num_nodes++;
                MCTSNode *ch = &pool[ci];
                ch->parent = node_idx; ch->first_child = -1; ch->next_sibling = pool[node_idx].first_child;
                ch->child_mask = 0ULL; ch->total_reward = 0.0; ch->visits = 0; ch->availability = 0;
                ch->move = (uint8_t)mv; ch->player_just_moved = mover;
                pool[node_idx].first_child = ci; pool[node_idx].child_mask |= (1ULL << mv);
                for (int oci = pool[node_idx].first_child; oci != -1; oci = pool[oci].next_sibling) {
                    if ((lm >> pool[oci].move) & 1ULL) pool[oci].availability++;
                }
                node_idx = ci;
            }
        }

        double rewards[4];
        if (sim.done) {
            for (int p = 0; p < 4; p++) rewards[p] = 1.0 - ((double)sim.scores[p] * inv_max);
        } else {
            double ev[4];
            if (eval_blend > 1e-6) eval_hearts_omniscient(&sim, ev);
            if (eval_blend >= 0.999) {
                for (int p = 0; p < 4; p++) rewards[p] = ev[p];
            } else {
                while (!sim.done) {
                    int mv = use_moon_rollout ? pick_smart_moon_move(&sim, &r)
                                              : pick_smart_light_move(&sim, 0, &r);
                    env_step_one(&sim, mv);
                }
                for (int p = 0; p < 4; p++) {
                    double rr = 1.0 - ((double)sim.scores[p] * inv_max);
                    rewards[p] = (eval_blend > 1e-6) ? (eval_blend * ev[p] + (1.0 - eval_blend) * rr) : rr;
                }
            }
        }

        while (node_idx != -1) {
            MCTSNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) nd->total_reward += rewards[nd->player_just_moved];
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        MCTSNode *ch = &pool[ci];
        if (((root_legal >> ch->move) & 1ULL) && ch->visits > best_visits) {
            best_visits = ch->visits;
            best_move = ch->move;
        }
    }
    free(pool);
    return best_move;
}

/* =========================================================================
 * Level 6 v2a (PV2): Pure-C Scaled AlphaZero
 *   - V_v2:    376 -> 256 (ReLU) -> 128 (ReLU) -> 8  (4 E[score/26] + 4 tail/moon logits)
 *   - P_v2:    497 -> 256 (ReLU) -> 128 (ReLU) -> 52 (289 pass-state + 208 played_by[4])
 *   - P_pass:   56 -> 128 (ReLU) ->  64 (ReLU) -> 52 (realistic learned opponent passing!)
 * 100% general hidden-info game pattern — zero Hearts rules hardcoded.
 * ========================================================================= */

#define PV2_V_IN     376
#define PV2_V_H1     256
#define PV2_V_H2     64
#define PV2_V_OUT    8

#define PV2_P_IN     497   /* 289 (encode_pass_one) + 4 * 52 (played_by relative to viewer) */
#define PV2_P_H1     256
#define PV2_P_H2     64
#define PV2_P_OUT    52

#define PV2_PASS_IN  56    /* 52 (my dealt hand) + 4 (pass_direction one-hot) */
#define PV2_PASS_H1  128
#define PV2_PASS_H2  64
#define PV2_PASS_OUT 52

int c_pv2_v_floats(void) {
    return PV2_V_IN * PV2_V_H1 + PV2_V_H1 + PV2_V_H1 * PV2_V_H2 + PV2_V_H2 + PV2_V_H2 * PV2_V_OUT + PV2_V_OUT;
}

int c_pv2_p_floats(void) {
    return PV2_P_IN * PV2_P_H1 + PV2_P_H1 + PV2_P_H1 * PV2_P_H2 + PV2_P_H2 + PV2_P_H2 * PV2_P_OUT + PV2_P_OUT;
}

int c_pv2_pass_floats(void) {
    return PV2_PASS_IN * PV2_PASS_H1 + PV2_PASS_H1 + PV2_PASS_H1 * PV2_PASS_H2 + PV2_PASS_H2 + PV2_PASS_H2 * PV2_PASS_OUT + PV2_PASS_OUT;
}

static inline float pv2_dot256(const float * __restrict a, const float * __restrict b) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int j = 0; j < 256; j += 8) {
        s0 += a[j + 0] * b[j + 0];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
        s4 += a[j + 4] * b[j + 4];
        s5 += a[j + 5] * b[j + 5];
        s6 += a[j + 6] * b[j + 6];
        s7 += a[j + 7] * b[j + 7];
    }
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

static inline float pv2_dot64(const float * __restrict a, const float * __restrict b) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < 64; j += 4) {
        s0 += a[j + 0] * b[j + 0];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
    }
    return (s0 + s1) + (s2 + s3);
}

static inline void pv2_add_row256(float * __restrict acc, const float * __restrict row) {
    for (int j = 0; j < 256; j++) acc[j] += row[j];
}

static inline void pv2_add_scaled256(float * __restrict acc, const float * __restrict row, float scale) {
    for (int j = 0; j < 256; j++) acc[j] += row[j] * scale;
}

/* Dense 497-feature encoder for P_v2 (and Stage-2 Belief Net):
 *   [0..288]   exact encode_pass_one
 *   [289..496] played_by_rel[0..3] (completed tricks + current trick attributed per relative seat)
 */
static void encode_pv2_p_one(const EnvState *s, int player, float *out) {
    encode_pass_one(s, player, out);
    memset(out + NUM_PASS_STATE_FEATURES, 0, (4 * NUM_CARDS) * sizeof(float));

    uint64_t pb[4] = { s->completed_by[0], s->completed_by[1], s->completed_by[2], s->completed_by[3] };
    for (int i = 0; i < s->trick_len; i++) {
        pb[s->trick_players[i]] |= (1ULL << s->trick_cards[i]);
    }
    for (int off = 0; off < 4; off++) {
        uint64_t m = pb[(player + off) & 3];
        float *dst = out + NUM_PASS_STATE_FEATURES + off * NUM_CARDS;
        while (m) {
            int c = __builtin_ctzll(m);
            m &= (m - 1ULL);
            dst[c] = 1.0f;
        }
    }
}

static void encode_pv2_pass_one(uint64_t hand_mask, int pass_dir, float *out) {
    memset(out, 0, PV2_PASS_IN * sizeof(float));
    uint64_t m = hand_mask;
    while (m) {
        int c = __builtin_ctzll(m);
        m &= (m - 1ULL);
        out[c] = 1.0f;
    }
    if (pass_dir >= 0 && pass_dir < 4) {
        out[52 + pass_dir] = 1.0f;
    }
}

/* Sparse 376 -> 256 -> 128 -> 8 Value + Tail evaluation.
 * out_scores_abs[0..3]: clamped E[score_p / 26] in [0, 1] indexed by absolute seat.
 * out_tail_logits_abs[0..3] (optional, may be NULL): raw tail/moon logits by absolute seat.
 */
static void pv2_eval_value(
    const EnvState *s,
    const float * __restrict wv,
    double out_scores_abs[4],
    double *out_tail_logits_abs
) {
    const float *w1 = wv;
    const float *b1 = w1 + PV2_V_IN * PV2_V_H1;
    const float *w2 = b1 + PV2_V_H1;
    const float *b2 = w2 + PV2_V_H2 * PV2_V_H1;
    const float *w3 = b2 + PV2_V_H2;
    const float *b3 = w3 + PV2_V_OUT * PV2_V_H2;

    float h1[PV2_V_H1];
    memcpy(h1, b1, PV2_V_H1 * sizeof(float));

    const int ref = s->current_player;
    for (int off = 0; off < 4; off++) {
        uint64_t h = s->hands[(ref + off) & 3];
        int base = off * 52;
        while (h) {
            int c = __builtin_ctzll(h);
            h &= (h - 1ULL);
            pv2_add_row256(h1, w1 + (size_t)(base + c) * PV2_V_H1);
        }
    }
    for (int i = 0; i < s->trick_len; i++) {
        int roff = (s->trick_players[i] - ref) & 3;
        if (roff >= 1 && roff <= 3) {
            int idx = 208 + (roff - 1) * 52 + s->trick_cards[i];
            pv2_add_row256(h1, w1 + (size_t)idx * PV2_V_H1);
        }
    }
    if (s->trick_len > 0) {
        int led_suit = s->trick_cards[0] / 13;
        pv2_add_row256(h1, w1 + (size_t)(364 + led_suit) * PV2_V_H1);
    }
    const float inv26 = 1.0f / 26.0f;
    for (int off = 0; off < 4; off++) {
        uint8_t sc = s->scores[(ref + off) & 3];
        if (sc > 0) {
            pv2_add_scaled256(h1, w1 + (size_t)(368 + off) * PV2_V_H1, (float)sc * inv26);
        }
    }
    if (s->trick_index > 0) pv2_add_scaled256(h1, w1 + (size_t)372 * PV2_V_H1, (float)((double)s->trick_index / 12.0));
    if (s->trick_len > 0) pv2_add_scaled256(h1, w1 + (size_t)373 * PV2_V_H1, (float)((double)s->trick_len / 3.0));
    if (s->hearts_broken) pv2_add_row256(h1, w1 + (size_t)374 * PV2_V_H1);

    for (int j = 0; j < PV2_V_H1; j++) {
        if (h1[j] < 0.0f) h1[j] = 0.0f;
    }

    float h2[PV2_V_H2];
    for (int i = 0; i < PV2_V_H2; i++) {
        float sum = b2[i] + pv2_dot256(w2 + (size_t)i * PV2_V_H1, h1);
        h2[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    for (int off = 0; off < 4; off++) {
        float sum = b3[off] + pv2_dot64(w3 + (size_t)off * PV2_V_H2, h2);
        if (sum < 0.0f) sum = 0.0f;
        if (sum > 1.0f) sum = 1.0f;
        out_scores_abs[(ref + off) & 3] = (double)sum;
    }
    if (out_tail_logits_abs != NULL) {
        for (int off = 0; off < 4; off++) {
            float sum = b3[4 + off] + pv2_dot64(w3 + (size_t)(4 + off) * PV2_V_H2, h2);
            out_tail_logits_abs[(ref + off) & 3] = (double)sum;
        }
    }
}

/* Sparse 497 -> 256 -> 128 -> 52 Policy evaluation (legal-masked softmax). */
static void pv2_eval_policy_probs(
    const EnvState *s,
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
            int c = __builtin_ctzll(t);
            t &= (t - 1ULL);
            out_probs[c] = u;
        }
        return;
    }

    const float *w1 = wp;
    const float *b1 = w1 + PV2_P_IN * PV2_P_H1;
    const float *w2 = b1 + PV2_P_H1;
    const float *b2 = w2 + PV2_P_H2 * PV2_P_H1;
    const float *w3 = b2 + PV2_P_H2;
    const float *b3 = w3 + PV2_P_OUT * PV2_P_H2;

    float h1[PV2_P_H1];
    memcpy(h1, b1, PV2_P_H1 * sizeof(float));

    /* [0:52] my_hand, [52:104] played */
    uint64_t m = s->hands[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv2_add_row256(h1, w1 + (size_t)c * PV2_P_H1);
    }
    m = s->played;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv2_add_row256(h1, w1 + (size_t)(52 + c) * PV2_P_H1);
    }
    /* [104:156] current trick, [156:160] led_suit */
    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            pv2_add_row256(h1, w1 + (size_t)(104 + s->trick_cards[i]) * PV2_P_H1);
        }
        pv2_add_row256(h1, w1 + (size_t)(156 + (s->trick_cards[0] / 13)) * PV2_P_H1);
    }
    /* [160:167] progress, pos, hearts_broken, scores */
    if (s->trick_index > 0) pv2_add_scaled256(h1, w1 + (size_t)160 * PV2_P_H1, (float)((double)s->trick_index / 12.0));
    if (s->trick_len > 0) pv2_add_scaled256(h1, w1 + (size_t)161 * PV2_P_H1, (float)((double)s->trick_len / 3.0));
    if (s->hearts_broken) pv2_add_row256(h1, w1 + (size_t)162 * PV2_P_H1);

    const float inv26 = 1.0f / 26.0f;
    for (int off = 0; off < 4; off++) {
        uint8_t sc = s->scores[(player + off) & 3];
        if (sc > 0) pv2_add_scaled256(h1, w1 + (size_t)(163 + off) * PV2_P_H1, (float)sc * inv26);
    }
    /* [167:179] opponent voids */
    for (int opp = 0; opp < 3; opp++) {
        uint8_t vd = s->voids[(player + opp + 1) & 3];
        if (vd) {
            for (int su = 0; su < 4; su++) {
                if (vd & (1u << su)) {
                    pv2_add_row256(h1, w1 + (size_t)(167 + opp * 4 + su) * PV2_P_H1);
                }
            }
        }
    }
    /* [179:231] pending_pass or passed_cards, [231:283] received_cards */
    m = (s->phase == 1) ? s->pending_pass[player] : s->passed_cards[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv2_add_row256(h1, w1 + (size_t)(179 + c) * PV2_P_H1);
    }
    m = s->received_cards[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv2_add_row256(h1, w1 + (size_t)(231 + c) * PV2_P_H1);
    }
    /* [283:287] pass_direction, [287] phase, [288] pending_frac */
    if (s->pass_direction < 4) pv2_add_row256(h1, w1 + (size_t)(283 + s->pass_direction) * PV2_P_H1);
    if (s->phase == 1) {
        pv2_add_row256(h1, w1 + (size_t)287 * PV2_P_H1);
        int pc = __builtin_popcountll(s->pending_pass[player]);
        if (pc > 0) pv2_add_scaled256(h1, w1 + (size_t)288 * PV2_P_H1, (float)((double)pc / 3.0));
    }
    /* [289:497] played_by_rel[0..3] (completed tricks + current trick) */
    uint64_t pb[4] = { s->completed_by[0], s->completed_by[1], s->completed_by[2], s->completed_by[3] };
    for (int i = 0; i < s->trick_len; i++) {
        pb[s->trick_players[i]] |= (1ULL << s->trick_cards[i]);
    }
    for (int off = 0; off < 4; off++) {
        uint64_t pbm = pb[(player + off) & 3];
        size_t base_idx = (size_t)(289 + off * 52);
        while (pbm) {
            int c = __builtin_ctzll(pbm); pbm &= (pbm - 1ULL);
            pv2_add_row256(h1, w1 + (base_idx + (size_t)c) * PV2_P_H1);
        }
    }

    for (int j = 0; j < PV2_P_H1; j++) {
        if (h1[j] < 0.0f) h1[j] = 0.0f;
    }

    float h2[PV2_P_H2];
    for (int i = 0; i < PV2_P_H2; i++) {
        float sum = b2[i] + pv2_dot256(w2 + (size_t)i * PV2_P_H1, h1);
        h2[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    int cands[13];
    float logits[13];
    int n_c = 0;
    float max_l = -1e30f;
    uint64_t t = lm;
    while (t) {
        int c = __builtin_ctzll(t);
        t &= (t - 1ULL);
        float sum = b3[c] + pv2_dot64(w3 + (size_t)c * PV2_P_H2, h2);
        cands[n_c] = c;
        logits[n_c] = sum;
        if (sum > max_l) max_l = sum;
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

/* Sparse 56 -> 128 -> 64 -> 52 Pass-Policy evaluation for cards in `hand_mask`. */
static void pv2_eval_pass_logits(
    uint64_t hand_mask,
    int pass_dir,
    const float * __restrict wpass,
    float out_logits[52]
) {
    const float *w1 = wpass;
    const float *b1 = w1 + PV2_PASS_IN * PV2_PASS_H1;
    const float *w2 = b1 + PV2_PASS_H1;
    const float *b2 = w2 + PV2_PASS_H2 * PV2_PASS_H1;
    const float *w3 = b2 + PV2_PASS_H2;
    const float *b3 = w3 + PV2_PASS_OUT * PV2_PASS_H2;

    float h1[PV2_PASS_H1];
    memcpy(h1, b1, PV2_PASS_H1 * sizeof(float));

    uint64_t m = hand_mask;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv_add_row128(h1, w1 + (size_t)c * PV2_PASS_H1);
    }
    if (pass_dir >= 0 && pass_dir < 4) {
        pv_add_row128(h1, w1 + (size_t)(52 + pass_dir) * PV2_PASS_H1);
    }
    for (int j = 0; j < PV2_PASS_H1; j++) {
        if (h1[j] < 0.0f) h1[j] = 0.0f;
    }

    float h2[PV2_PASS_H2];
    for (int i = 0; i < PV2_PASS_H2; i++) {
        const float *row = w2 + (size_t)i * PV2_PASS_H1;
        float sum = b2[i];
        for (int j = 0; j < PV2_PASS_H1; j++) sum += row[j] * h1[j];
        h2[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    m = hand_mask;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        const float *row = w3 + (size_t)c * PV2_PASS_H2;
        float sum = b3[c];
        for (int j = 0; j < PV2_PASS_H2; j++) sum += row[j] * h2[j];
        out_logits[c] = sum;
    }
}

/* Sample/pick a 3-card pass bitmask using P_pass (or uniform random if wpass == NULL).
 * Adds Gumbel(0, 1) * temp noise to each card logit for realistic stochastic opponent passing. */
static uint64_t pv2_pick_pass_mask(
    uint64_t hand_mask,
    int pass_dir,
    const float * __restrict wpass,
    double temp,
    Rng *r
) {
    if (wpass == NULL) {
        uint64_t pk = 0ULL;
        for (int k = 0; k < 3; k++) {
            uint64_t rem = hand_mask & ~pk;
            int cnt = __builtin_popcountll(rem);
            if (cnt <= 0) break;
            pk |= (1ULL << pick_kth_bit(rem, (int)rng_bound(r, (uint32_t)cnt)));
        }
        return pk;
    }

    float logits[52];
    pv2_eval_pass_logits(hand_mask, pass_dir, wpass, logits);

    int cards[13];
    double scores[13];
    int n = 0;
    uint64_t m = hand_mask;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        double sc = (double)logits[c];
        if (temp > 1e-6) {
            double u = ((double)(rng_next(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            if (u < 1e-12) u = 1e-12;
            if (u > 1.0 - 1e-12) u = 1.0 - 1e-12;
            sc += temp * (-log(-log(u)));
        }
        cards[n] = c;
        scores[n] = sc;
        n++;
    }

    /* Select top 3 by score */
    uint64_t pk = 0ULL;
    for (int k = 0; k < 3 && k < n; k++) {
        int best = k;
        for (int j = k + 1; j < n; j++) {
            if (scores[j] > scores[best]) best = j;
        }
        int tc = cards[k]; cards[k] = cards[best]; cards[best] = tc;
        double ts = scores[k]; scores[k] = scores[best]; scores[best] = ts;
        pk |= (1ULL << cards[k]);
    }
    return pk;
}

/* Parity check helpers for PV2 V, P, and P_pass */
void c_pv2_eval_v_batch(
    const EnvState *envs, int n, const float *wv, float *out_scores_rel, float *out_tail_rel
) {
    for (int i = 0; i < n; i++) {
        double abs_sc[4], abs_tl[4];
        pv2_eval_value(&envs[i], wv, abs_sc, abs_tl);
        int ref = envs[i].current_player;
        for (int off = 0; off < 4; off++) {
            out_scores_rel[i * 4 + off] = (float)abs_sc[(ref + off) & 3];
            out_tail_rel[i * 4 + off] = (float)abs_tl[(ref + off) & 3];
        }
    }
}

void c_pv2_eval_p_batch(const EnvState *envs, int n, const float *wp, float *out_probs) {
    memset(out_probs, 0, (size_t)n * 52 * sizeof(float));
    for (int i = 0; i < n; i++) {
        uint64_t lm = legal_mask_u64(&envs[i]);
        pv2_eval_policy_probs(&envs[i], envs[i].current_player, lm, wp, out_probs + (size_t)i * 52);
    }
}

void c_pv2_eval_pass_batch(
    const uint64_t *hand_masks, const int32_t *pass_dirs, int n, const float *wpass, float *out_logits
) {
    memset(out_logits, 0, (size_t)n * 52 * sizeof(float));
    for (int i = 0; i < n; i++) {
        pv2_eval_pass_logits(hand_masks[i], pass_dirs[i], wpass, out_logits + (size_t)i * 52);
    }
}

void c_pv2_encode_v_batch(const EnvState *envs, int n, float *out_x) {
    for (int i = 0; i < n; i++) {
        nnue_encode_dense(&envs[i], envs[i].current_player, out_x + (size_t)i * PV2_V_IN);
    }
}

void c_pv2_encode_p_batch(const EnvState *envs, int n, float *out_x) {
    for (int i = 0; i < n; i++) {
        encode_pv2_p_one(&envs[i], envs[i].current_player, out_x + (size_t)i * PV2_P_IN);
    }
}

/* Solo 0-search Policy pick in Pure C (uses played_by[4] memory!). */
int c_pv2_policy_act(
    const ObsInput *obs,
    const float *wp,
    uint64_t my_passed_mask,
    uint64_t my_received_mask
) {
    EnvState s;
    memset(&s, 0, sizeof(EnvState));
    s.hands[obs->player] = obs->my_hand;
    s.played = obs->played;
    for (int p = 0; p < 4; p++) {
        s.completed_by[p] = obs->completed_by[p];
        s.scores[p] = obs->scores[p];
        s.voids[p] = obs->voids[p];
    }
    s.trick_len = obs->trick_len;
    for (int i = 0; i < obs->trick_len; i++) {
        s.trick_players[i] = obs->trick_players[i];
        s.trick_cards[i] = obs->trick_cards[i];
    }
    s.current_player = obs->player;
    s.trick_leader = obs->trick_leader;
    s.trick_index = obs->trick_index;
    s.hearts_broken = obs->hearts_broken;
    s.phase = obs->phase;
    s.pass_direction = obs->pass_direction;
    s.passed_cards[obs->player] = my_passed_mask;
    s.received_cards[obs->player] = my_received_mask;

    uint64_t lm = legal_mask_u64(&s);
    if (!lm) return -1;
    if (__builtin_popcountll(lm) == 1) return __builtin_ctzll(lm);

    float probs[52];
    pv2_eval_policy_probs(&s, obs->player, lm, wp, probs);
    int best = __builtin_ctzll(lm);
    float best_p = -1.0f;
    uint64_t t = lm;
    while (t) {
        int c = __builtin_ctzll(t); t &= (t - 1ULL);
        if (probs[c] > best_p) { best_p = probs[c]; best = c; }
    }
    return best;
}

/* Pure-C 286-Combo Passing using V_v2 (256x128) + realistic learned P_pass opponents! */
int c_pv2_pass_plan(
    const ObsInput *obs,
    const float *wv,
    const float *wpass,
    int num_worlds,
    double opp_pass_temp,
    int32_t out_best_three[3],
    uint64_t seed
) {
    uint64_t my_h = obs->my_hand;
    if (__builtin_popcountll(my_h) != 13) return 0;

    uint8_t cards[13];
    uint64_t tmp = my_h;
    for (int i = 0; i < 13; i++) {
        cards[i] = (uint8_t)__builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
    }

    uint64_t combo_masks[286];
    uint8_t combo_cards[286][3];
    int nc = 0;
    for (int i = 0; i < 13; i++) {
        for (int j = i + 1; j < 13; j++) {
            for (int k = j + 1; k < 13; k++) {
                combo_masks[nc] = (1ULL << cards[i]) | (1ULL << cards[j]) | (1ULL << cards[k]);
                combo_cards[nc][0] = cards[i];
                combo_cards[nc][1] = cards[j];
                combo_cards[nc][2] = cards[k];
                nc++;
            }
        }
    }

    double totals[286];
    memset(totals, 0, sizeof(totals));

    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);
    const int me = obs->player;
    const int p_dir = obs->pass_direction;

    EnvState base, sim;
    for (int wi = 0; wi < num_worlds; wi++) {
        if (!determinize_one(obs, &spec, &base, &r)) continue;

        uint64_t opp_pass[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            opp_pass[p] = pv2_pick_pass_mask(base.hands[p], p_dir, wpass, opp_pass_temp, &r);
        }
        int src_for_me = (me - p_dir) & 3;
        int dst_from_me = (me + p_dir) & 3;

        uint64_t pre_hands[4];
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            int src = (p - p_dir) & 3;
            uint64_t recv = (src == me) ? 0ULL : opp_pass[src];
            pre_hands[p] = (base.hands[p] & ~opp_pass[p]) | recv;
        }
        uint64_t my_recv = opp_pass[src_for_me];

        memset(&sim, 0, sizeof(EnvState));
        sim.moon_shooter = -1;

        for (int ci = 0; ci < 286; ci++) {
            uint64_t my_p = combo_masks[ci];
            for (int p = 0; p < 4; p++) sim.hands[p] = pre_hands[p];
            sim.hands[me] = (my_h & ~my_p) | my_recv;
            sim.hands[dst_from_me] |= my_p;

            int starter = 0;
            for (int p = 0; p < 4; p++) {
                if (sim.hands[p] & (1ULL << TWO_OF_CLUBS)) { starter = p; break; }
            }
            sim.current_player = (uint8_t)starter;
            sim.trick_leader = (uint8_t)starter;

            double pred[4];
            pv2_eval_value(&sim, wv, pred, NULL);
            totals[ci] += pred[me];
        }
    }

    int best_ci = 0;
    double best_val = totals[0];
    for (int ci = 1; ci < 286; ci++) {
        if (totals[ci] < best_val) {
            best_val = totals[ci];
            best_ci = ci;
        }
    }
    out_best_three[0] = (int32_t)combo_cards[best_ci][0];
    out_best_three[1] = (int32_t)combo_cards[best_ci][1];
    out_best_three[2] = (int32_t)combo_cards[best_ci][2];
    return 1;
}

/* Pure-C L6 v2a PUCT core (256x128 V_v2 + 497->256x128 P_v2 + optional rollout_blend + Maxn@9). */
static int c_puct_pv2_core(
    const ObsInput *obs,
    const float *wv,
    const float *wp,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    double rollout_blend,
    double dirichlet_eps,
    int endgame_trick,
    int endgame_worlds,
    uint64_t seed,
    float *out_root_pi,
    uint64_t my_passed_mask,
    uint64_t my_received_mask
) {
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState sim;
    if (!determinize_one(obs, &spec, &sim, &r)) return -1;
    sim.passed_cards[obs->player] = my_passed_mask;
    sim.received_cards[obs->player] = my_received_mask;
    sim.pass_direction = obs->pass_direction;

    uint64_t root_legal = legal_mask_u64(&sim);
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

    if (endgame_trick < HAND_SIZE && obs->trick_index >= endgame_trick && out_root_pi == NULL) {
        int eg = c_pimc_maxn_act(obs, endgame_worlds, 0, 120000, seed);
        if (eg >= 0) return eg;
    }

    int max_nodes = num_iterations * 14 + 256;
    PUCTNode *pool = (PUCTNode *)malloc((size_t)max_nodes * sizeof(PUCTNode));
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
    pv2_eval_policy_probs(&sim, obs->player, root_legal, wp, root_probs);

    if (dirichlet_eps > 1e-6 && root_cnt > 1) {
        double noise[13];
        double nsum = 0.0;
        int rc = 0;
        uint64_t rt = root_legal;
        while (rt) {
            rt &= (rt - 1ULL);
            double u = ((double)(rng_next(&r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double g = -log(u);
            noise[rc++] = g;
            nsum += g;
        }
        double inv_ns = (nsum > 1e-12) ? (1.0 / nsum) : (1.0 / (double)rc);
        rt = root_legal;
        for (int i = 0; i < rc; i++) {
            int c = __builtin_ctzll(rt);
            rt &= (rt - 1ULL);
            root_probs[c] = (float)((1.0 - dirichlet_eps) * root_probs[c] + dirichlet_eps * (noise[i] * inv_ns));
        }
    }

    uint64_t rt = root_legal;
    while (rt) {
        int c = __builtin_ctzll(rt);
        rt &= (rt - 1ULL);
        int ci = num_nodes++;
        PUCTNode *ch = &pool[ci];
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

    rng_seed(&r, seed ^ 0x9e3779b97f4a7c15ULL);
    const double inv_max = 1.0 / (double)MAX_HAND_POINTS;

    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_one(obs, &spec, &sim, &r)) continue;
        sim.passed_cards[obs->player] = my_passed_mask;
        sim.received_cards[obs->player] = my_received_mask;
        sim.pass_direction = obs->pass_direction;

        int node_idx = 0;

        while (!sim.done && pool[node_idx].expanded) {
            uint64_t lm = legal_mask_u64(&sim);
            if (!lm) break;

            uint64_t missing = lm & ~pool[node_idx].child_mask;
            if (missing && num_nodes + 13 < max_nodes) {
                float probs[52];
                pv2_eval_policy_probs(&sim, sim.current_player, lm, wp, probs);
                uint64_t mt = missing;
                while (mt) {
                    int mv = __builtin_ctzll(mt);
                    mt &= (mt - 1ULL);
                    int ci = num_nodes++;
                    PUCTNode *ch = &pool[ci];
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

            int legal_visits = 0;
            double legal_prior_sum = 0.0;
            double visited_q_sum = 0.0;
            int visited_cnt = 0;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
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
                ? (visited_q_sum / (double)visited_cnt - fpu_reduction)
                : 0.75;
            double sqrt_n = sqrt((double)(legal_visits + 1));
            double inv_p = (legal_prior_sum > 1e-9) ? (1.0 / legal_prior_sum) : 1.0;

            int best_idx = -1;
            double best_score = -1e18;
            int use_forced = (node_idx == 0 && dirichlet_eps > 1e-6 && out_root_pi != NULL && legal_visits > 0);
            int forced_idx = -1;
            double forced_best_pri = -1.0;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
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
                    double score = q + c_puct * p_norm * sqrt_n / (1.0 + (double)ch->visits);
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (forced_idx >= 0) best_idx = forced_idx;
            if (best_idx < 0) break;
            node_idx = best_idx;
            env_step_one(&sim, pool[node_idx].move);
            if (pool[node_idx].visits == 0) break;
        }

        if (!sim.done && !pool[node_idx].expanded && num_nodes + 13 < max_nodes) {
            uint64_t lm = legal_mask_u64(&sim);
            float probs[52];
            pv2_eval_policy_probs(&sim, sim.current_player, lm, wp, probs);
            uint64_t mt = lm;
            while (mt) {
                int mv = __builtin_ctzll(mt);
                mt &= (mt - 1ULL);
                int ci = num_nodes++;
                PUCTNode *ch = &pool[ci];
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
            for (int p = 0; p < 4; p++) rewards[p] = 1.0 - ((double)sim.scores[p] * inv_max);
        } else {
            double pred[4];
            pv2_eval_value(&sim, wv, pred, NULL);
            if (rollout_blend > 1e-6) {
                while (!sim.done) {
                    uint64_t lm = legal_mask_u64(&sim);
                    int cnt = __builtin_popcountll(lm);
                    env_step_one(&sim, pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt)));
                }
                for (int p = 0; p < 4; p++) {
                    double v_rew = 1.0 - pred[p];
                    double r_rew = 1.0 - ((double)sim.scores[p] * inv_max);
                    rewards[p] = (1.0 - rollout_blend) * v_rew + rollout_blend * r_rew;
                }
            } else {
                for (int p = 0; p < 4; p++) rewards[p] = 1.0 - pred[p];
            }
        }

        while (node_idx != -1) {
            PUCTNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) nd->total_reward += rewards[nd->player_just_moved];
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_ci = -1;
    int best_visits = -1;
    int total_visits = 0;
    double root_p_sum = 0.0;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        PUCTNode *ch = &pool[ci];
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
        if (total_visits > 0) {
            if (dirichlet_eps > 1e-6 && best_ci >= 0 && best_visits > 0) {
                /* KataGo Policy Target Pruning: strip forced-playout exploration noise */
                double inv_rp = (root_p_sum > 1e-9) ? (1.0 / root_p_sum) : 1.0;
                double sqrt_tot = sqrt((double)total_visits);
                PUCTNode *bch = &pool[best_ci];
                double q_star = bch->total_reward / (double)bch->visits;
                double p_star = (double)bch->prior * inv_rp;
                double puct_star = q_star + c_puct * p_star * sqrt_tot / (1.0 + (double)bch->visits);

                double pruned_w[52];
                memset(pruned_w, 0, sizeof(pruned_w));
                double w_sum = 0.0;
                for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
                    PUCTNode *ch = &pool[ci];
                    if (!((root_legal >> ch->move) & 1ULL) || ch->visits <= 0) continue;
                    int kept = ch->visits;
                    if (ci != best_ci) {
                        double p_norm = (double)ch->prior * inv_rp;
                        int n_forced = (int)floor(sqrt(2.0 * p_norm * (double)total_visits));
                        double q_c = ch->total_reward / (double)ch->visits;
                        if (q_c < puct_star) {
                            int min_keep = (int)ceil((c_puct * p_norm * sqrt_tot) / (puct_star - q_c) - 1.0);
                            if (min_keep < 0) min_keep = 0;
                            int floor_keep = ch->visits - n_forced;
                            if (floor_keep < 0) floor_keep = 0;
                            kept = (min_keep > floor_keep) ? min_keep : floor_keep;
                            if (kept > ch->visits) kept = ch->visits;
                            if (kept <= 1 && ch->visits <= n_forced) kept = 0;
                        }
                    }
                    pruned_w[ch->move] = (double)kept;
                    w_sum += (double)kept;
                }
                if (w_sum > 1e-9) {
                    double inv_ws = 1.0 / w_sum;
                    for (int c = 0; c < 52; c++) {
                        if (pruned_w[c] > 0.0) out_root_pi[c] = (float)(pruned_w[c] * inv_ws);
                    }
                } else {
                    out_root_pi[best_move] = 1.0f;
                }
            } else {
                float inv_tv = 1.0f / (float)total_visits;
                for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
                    PUCTNode *ch = &pool[ci];
                    if ((root_legal >> ch->move) & 1ULL) {
                        out_root_pi[ch->move] = (float)ch->visits * inv_tv;
                    }
                }
            }
        } else {
            out_root_pi[best_move] = 1.0f;
        }
    }

    free(pool);
    return best_move;
}

int c_puct_pv2_act(
    const ObsInput *obs,
    const float *wv,
    const float *wp,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    double rollout_blend,
    int endgame_trick,
    int endgame_worlds,
    uint64_t my_passed_mask,
    uint64_t my_received_mask,
    uint64_t seed
) {
    return c_puct_pv2_core(
        obs, wv, wp, num_iterations, c_puct, fpu_reduction, rollout_blend, 0.0,
        endgame_trick, endgame_worlds, seed, NULL, my_passed_mask, my_received_mask
    );
}

/* Round-0 Fast FlatMC(k) seed generator outputting V_v2 targets:
 * out_vy[i*8 + 0..3] = normalized final hand scores,
 * out_vy[i*8 + 4..7] = 1.0f if seat shot the moon else 0.0f. */
void c_generate_pv2_seed_data(
    int n_hands,
    int k_rollouts,
    double explore_eps,
    uint64_t seed,
    float *out_vx,
    float *out_vy,
    int32_t *out_v_count
) {
    Rng r;
    rng_seed(&r, seed);
    const float inv26 = 1.0f / 26.0f;
    int32_t total = 0;

    float h_vx[64 * PV2_V_IN];
    int32_t h_vref[64];

    for (int h = 0; h < n_hands; h++) {
        EnvState s;
        env_reset_one(&s, &r);
        int pd = h & 3;
        s.pass_direction = (uint8_t)pd;

        if (pd != 0) {
            s.phase = 1;
            s.current_player = 0;
            s.trick_leader = 0;
            for (int p = 0; p < 4; p++) {
                s.pending_pass[p] = pv2_pick_pass_mask(s.hands[p], pd, NULL, 0.0, &r);
            }
            env_finish_pass_swap(&s);
        }

        int n_rec = 0;
        for (int rp = 0; rp < 4; rp++) {
            nnue_encode_dense(&s, rp, h_vx + (size_t)n_rec * PV2_V_IN);
            h_vref[n_rec] = rp;
            n_rec++;
        }

        while (!s.done) {
            uint64_t lm = legal_mask_u64(&s);
            int cnt = __builtin_popcountll(lm);
            int mv;
            if (cnt == 1) {
                mv = __builtin_ctzll(lm);
            } else if (((double)(rng_next(&r) >> 11) * (1.0 / 9007199254740992.0)) < explore_eps) {
                mv = pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt));
            } else {
                ObsInput obs;
                obs_from_env(&s, s.current_player, &obs);
                mv = c_flatmc_act(&obs, k_rollouts, rng_next(&r));
                if (mv < 0) mv = __builtin_ctzll(lm);
            }
            env_step_one(&s, mv);
            if (!s.done && n_rec < 64) {
                nnue_encode_dense(&s, s.current_player, h_vx + (size_t)n_rec * PV2_V_IN);
                h_vref[n_rec] = s.current_player;
                n_rec++;
            }
        }

        for (int i = 0; i < n_rec; i++) {
            int ref = h_vref[i];
            memcpy(out_vx + (size_t)total * PV2_V_IN, h_vx + (size_t)i * PV2_V_IN, PV2_V_IN * sizeof(float));
            float *y = out_vy + (size_t)total * PV2_V_OUT;
            for (int off = 0; off < 4; off++) {
                int seat = (ref + off) & 3;
                y[off] = (float)s.scores[seat] * inv26;
                y[4 + off] = (s.moon_shooter == seat) ? 1.0f : 0.0f;
            }
            total++;
        }
    }
    *out_v_count = total;
}

/* L6 v2a Expert Iteration Self-Play Generator:
 * Records V (376 -> 8), P (497 + 52 mask -> 52 MCTS pi), AND P_pass (56 + 52 mask -> 52 pass target)! */
void c_generate_pv2_selfplay_data(
    int n_hands,
    int num_iterations,
    const float *wv,
    const float *wp,
    const float *wpass,
    double c_puct,
    double rollout_blend,
    double dirichlet_eps,
    double opp_pass_temp,
    int pass_worlds,
    int endgame_trick,
    uint64_t seed,
    float *out_vx,
    float *out_vy,
    int32_t *out_v_count,
    float *out_px,
    uint8_t *out_pmask,
    float *out_ppi,
    int32_t *out_p_count,
    float *out_pass_x,
    uint8_t *out_pass_mask,
    float *out_pass_y,
    int32_t *out_pass_count
) {
    Rng r;
    rng_seed(&r, seed);
    const float inv26 = 1.0f / 26.0f;

    int32_t v_total = 0;
    int32_t p_total = 0;
    int32_t pass_total = 0;

    float h_vx[64 * PV2_V_IN];
    int32_t h_vref[64];

    for (int h = 0; h < n_hands; h++) {
        EnvState s;
        env_reset_one(&s, &r);
        int pd = h & 3;
        s.pass_direction = (uint8_t)pd;

        if (pd != 0) {
            s.phase = 1;
            s.current_player = 0;
            s.trick_leader = 0;
            uint64_t pass_masks[4];
            for (int p = 0; p < 4; p++) {
                uint64_t hh = s.hands[p];
                /* 85% 286-combo value passing (recorded to train P_pass!), 15% random exploration */
                if (wv != NULL && (rng_next(&r) & 1023ULL) >= 154ULL) {
                    ObsInput obs;
                    obs_from_env(&s, p, &obs);
                    int32_t best3[3];
                    if (c_pv2_pass_plan(&obs, wv, wpass, pass_worlds, opp_pass_temp, best3, rng_next(&r))) {
                        uint64_t pm = (1ULL << best3[0]) | (1ULL << best3[1]) | (1ULL << best3[2]);
                        pass_masks[p] = pm;

                        encode_pv2_pass_one(hh, pd, out_pass_x + (size_t)pass_total * PV2_PASS_IN);
                        uint8_t *hm = out_pass_mask + (size_t)pass_total * 52;
                        float *ty = out_pass_y + (size_t)pass_total * 52;
                        memset(hm, 0, 52);
                        memset(ty, 0, 52 * sizeof(float));
                        uint64_t tm = hh;
                        while (tm) {
                            int c = __builtin_ctzll(tm); tm &= (tm - 1ULL);
                            hm[c] = 1;
                        }
                        ty[best3[0]] = 1.0f;
                        ty[best3[1]] = 1.0f;
                        ty[best3[2]] = 1.0f;
                        pass_total++;
                        continue;
                    }
                }
                pass_masks[p] = pv2_pick_pass_mask(hh, pd, NULL, 0.0, &r);
            }
            for (int p = 0; p < 4; p++) s.pending_pass[p] = pass_masks[p];
            env_finish_pass_swap(&s);
        }

        int n_vrec = 0;
        for (int rp = 0; rp < 4; rp++) {
            nnue_encode_dense(&s, rp, h_vx + (size_t)n_vrec * PV2_V_IN);
            h_vref[n_vrec] = rp;
            n_vrec++;
        }

        while (!s.done) {
            uint64_t lm = legal_mask_u64(&s);
            int cnt = __builtin_popcountll(lm);
            int p = s.current_player;
            int mv;
            if (cnt == 1) {
                mv = __builtin_ctzll(lm);
            } else if (endgame_trick < HAND_SIZE && s.trick_index >= endgame_trick) {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                mv = c_pimc_maxn_act(&obs, 8, 0, 60000, rng_next(&r));
                if (mv < 0) mv = __builtin_ctzll(lm);
            } else {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                float pi[52];
                mv = c_puct_pv2_core(
                    &obs, wv, wp, num_iterations, c_puct, 0.08, rollout_blend, dirichlet_eps,
                    13, 0, rng_next(&r), pi, s.passed_cards[p], s.received_cards[p]
                );
                if (mv < 0) mv = __builtin_ctzll(lm);

                /* Record 497-feature Policy target (with played_by[4] memory!) */
                encode_pv2_p_one(&s, p, out_px + (size_t)p_total * PV2_P_IN);
                uint8_t *mrow = out_pmask + (size_t)p_total * 52;
                memset(mrow, 0, 52);
                uint64_t t = lm;
                while (t) {
                    int c = __builtin_ctzll(t); t &= (t - 1ULL);
                    mrow[c] = 1;
                }
                memcpy(out_ppi + (size_t)p_total * 52, pi, 52 * sizeof(float));
                p_total++;

                if (s.trick_index < 4 && (rng_next(&r) & 3ULL) == 0ULL) {
                    double u = ((double)(rng_next(&r) >> 11)) * (1.0 / 9007199254740992.0);
                    double acc = 0.0;
                    t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        acc += (double)pi[c];
                        if (u <= acc) { mv = c; break; }
                    }
                }
            }
            env_step_one(&s, mv);
            if (!s.done && n_vrec < 64) {
                nnue_encode_dense(&s, s.current_player, h_vx + (size_t)n_vrec * PV2_V_IN);
                h_vref[n_vrec] = s.current_player;
                n_vrec++;
            }
        }

        for (int i = 0; i < n_vrec; i++) {
            int ref = h_vref[i];
            memcpy(out_vx + (size_t)v_total * PV2_V_IN, h_vx + (size_t)i * PV2_V_IN, PV2_V_IN * sizeof(float));
            float *y = out_vy + (size_t)v_total * PV2_V_OUT;
            for (int off = 0; off < 4; off++) {
                int seat = (ref + off) & 3;
                y[off] = (float)s.scores[seat] * inv26;
                y[4 + off] = (s.moon_shooter == seat) ? 1.0f : 0.0f;
            }
            v_total++;
        }
    }

    *out_v_count = v_total;
    *out_p_count = p_total;
    *out_pass_count = pass_total;
}

/* =========================================================================
 * Level 6 v2b (Stage 2): Pure-C Learned Belief-Weighted Determinization
 *   - B: 497 -> 256 (ReLU) -> 64 (ReLU) -> 156 (52 cards x 3 rel opponents: Left/Across/Right)
 *   - Runs ONCE per turn at the root (~2.5 us), Sinkhorn-normalized to respect
 *     exact remaining hand sizes + legal voids, then feeds PUCT & Max^n@9!
 * 100% general hidden-assignment pattern — zero Hearts rules hardcoded.
 * ========================================================================= */

#define PV2_B_IN  497
#define PV2_B_H1  256
#define PV2_B_H2  64
#define PV2_B_OUT 156  /* 52 * 3: card c, relative opp 0=Left, 1=Across, 2=Right */

int c_pv2_b_floats(void) {
    return PV2_B_IN * PV2_B_H1 + PV2_B_H1 + PV2_B_H1 * PV2_B_H2 + PV2_B_H2 + PV2_B_H2 * PV2_B_OUT + PV2_B_OUT;
}

/* Sparse 497 -> 256 -> 64 -> 156 Belief Net raw logits for all cards in `query_mask`. */
static void pv2_eval_belief_logits(
    const EnvState *s,
    int player,
    uint64_t query_mask,
    const float * __restrict wb,
    float out_logits[52][3]
) {
    const float *w1 = wb;
    const float *b1 = w1 + PV2_B_IN * PV2_B_H1;
    const float *w2 = b1 + PV2_B_H1;
    const float *b2 = w2 + PV2_B_H2 * PV2_B_H1;
    const float *w3 = b2 + PV2_B_H2;
    const float *b3 = w3 + PV2_B_OUT * PV2_B_H2;

    float h1[PV2_B_H1];
    memcpy(h1, b1, PV2_B_H1 * sizeof(float));

    uint64_t m = s->hands[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv2_add_row256(h1, w1 + (size_t)c * PV2_B_H1);
    }
    m = s->played;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv2_add_row256(h1, w1 + (size_t)(52 + c) * PV2_B_H1);
    }
    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            pv2_add_row256(h1, w1 + (size_t)(104 + s->trick_cards[i]) * PV2_B_H1);
        }
        pv2_add_row256(h1, w1 + (size_t)(156 + (s->trick_cards[0] / 13)) * PV2_B_H1);
    }
    if (s->trick_index > 0) pv2_add_scaled256(h1, w1 + (size_t)160 * PV2_B_H1, (float)((double)s->trick_index / 12.0));
    if (s->trick_len > 0) pv2_add_scaled256(h1, w1 + (size_t)161 * PV2_B_H1, (float)((double)s->trick_len / 3.0));
    if (s->hearts_broken) pv2_add_row256(h1, w1 + (size_t)162 * PV2_B_H1);

    const float inv26 = 1.0f / 26.0f;
    for (int off = 0; off < 4; off++) {
        uint8_t sc = s->scores[(player + off) & 3];
        if (sc > 0) pv2_add_scaled256(h1, w1 + (size_t)(163 + off) * PV2_B_H1, (float)sc * inv26);
    }
    for (int opp = 0; opp < 3; opp++) {
        uint8_t vd = s->voids[(player + opp + 1) & 3];
        if (vd) {
            for (int su = 0; su < 4; su++) {
                if (vd & (1u << su)) {
                    pv2_add_row256(h1, w1 + (size_t)(167 + opp * 4 + su) * PV2_B_H1);
                }
            }
        }
    }
    m = (s->phase == 1) ? s->pending_pass[player] : s->passed_cards[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv2_add_row256(h1, w1 + (size_t)(179 + c) * PV2_B_H1);
    }
    m = s->received_cards[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv2_add_row256(h1, w1 + (size_t)(231 + c) * PV2_B_H1);
    }
    if (s->pass_direction < 4) pv2_add_row256(h1, w1 + (size_t)(283 + s->pass_direction) * PV2_B_H1);
    if (s->phase == 1) {
        pv2_add_row256(h1, w1 + (size_t)287 * PV2_B_H1);
        int pc = __builtin_popcountll(s->pending_pass[player]);
        if (pc > 0) pv2_add_scaled256(h1, w1 + (size_t)288 * PV2_B_H1, (float)((double)pc / 3.0));
    }
    uint64_t pb[4] = { s->completed_by[0], s->completed_by[1], s->completed_by[2], s->completed_by[3] };
    for (int i = 0; i < s->trick_len; i++) {
        pb[s->trick_players[i]] |= (1ULL << s->trick_cards[i]);
    }
    for (int off = 0; off < 4; off++) {
        uint64_t pbm = pb[(player + off) & 3];
        size_t base_idx = (size_t)(289 + off * 52);
        while (pbm) {
            int c = __builtin_ctzll(pbm); pbm &= (pbm - 1ULL);
            pv2_add_row256(h1, w1 + (base_idx + (size_t)c) * PV2_B_H1);
        }
    }

    for (int j = 0; j < PV2_B_H1; j++) {
        if (h1[j] < 0.0f) h1[j] = 0.0f;
    }

    float h2[PV2_B_H2];
    for (int i = 0; i < PV2_B_H2; i++) {
        float sum = b2[i] + pv2_dot256(w2 + (size_t)i * PV2_B_H1, h1);
        h2[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    uint64_t q = query_mask;
    while (q) {
        int c = __builtin_ctzll(q); q &= (q - 1ULL);
        for (int o = 0; o < 3; o++) {
            int idx = c * 3 + o;
            out_logits[c][o] = b3[idx] + pv2_dot64(w3 + (size_t)idx * PV2_B_H2, h2);
        }
    }
}

/* Parity helper: compute raw (N, 52, 3) logits across a VecHeartsEnv batch. */
void c_pv2_eval_b_batch(const EnvState *envs, int n, const float *wb, float *out_logits) {
    memset(out_logits, 0, (size_t)n * 52 * 3 * sizeof(float));
    for (int i = 0; i < n; i++) {
        float tmp[52][3];
        pv2_eval_belief_logits(&envs[i], envs[i].current_player, FULL_DECK_MASK, wb, tmp);
        memcpy(out_logits + (size_t)i * 52 * 3, tmp, sizeof(tmp));
    }
}

/* Precomputed Sinkhorn-calibrated belief table for one turn's DetSpec.
 * w[i][k] is the calibrated probability that spec->cards[i] belongs to spec->others[k]. */
typedef struct {
    double w[52][3];
    int deg[52];
    int valid;
} BeliefTable;

static void pv2_build_belief_table(
    const ObsInput *obs,
    const DetSpec *spec,
    const float *wb,
    double tau,
    uint64_t my_passed_mask,
    uint64_t my_received_mask,
    BeliefTable *bt
) {
    bt->valid = 0;
    if (wb == NULL || spec->n_cards <= 0) return;

    EnvState root;
    memset(&root, 0, sizeof(EnvState));
    root.hands[obs->player] = obs->my_hand;
    root.played = obs->played;
    for (int p = 0; p < 4; p++) {
        root.completed_by[p] = obs->completed_by[p];
        root.scores[p] = obs->scores[p];
        root.voids[p] = obs->voids[p];
    }
    root.trick_len = obs->trick_len;
    for (int i = 0; i < obs->trick_len; i++) {
        root.trick_players[i] = obs->trick_players[i];
        root.trick_cards[i] = obs->trick_cards[i];
    }
    root.current_player = obs->player;
    root.trick_leader = obs->trick_leader;
    root.trick_index = obs->trick_index;
    root.hearts_broken = obs->hearts_broken;
    root.phase = obs->phase;
    root.pass_direction = obs->pass_direction;
    root.passed_cards[obs->player] = my_passed_mask;
    root.received_cards[obs->player] = my_received_mask;

    uint64_t qmask = 0ULL;
    for (int i = 0; i < spec->n_cards; i++) qmask |= (1ULL << spec->cards[i]);

    float raw[52][3];
    pv2_eval_belief_logits(&root, obs->player, qmask, wb, raw);

    /* Map spec->others[k] (absolute seat) -> relative opp index 0=Left, 1=Across, 2=Right! */
    int rel_map[3];
    for (int k = 0; k < 3; k++) {
        rel_map[k] = ((spec->others[k] - (int)obs->player) & 3) - 1;
    }

    double inv_tau = (tau > 1e-3) ? (1.0 / tau) : 1.0;
    int n = spec->n_cards;
    for (int i = 0; i < n; i++) {
        int c = spec->cards[i];
        uint8_t sb = (uint8_t)(1u << (c / 13));
        double max_l = -1e30;
        int d = 0;
        for (int k = 0; k < 3; k++) {
            if (spec->needed[k] > 0 && !(spec->void_bits[k] & sb)) {
                double lv = (double)raw[c][rel_map[k]] * inv_tau;
                if (lv > max_l) max_l = lv;
                d++;
            }
        }
        bt->deg[i] = d;
        double rsum = 0.0;
        for (int k = 0; k < 3; k++) {
            if (spec->needed[k] > 0 && !(spec->void_bits[k] & sb)) {
                double ex = exp((double)raw[c][rel_map[k]] * inv_tau - max_l);
                if (ex < 1e-6) ex = 1e-6;
                bt->w[i][k] = ex;
                rsum += ex;
            } else {
                bt->w[i][k] = 0.0;
            }
        }
        if (rsum > 1e-12) {
            double inv = 1.0 / rsum;
            for (int k = 0; k < 3; k++) bt->w[i][k] *= inv;
        }
    }

    /* 5-step Sinkhorn scaling: balance row sums = 1 and column sums = needed[k] */
    for (int it = 0; it < 5; it++) {
        double csum[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < n; i++) {
            csum[0] += bt->w[i][0];
            csum[1] += bt->w[i][1];
            csum[2] += bt->w[i][2];
        }
        double cscale[3];
        for (int k = 0; k < 3; k++) {
            cscale[k] = (spec->needed[k] > 0 && csum[k] > 1e-12) ? ((double)spec->needed[k] / csum[k]) : 0.0;
        }
        for (int i = 0; i < n; i++) {
            double rsum = 0.0;
            for (int k = 0; k < 3; k++) {
                bt->w[i][k] *= cscale[k];
                rsum += bt->w[i][k];
            }
            if (rsum > 1e-12) {
                double inv = 1.0 / rsum;
                for (int k = 0; k < 3; k++) bt->w[i][k] *= inv;
            }
        }
    }
    bt->valid = 1;
}

/* Inspect Sinkhorn-calibrated belief probabilities (52 x 3: Left/Across/Right) from Python for diagnostics! */
void c_pv2_eval_b_obs(
    const ObsInput *obs,
    const float *wb,
    double tau,
    uint64_t my_passed_mask,
    uint64_t my_received_mask,
    float out_probs[52 * 3]
) {
    memset(out_probs, 0, 52 * 3 * sizeof(float));
    DetSpec spec;
    build_det_spec(obs, &spec);
    BeliefTable bt;
    pv2_build_belief_table(obs, &spec, wb, tau, my_passed_mask, my_received_mask, &bt);
    if (!bt.valid) return;
    int rel_map[3];
    for (int k = 0; k < 3; k++) rel_map[k] = ((spec.others[k] - (int)obs->player) & 3) - 1;
    for (int i = 0; i < spec.n_cards; i++) {
        int c = spec.cards[i];
        for (int k = 0; k < 3; k++) {
            out_probs[c * 3 + rel_map[k]] = (float)bt.w[i][k];
        }
    }
}

/* Sample one legal hidden deal weighted by Sinkhorn BeliefTable `bt`.
 * Processes degree 1 (forced), then 2, then 3 in randomized order within each bucket
 * for zero card-order bias, with fast retry and deterministic fallback to determinize_one. */
static int determinize_weighted(
    const ObsInput *obs,
    const DetSpec *spec,
    const BeliefTable *bt,
    EnvState *out,
    Rng *r
) {
    if (bt == NULL || !bt->valid || spec->n_cards <= 0) {
        return determinize_one(obs, spec, out, r);
    }

    int n = spec->n_cards;
    int idx_order[52];

    for (int attempt = 0; attempt < 24; attempt++) {
        int bstart = 0;
        for (int d = 1; d <= 3; d++) {
            int s0 = bstart;
            for (int i = 0; i < n; i++) {
                if (bt->deg[i] == d) idx_order[bstart++] = i;
            }
            for (int i = bstart - 1; i > s0; i--) {
                uint32_t j = (uint32_t)s0 + rng_bound(r, (uint32_t)(i - s0 + 1));
                int tmp = idx_order[i]; idx_order[i] = idx_order[j]; idx_order[j] = tmp;
            }
        }

        int rem[3] = { spec->needed[0], spec->needed[1], spec->needed[2] };
        uint64_t h[3] = { 0ULL, 0ULL, 0ULL };
        int ok = 1;
        for (int pos = 0; pos < n; pos++) {
            int idx = idx_order[pos];
            int c = spec->cards[idx];
            double p0 = (rem[0] > 0) ? (bt->w[idx][0] * (double)rem[0]) : 0.0;
            double p1 = (rem[1] > 0) ? (bt->w[idx][1] * (double)rem[1]) : 0.0;
            double p2 = (rem[2] > 0) ? (bt->w[idx][2] * (double)rem[2]) : 0.0;
            double tot = p0 + p1 + p2;
            if (tot <= 1e-15) { ok = 0; break; }

            double u = ((double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0)) * tot;
            int pick = (u < p0) ? 0 : ((u < p0 + p1) ? 1 : 2);
            if (rem[pick] <= 0) {
                /* Floating-point boundary guard */
                if (p0 > 0.0) pick = 0;
                else if (p1 > 0.0) pick = 1;
                else pick = 2;
            }
            h[pick] |= (1ULL << c);
            rem[pick]--;
        }

        if (ok && rem[0] == 0 && rem[1] == 0 && rem[2] == 0) {
            memset(out, 0, sizeof(EnvState));
            out->moon_shooter = -1;
            out->hands[obs->player] = obs->my_hand;
            out->played = obs->played;
            for (int p = 0; p < 4; p++) {
                out->completed_by[p] = obs->completed_by[p];
                out->scores[p] = obs->scores[p];
                out->voids[p] = obs->voids[p];
            }
            for (int i = 0; i < obs->trick_len; i++) {
                out->trick_players[i] = obs->trick_players[i];
                out->trick_cards[i] = obs->trick_cards[i];
            }
            out->current_player = obs->player;
            out->trick_leader = obs->trick_leader;
            out->trick_index = obs->trick_index;
            out->trick_len = obs->trick_len;
            out->hearts_broken = obs->hearts_broken;
            out->done = (obs->trick_index == HAND_SIZE) ? 1 : 0;
            for (int k = 0; k < 3; k++) {
                out->hands[spec->others[k]] = h[k] | spec->pinned_for_other[k];
            }
            return 1;
        }
    }

    return determinize_one(obs, spec, out, r);
}

/* Exact PIMC-Max^n Endgame Solver using Belief-Weighted Determinization! */
static int c_pimc_maxn_weighted_act(
    const ObsInput *obs,
    const DetSpec *spec,
    const BeliefTable *bt,
    int num_worlds,
    int use_match_utility,
    int node_limit,
    uint64_t seed
) {
    Rng r;
    rng_seed(&r, seed);
    EnvState world;
    if (!determinize_weighted(obs, spec, bt, &world, &r)) return -1;
    uint64_t root_legal = legal_mask_u64(&world);
    int n_legal = __builtin_popcountll(root_legal);
    if (n_legal <= 1) return root_legal ? __builtin_ctzll(root_legal) : -1;

    int legal_cards[13];
    uint64_t tmp = root_legal;
    for (int i = 0; i < n_legal; i++) {
        legal_cards[i] = __builtin_ctzll(tmp);
        tmp &= (tmp - 1ULL);
    }

    MaxnTTEntry *tt = (MaxnTTEntry *)calloc(MAXN_TT_SIZE, sizeof(MaxnTTEntry));
    if (!tt) return legal_cards[0];

    double totals[13];
    memset(totals, 0, sizeof(totals));
    int me = obs->player;

    MaxnCtx ctx;
    ctx.tt = tt;
    ctx.gen = 0;
    ctx.node_limit = (node_limit > 0) ? node_limit : 120000;
    ctx.use_match_utility = use_match_utility;
    ctx.obs = obs;
    ctx.r = &r;

    rng_seed(&r, seed);
    for (int w = 0; w < num_worlds; w++) {
        if (!determinize_weighted(obs, spec, bt, &world, &r)) continue;
        ctx.gen++;
        for (int i = 0; i < n_legal; i++) {
            ctx.nodes = 0;
            EnvState nxt = world;
            env_step_one(&nxt, legal_cards[i]);
            double v[4];
            maxn_search(&nxt, &ctx, v);
            totals[i] += v[me];
        }
    }

    free(tt);

    int best_i = 0;
    for (int i = 1; i < n_legal; i++) {
        if (totals[i] > totals[best_i]) best_i = i;
    }
    return legal_cards[best_i];
}

/* L6 v2b PUCT + Belief-Weighted Determinization (both PUCT tree and Max^n@9 use B!). */
int c_puct_pv2_belief_act(
    const ObsInput *obs,
    const float *wv,
    const float *wp,
    const float *wb,
    double belief_tau,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    double rollout_blend,
    int endgame_trick,
    int endgame_worlds,
    uint64_t my_passed_mask,
    uint64_t my_received_mask,
    uint64_t seed
) {
    if (wb == NULL) {
        return c_puct_pv2_act(
            obs, wv, wp, num_iterations, c_puct, fpu_reduction, rollout_blend,
            endgame_trick, endgame_worlds, my_passed_mask, my_received_mask, seed
        );
    }

    DetSpec spec;
    build_det_spec(obs, &spec);
    BeliefTable bt;
    pv2_build_belief_table(obs, &spec, wb, belief_tau, my_passed_mask, my_received_mask, &bt);

    Rng r;
    rng_seed(&r, seed);
    EnvState sim;
    if (!determinize_weighted(obs, &spec, &bt, &sim, &r)) return -1;
    sim.passed_cards[obs->player] = my_passed_mask;
    sim.received_cards[obs->player] = my_received_mask;
    sim.pass_direction = obs->pass_direction;

    uint64_t root_legal = legal_mask_u64(&sim);
    if (!root_legal) return -1;
    int root_cnt = __builtin_popcountll(root_legal);
    if (root_cnt == 1) return __builtin_ctzll(root_legal);

    if (endgame_trick < HAND_SIZE && obs->trick_index >= endgame_trick) {
        int eg = c_pimc_maxn_weighted_act(obs, &spec, &bt, endgame_worlds, 0, 120000, seed);
        if (eg >= 0) return eg;
    }

    int max_nodes = num_iterations * 14 + 256;
    PUCTNode *pool = (PUCTNode *)malloc((size_t)max_nodes * sizeof(PUCTNode));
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
    pv2_eval_policy_probs(&sim, obs->player, root_legal, wp, root_probs);

    uint64_t rt = root_legal;
    while (rt) {
        int c = __builtin_ctzll(rt);
        rt &= (rt - 1ULL);
        int ci = num_nodes++;
        PUCTNode *ch = &pool[ci];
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

    rng_seed(&r, seed ^ 0x9e3779b97f4a7c15ULL);
    const double inv_max = 1.0 / (double)MAX_HAND_POINTS;

    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_weighted(obs, &spec, &bt, &sim, &r)) continue;
        sim.passed_cards[obs->player] = my_passed_mask;
        sim.received_cards[obs->player] = my_received_mask;
        sim.pass_direction = obs->pass_direction;

        int node_idx = 0;

        while (!sim.done && pool[node_idx].expanded) {
            uint64_t lm = legal_mask_u64(&sim);
            if (!lm) break;

            uint64_t missing = lm & ~pool[node_idx].child_mask;
            if (missing && num_nodes + 13 < max_nodes) {
                float probs[52];
                pv2_eval_policy_probs(&sim, sim.current_player, lm, wp, probs);
                uint64_t mt = missing;
                while (mt) {
                    int mv = __builtin_ctzll(mt);
                    mt &= (mt - 1ULL);
                    int ci = num_nodes++;
                    PUCTNode *ch = &pool[ci];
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

            int legal_visits = 0;
            double legal_prior_sum = 0.0;
            double visited_q_sum = 0.0;
            int visited_cnt = 0;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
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
                ? (visited_q_sum / (double)visited_cnt - fpu_reduction)
                : 0.75;
            double sqrt_n = sqrt((double)(legal_visits + 1));
            double inv_p = (legal_prior_sum > 1e-9) ? (1.0 / legal_prior_sum) : 1.0;

            int best_idx = -1;
            double best_score = -1e18;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    double q = (ch->visits > 0) ? (ch->total_reward / (double)ch->visits) : fpu_val;
                    double p_norm = (double)ch->prior * inv_p;
                    double score = q + c_puct * p_norm * sqrt_n / (1.0 + (double)ch->visits);
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (best_idx < 0) break;
            node_idx = best_idx;
            env_step_one(&sim, pool[node_idx].move);
            if (pool[node_idx].visits == 0) break;
        }

        if (!sim.done && !pool[node_idx].expanded && num_nodes + 13 < max_nodes) {
            uint64_t lm = legal_mask_u64(&sim);
            float probs[52];
            pv2_eval_policy_probs(&sim, sim.current_player, lm, wp, probs);
            uint64_t mt = lm;
            while (mt) {
                int mv = __builtin_ctzll(mt);
                mt &= (mt - 1ULL);
                int ci = num_nodes++;
                PUCTNode *ch = &pool[ci];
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
            for (int p = 0; p < 4; p++) rewards[p] = 1.0 - ((double)sim.scores[p] * inv_max);
        } else {
            double pred[4];
            pv2_eval_value(&sim, wv, pred, NULL);
            if (rollout_blend > 1e-6) {
                while (!sim.done) {
                    uint64_t lm = legal_mask_u64(&sim);
                    int cnt = __builtin_popcountll(lm);
                    env_step_one(&sim, pick_kth_bit(lm, (int)rng_bound(&r, (uint32_t)cnt)));
                }
                for (int p = 0; p < 4; p++) {
                    double v_rew = 1.0 - pred[p];
                    double r_rew = 1.0 - ((double)sim.scores[p] * inv_max);
                    rewards[p] = (1.0 - rollout_blend) * v_rew + rollout_blend * r_rew;
                }
            } else {
                for (int p = 0; p < 4; p++) rewards[p] = 1.0 - pred[p];
            }
        }

        while (node_idx != -1) {
            PUCTNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) nd->total_reward += rewards[nd->player_just_moved];
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_visits = -1;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        PUCTNode *ch = &pool[ci];
        if (((root_legal >> ch->move) & 1ULL) && ch->visits > best_visits) {
            best_visits = ch->visits;
            best_move = ch->move;
        }
    }
    free(pool);
    return best_move;
}

/* Fast supervised Belief dataset generator from frozen L6-v2a self-play.
 * Records (bx[497], by[52]) where by[c] in {0=Left, 1=Across, 2=Right} for unknown cards, else -1. */
void c_generate_pv2_belief_data(
    int n_hands,
    int num_iterations,
    const float *wv,
    const float *wp,
    const float *wpass,
    int pass_worlds,
    double opp_pass_temp,
    int endgame_trick,
    uint64_t seed,
    float *out_bx,
    int8_t *out_by,
    int32_t *out_b_count
) {
    Rng r;
    rng_seed(&r, seed);
    int32_t total = 0;

    for (int h = 0; h < n_hands; h++) {
        EnvState s;
        env_reset_one(&s, &r);
        int pd = h & 3;
        s.pass_direction = (uint8_t)pd;

        if (pd != 0) {
            s.phase = 1;
            s.current_player = 0;
            s.trick_leader = 0;
            uint64_t pass_masks[4];
            for (int p = 0; p < 4; p++) {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                int32_t best3[3];
                if (c_pv2_pass_plan(&obs, wv, wpass, pass_worlds, opp_pass_temp, best3, rng_next(&r))) {
                    pass_masks[p] = (1ULL << best3[0]) | (1ULL << best3[1]) | (1ULL << best3[2]);
                } else {
                    pass_masks[p] = pv2_pick_pass_mask(s.hands[p], pd, wpass, opp_pass_temp, &r);
                }
            }
            for (int p = 0; p < 4; p++) s.pending_pass[p] = pass_masks[p];
            env_finish_pass_swap(&s);
        }

        while (!s.done) {
            int p = s.current_player;
            uint64_t lm = legal_mask_u64(&s);
            int cnt = __builtin_popcountll(lm);

            /* Record belief snapshot on Tricks 0..11 whenever >= 1 unknown card exists */
            if (s.trick_index < 12) {
                uint64_t pinned = (pd != 0) ? (s.passed_cards[p] & ~s.played) : 0ULL;
                uint64_t known = s.hands[p] | s.played | pinned;
                uint64_t unknown = FULL_DECK_MASK & ~known;
                if (unknown) {
                    encode_pv2_p_one(&s, p, out_bx + (size_t)total * PV2_B_IN);
                    int8_t *y = out_by + (size_t)total * 52;
                    memset(y, -1, 52);
                    for (int rel = 0; rel < 3; rel++) {
                        int seat = (p + rel + 1) & 3;
                        uint64_t uh = s.hands[seat] & unknown;
                        while (uh) {
                            int c = __builtin_ctzll(uh); uh &= (uh - 1ULL);
                            y[c] = (int8_t)rel;
                        }
                    }
                    total++;
                }
            }

            int mv;
            if (cnt == 1) {
                mv = __builtin_ctzll(lm);
            } else if (endgame_trick < HAND_SIZE && s.trick_index >= endgame_trick) {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                mv = c_pimc_maxn_act(&obs, 8, 0, 60000, rng_next(&r));
                if (mv < 0) mv = __builtin_ctzll(lm);
            } else if (num_iterations <= 0) {
                float probs[52];
                pv2_eval_policy_probs(&s, p, lm, wp, probs);
                mv = __builtin_ctzll(lm);
                float bp = -1.0f;
                uint64_t t = lm;
                while (t) {
                    int c = __builtin_ctzll(t); t &= (t - 1ULL);
                    if (probs[c] > bp) { bp = probs[c]; mv = c; }
                }
            } else {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                mv = c_puct_pv2_core(
                    &obs, wv, wp, num_iterations, 1.25, 0.08, 0.0, 0.0,
                    13, 0, rng_next(&r), NULL, s.passed_cards[p], s.received_cards[p]
                );
                if (mv < 0) mv = __builtin_ctzll(lm);
            }
            env_step_one(&s, mv);
        }
    }

    *out_b_count = total;
}

/* Diagnostic sampler for unit tests: sample K belief-weighted deals and count card placements. */
void c_pv2_sample_weighted_counts(
    const ObsInput *obs,
    const float *wb,
    double tau,
    uint64_t my_passed_mask,
    uint64_t my_received_mask,
    int num_samples,
    uint64_t seed,
    int32_t out_counts[52 * 4]
) {
    memset(out_counts, 0, 52 * 4 * sizeof(int32_t));
    DetSpec spec;
    build_det_spec(obs, &spec);
    BeliefTable bt;
    pv2_build_belief_table(obs, &spec, wb, tau, my_passed_mask, my_received_mask, &bt);
    Rng r;
    rng_seed(&r, seed);
    EnvState sim;
    for (int i = 0; i < num_samples; i++) {
        if (!determinize_weighted(obs, &spec, &bt, &sim, &r)) continue;
        for (int p = 0; p < 4; p++) {
            uint64_t h = sim.hands[p];
            while (h) {
                int c = __builtin_ctzll(h); h &= (h - 1ULL);
                out_counts[c * 4 + p]++;
            }
        }
    }
}

/* =========================================================================
 * Stage 3 (L6 v2c): KataGo Playout Cap Randomization + Past-Checkpoint League
 *   - 100% general AlphaZero scaling speedup (zero game-specific rules):
 *     * On `full_prob` (~25%) of main-agent plies: deep PUCT (`full_iters`=480,
 *       Dirichlet noise) -> recorded as ultra-sharp Policy target!
 *     * On remaining plies: fast PUCT (`fast_iters`=80, no noise) -> 1.4x more
 *       full hands/min for Value training without noisy low-N Policy targets!
 *     * On `league_prob` (~15%) of hands: 2 random seats use frozen past-checkpoint
 *       weights `(wv_opp, wp_opp)` for playstyle diversity & anti-forgetting!
 * ========================================================================= */
void c_generate_pv2_katago_data(
    int n_hands,
    int full_iters,
    int fast_iters,
    double full_prob,
    const float *wv,
    const float *wp,
    const float *wpass,
    const float *wv_opp,
    const float *wp_opp,
    double league_prob,
    double c_puct,
    double dirichlet_eps,
    double opp_pass_temp,
    int pass_worlds,
    int endgame_trick,
    uint64_t seed,
    float *out_vx,
    float *out_vy,
    int32_t *out_v_count,
    float *out_px,
    uint8_t *out_pmask,
    float *out_ppi,
    int32_t *out_p_count,
    float *out_pass_x,
    uint8_t *out_pass_mask,
    float *out_pass_y,
    int32_t *out_pass_count
) {
    Rng r;
    rng_seed(&r, seed);
    const float inv26 = 1.0f / 26.0f;

    int32_t v_total = 0;
    int32_t p_total = 0;
    int32_t pass_total = 0;

    float h_vx[64 * PV2_V_IN];
    int32_t h_vref[64];

    for (int h = 0; h < n_hands; h++) {
        EnvState s;
        env_reset_one(&s, &r);
        int pd = h & 3;
        s.pass_direction = (uint8_t)pd;

        /* Decide whether this hand includes 2 frozen League opponent seats */
        int opp_seat_mask = 0;
        if (wv_opp != NULL && wp_opp != NULL && league_prob > 1e-6) {
            double u = (double)(rng_next(&r) >> 11) * (1.0 / 9007199254740992.0);
            if (u < league_prob) {
                int s1 = (int)rng_bound(&r, 4);
                int s2 = (s1 + 1 + (int)rng_bound(&r, 3)) & 3;
                opp_seat_mask = (1 << s1) | (1 << s2);
            }
        }

        if (pd != 0) {
            s.phase = 1;
            s.current_player = 0;
            s.trick_leader = 0;
            uint64_t pass_masks[4];
            for (int p = 0; p < 4; p++) {
                uint64_t hh = s.hands[p];
                int is_opp = (opp_seat_mask >> p) & 1;
                const float *seat_wv = is_opp ? wv_opp : wv;
                /* 90% 286-combo value passing, 10% random exploration */
                if (seat_wv != NULL && (rng_next(&r) & 1023ULL) >= 102ULL) {
                    ObsInput obs;
                    obs_from_env(&s, p, &obs);
                    int32_t best3[3];
                    if (c_pv2_pass_plan(&obs, seat_wv, wpass, pass_worlds, opp_pass_temp, best3, rng_next(&r))) {
                        uint64_t pm = (1ULL << best3[0]) | (1ULL << best3[1]) | (1ULL << best3[2]);
                        pass_masks[p] = pm;

                        if (!is_opp) {
                            encode_pv2_pass_one(hh, pd, out_pass_x + (size_t)pass_total * PV2_PASS_IN);
                            uint8_t *hm = out_pass_mask + (size_t)pass_total * 52;
                            float *ty = out_pass_y + (size_t)pass_total * 52;
                            memset(hm, 0, 52);
                            memset(ty, 0, 52 * sizeof(float));
                            uint64_t tm = hh;
                            while (tm) {
                                int c = __builtin_ctzll(tm); tm &= (tm - 1ULL);
                                hm[c] = 1;
                            }
                            ty[best3[0]] = 1.0f;
                            ty[best3[1]] = 1.0f;
                            ty[best3[2]] = 1.0f;
                            pass_total++;
                        }
                        continue;
                    }
                }
                pass_masks[p] = pv2_pick_pass_mask(hh, pd, NULL, 0.0, &r);
            }
            for (int p = 0; p < 4; p++) s.pending_pass[p] = pass_masks[p];
            env_finish_pass_swap(&s);
        }

        int n_vrec = 0;
        for (int rp = 0; rp < 4; rp++) {
            nnue_encode_dense(&s, rp, h_vx + (size_t)n_vrec * PV2_V_IN);
            h_vref[n_vrec] = rp;
            n_vrec++;
        }

        while (!s.done) {
            uint64_t lm = legal_mask_u64(&s);
            int cnt = __builtin_popcountll(lm);
            int p = s.current_player;
            int is_opp = (opp_seat_mask >> p) & 1;
            int mv;
            if (cnt == 1) {
                mv = __builtin_ctzll(lm);
            } else if (endgame_trick < HAND_SIZE && s.trick_index >= endgame_trick) {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                mv = c_pimc_maxn_act(&obs, 8, 0, 60000, rng_next(&r));
                if (mv < 0) mv = __builtin_ctzll(lm);
            } else {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                double u_cap = (double)(rng_next(&r) >> 11) * (1.0 / 9007199254740992.0);
                int is_full = (!is_opp) && (u_cap < full_prob);
                int iters = is_full ? full_iters : fast_iters;
                double d_eps = is_full ? dirichlet_eps : 0.0;
                const float *seat_wv = is_opp ? wv_opp : wv;
                const float *seat_wp = is_opp ? wp_opp : wp;

                float pi[52];
                mv = c_puct_pv2_core(
                    &obs, seat_wv, seat_wp, iters, c_puct, 0.08, 0.0, d_eps,
                    13, 0, rng_next(&r), pi, s.passed_cards[p], s.received_cards[p]
                );
                if (mv < 0) mv = __builtin_ctzll(lm);

                /* ONLY record sharp high-N full-search Policy targets from main-agent seats! */
                if (is_full) {
                    encode_pv2_p_one(&s, p, out_px + (size_t)p_total * PV2_P_IN);
                    uint8_t *mrow = out_pmask + (size_t)p_total * 52;
                    memset(mrow, 0, 52);
                    uint64_t t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        mrow[c] = 1;
                    }
                    memcpy(out_ppi + (size_t)p_total * 52, pi, 52 * sizeof(float));
                    p_total++;
                }

                /* Mild opening temperature sampling on Tricks 0-3 for broad opening coverage */
                if (s.trick_index < 4 && ((is_full && (rng_next(&r) & 3ULL) == 0ULL) ||
                                          (!is_full && (rng_next(&r) & 7ULL) == 0ULL))) {
                    double u = ((double)(rng_next(&r) >> 11)) * (1.0 / 9007199254740992.0);
                    double acc = 0.0;
                    uint64_t t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        acc += (double)pi[c];
                        if (u <= acc) { mv = c; break; }
                    }
                }
            }
            env_step_one(&s, mv);
            if (!s.done && n_vrec < 64) {
                nnue_encode_dense(&s, s.current_player, h_vx + (size_t)n_vrec * PV2_V_IN);
                h_vref[n_vrec] = s.current_player;
                n_vrec++;
            }
        }

        for (int i = 0; i < n_vrec; i++) {
            int ref = h_vref[i];
            memcpy(out_vx + (size_t)v_total * PV2_V_IN, h_vx + (size_t)i * PV2_V_IN, PV2_V_IN * sizeof(float));
            float *y = out_vy + (size_t)v_total * PV2_V_OUT;
            for (int off = 0; off < 4; off++) {
                int seat = (ref + off) & 3;
                y[off] = (float)s.scores[seat] * inv26;
                y[4 + off] = (s.moon_shooter == seat) ? 1.0f : 0.0f;
            }
            v_total++;
        }
    }

    *out_v_count = v_total;
    *out_p_count = p_total;
    *out_pass_count = pass_total;
}

/*
 * Stage 4 (L6 v2d — Option A): KataGo Playout Cap + Forced Playouts/Pruning + League
 * PLUS KataGo Auxiliary Training Targets (zero runtime/Wasm overhead!):
 *   - out_v_aux [N_v, 8] float32: 0..3 = one-hot relative seat that won Q♠;
 *                                 4..7 = relative tricks_won[seat] / 13.0
 *   - out_p_aux [N_p, 52] int8  : hidden-card opponent seat (0,1,2 for rel off 1,2,3;
 *                                 -1 for own hand or already played)
 */
void c_generate_pv2_katago_aux_data(
    int n_hands,
    int full_iters,
    int fast_iters,
    double full_prob,
    const float *wv,
    const float *wp,
    const float *wpass,
    const float *wv_opp,
    const float *wp_opp,
    double league_prob,
    double c_puct,
    double dirichlet_eps,
    double opp_pass_temp,
    int pass_worlds,
    int endgame_trick,
    uint64_t seed,
    float *out_vx,
    float *out_vy,
    float *out_v_aux,
    int32_t *out_v_count,
    float *out_px,
    uint8_t *out_pmask,
    float *out_ppi,
    int8_t *out_p_aux,
    int32_t *out_p_count,
    float *out_pass_x,
    uint8_t *out_pass_mask,
    float *out_pass_y,
    int32_t *out_pass_count
) {
    Rng r;
    rng_seed(&r, seed);
    const float inv26 = 1.0f / 26.0f;
    const float inv13 = 1.0f / 13.0f;

    int32_t v_total = 0;
    int32_t p_total = 0;
    int32_t pass_total = 0;

    float h_vx[64 * PV2_V_IN];
    int32_t h_vref[64];

    for (int h = 0; h < n_hands; h++) {
        EnvState s;
        env_reset_one(&s, &r);
        int pd = h & 3;
        s.pass_direction = (uint8_t)pd;

        int opp_seat_mask = 0;
        if (wv_opp != NULL && wp_opp != NULL && league_prob > 1e-6) {
            double u = (double)(rng_next(&r) >> 11) * (1.0 / 9007199254740992.0);
            if (u < league_prob) {
                int s1 = (int)rng_bound(&r, 4);
                int s2 = (s1 + 1 + (int)rng_bound(&r, 3)) & 3;
                opp_seat_mask = (1 << s1) | (1 << s2);
            }
        }

        if (pd != 0) {
            s.phase = 1;
            s.current_player = 0;
            s.trick_leader = 0;
            uint64_t pass_masks[4];
            for (int p = 0; p < 4; p++) {
                uint64_t hh = s.hands[p];
                int is_opp = (opp_seat_mask >> p) & 1;
                const float *seat_wv = is_opp ? wv_opp : wv;
                if (seat_wv != NULL && (rng_next(&r) & 1023ULL) >= 102ULL) {
                    ObsInput obs;
                    obs_from_env(&s, p, &obs);
                    int32_t best3[3];
                    if (c_pv2_pass_plan(&obs, seat_wv, wpass, pass_worlds, opp_pass_temp, best3, rng_next(&r))) {
                        uint64_t pm = (1ULL << best3[0]) | (1ULL << best3[1]) | (1ULL << best3[2]);
                        pass_masks[p] = pm;

                        if (!is_opp) {
                            encode_pv2_pass_one(hh, pd, out_pass_x + (size_t)pass_total * PV2_PASS_IN);
                            uint8_t *hm = out_pass_mask + (size_t)pass_total * 52;
                            float *ty = out_pass_y + (size_t)pass_total * 52;
                            memset(hm, 0, 52);
                            memset(ty, 0, 52 * sizeof(float));
                            uint64_t tm = hh;
                            while (tm) {
                                int c = __builtin_ctzll(tm); tm &= (tm - 1ULL);
                                hm[c] = 1;
                            }
                            ty[best3[0]] = 1.0f;
                            ty[best3[1]] = 1.0f;
                            ty[best3[2]] = 1.0f;
                            pass_total++;
                        }
                        continue;
                    }
                }
                pass_masks[p] = pv2_pick_pass_mask(hh, pd, NULL, 0.0, &r);
            }
            for (int p = 0; p < 4; p++) s.pending_pass[p] = pass_masks[p];
            env_finish_pass_swap(&s);
        }

        int n_vrec = 0;
        for (int rp = 0; rp < 4; rp++) {
            nnue_encode_dense(&s, rp, h_vx + (size_t)n_vrec * PV2_V_IN);
            h_vref[n_vrec] = rp;
            n_vrec++;
        }

        int tricks_won[4] = {0, 0, 0, 0};
        int q_spades_owner = -1;
        int q_in_cur_trick = 0;

        while (!s.done) {
            uint64_t lm = legal_mask_u64(&s);
            int cnt = __builtin_popcountll(lm);
            int p = s.current_player;
            int is_opp = (opp_seat_mask >> p) & 1;
            int mv;
            if (cnt == 1) {
                mv = __builtin_ctzll(lm);
            } else if (endgame_trick < HAND_SIZE && s.trick_index >= endgame_trick) {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                mv = c_pimc_maxn_act(&obs, 8, 0, 60000, rng_next(&r));
                if (mv < 0) mv = __builtin_ctzll(lm);
            } else {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                double u_cap = (double)(rng_next(&r) >> 11) * (1.0 / 9007199254740992.0);
                int is_full = (!is_opp) && (u_cap < full_prob);
                int iters = is_full ? full_iters : fast_iters;
                double d_eps = is_full ? dirichlet_eps : 0.0;
                const float *seat_wv = is_opp ? wv_opp : wv;
                const float *seat_wp = is_opp ? wp_opp : wp;

                float pi[52];
                mv = c_puct_pv2_core(
                    &obs, seat_wv, seat_wp, iters, c_puct, 0.08, 0.0, d_eps,
                    13, 0, rng_next(&r), pi, s.passed_cards[p], s.received_cards[p]
                );
                if (mv < 0) mv = __builtin_ctzll(lm);

                if (is_full) {
                    encode_pv2_p_one(&s, p, out_px + (size_t)p_total * PV2_P_IN);
                    uint8_t *mrow = out_pmask + (size_t)p_total * 52;
                    memset(mrow, 0, 52);
                    uint64_t t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        mrow[c] = 1;
                    }
                    memcpy(out_ppi + (size_t)p_total * 52, pi, 52 * sizeof(float));

                    /* Auxiliary hidden-card seat labels (0,1,2 for opp rel 1,2,3; -1 otherwise) */
                    int8_t *arow = out_p_aux + (size_t)p_total * 52;
                    memset(arow, -1, 52);
                    for (int off = 1; off <= 3; off++) {
                        uint64_t oh = s.hands[(p + off) & 3];
                        while (oh) {
                            int c = __builtin_ctzll(oh); oh &= (oh - 1ULL);
                            arow[c] = (int8_t)(off - 1);
                        }
                    }
                    p_total++;
                }

                if (s.trick_index < 4 && ((is_full && (rng_next(&r) & 3ULL) == 0ULL) ||
                                          (!is_full && (rng_next(&r) & 7ULL) == 0ULL))) {
                    double u = ((double)(rng_next(&r) >> 11)) * (1.0 / 9007199254740992.0);
                    double acc = 0.0;
                    uint64_t t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        acc += (double)pi[c];
                        if (u <= acc) { mv = c; break; }
                    }
                }
            }

            if (mv == QUEEN_OF_SPADES) q_in_cur_trick = 1;
            int prev_tidx = s.trick_index;
            env_step_one(&s, mv);
            if (s.trick_index > prev_tidx) {
                int w = s.trick_leader;
                tricks_won[w]++;
                if (q_in_cur_trick) {
                    q_spades_owner = w;
                    q_in_cur_trick = 0;
                }
            }

            if (!s.done && n_vrec < 64) {
                nnue_encode_dense(&s, s.current_player, h_vx + (size_t)n_vrec * PV2_V_IN);
                h_vref[n_vrec] = s.current_player;
                n_vrec++;
            }
        }

        for (int i = 0; i < n_vrec; i++) {
            int ref = h_vref[i];
            memcpy(out_vx + (size_t)v_total * PV2_V_IN, h_vx + (size_t)i * PV2_V_IN, PV2_V_IN * sizeof(float));
            float *y = out_vy + (size_t)v_total * PV2_V_OUT;
            float *va = out_v_aux + (size_t)v_total * 8;
            for (int off = 0; off < 4; off++) {
                int seat = (ref + off) & 3;
                y[off] = (float)s.scores[seat] * inv26;
                y[4 + off] = (s.moon_shooter == seat) ? 1.0f : 0.0f;
                va[off] = (q_spades_owner == seat) ? 1.0f : 0.0f;
                va[4 + off] = (float)tricks_won[seat] * inv13;
            }
            v_total++;
        }
    }

    *out_v_count = v_total;
    *out_p_count = p_total;
    *out_pass_count = pass_total;
}

/* =========================================================================
 * Vectorized 497-feature + Chronological Play-History Export for GPU DouZero-GRU
 * ========================================================================= */
void vec_encode_pv2_and_mask(
    const EnvState *envs,
    int n,
    float *out_obs,
    uint8_t *out_mask,
    int32_t *out_players,
    uint8_t *out_phase,
    uint8_t *out_done
) {
    for (int i = 0; i < n; i++) {
        const EnvState *s = &envs[i];
        int p = s->current_player;
        if (out_players) out_players[i] = p;
        if (out_phase) out_phase[i] = s->phase;
        if (out_done) out_done[i] = s->done;
        if (out_obs) encode_pv2_p_one(s, p, out_obs + (size_t)i * PV2_P_IN);
        if (out_mask) {
            uint8_t *mrow = out_mask + (size_t)i * NUM_CARDS;
            memset(mrow, 0, NUM_CARDS);
            uint64_t lm = legal_mask_u64(s);
            while (lm) {
                int c = __builtin_ctzll(lm); lm &= (lm - 1ULL);
                mrow[c] = 1;
            }
        }
    }
}

void vec_get_play_history(
    const EnvState *envs,
    int n,
    uint8_t *out_hist_player,
    uint8_t *out_hist_card,
    uint8_t *out_ply
) {
    for (int i = 0; i < n; i++) {
        const EnvState *s = &envs[i];
        out_ply[i] = s->ply;
        memcpy(out_hist_player + (size_t)i * 52, s->hist_player, 52);
        memcpy(out_hist_card + (size_t)i * 52, s->hist_card, 52);
    }
}

void c_encode_pv2_p_obs(
    const ObsInput *obs,
    uint64_t my_passed_mask,
    uint64_t my_received_mask,
    float *out_497
) {
    EnvState s;
    memset(&s, 0, sizeof(EnvState));
    s.hands[obs->player] = obs->my_hand;
    s.played = obs->played;
    for (int p = 0; p < 4; p++) {
        s.completed_by[p] = obs->completed_by[p];
        s.scores[p] = obs->scores[p];
        s.voids[p] = obs->voids[p];
    }
    s.trick_len = obs->trick_len;
    for (int i = 0; i < obs->trick_len; i++) {
        s.trick_players[i] = obs->trick_players[i];
        s.trick_cards[i] = obs->trick_cards[i];
    }
    s.current_player = obs->player;
    s.trick_leader = obs->trick_leader;
    s.trick_index = obs->trick_index;
    s.hearts_broken = obs->hearts_broken;
    s.phase = obs->phase;
    s.pass_direction = obs->pass_direction;
    s.pending_pass[obs->player] = obs->pending_pass;
    s.passed_cards[obs->player] = my_passed_mask;
    s.received_cards[obs->player] = my_received_mask;
    encode_pv2_p_one(&s, obs->player, out_497);
}

/* ============================================================================
 * Level 6 v3: Stockfish-Style Quantized INT16/INT8 SCReLU + Tactical Features
 *
 * Architecture:
 *   - V_v3 (Omniscient): 484 -> 512 (int16 L1, SCReLU) -> 32 (int8 L2, SCReLU)
 *                        -> 32 (fp32 L3 + residual skip) -> 8 (4 scores + 4 moon logits)
 *     Total packed buffer: 518,432 bytes (~506 KB, all sections 16-byte aligned).
 *   - P_v3 (Info-Set):   644 -> 512 (int16 L1, SCReLU) -> 64 (int8 L2, SCReLU)
 *                        -> 32 (fp32 L3) -> 52 (legal-masked card logits)
 *     Total packed buffer: 708,688 bytes (~692 KB, all sections 16-byte aligned).
 *
 * Quantization math (shared bit-for-bit with PyTorch QAT & parity tests):
 *   - L1 weights: int16_t = round(clamp(w1, -1.984375, 1.984375) * 255)  [QA = 255]
 *   - L1 bias:    int16_t = round(clamp(b1, -4.0, 4.0) * 255)
 *   - Dense x in [0,1]: k = clamp(lrintf(x * 256), 0, 256); acc[j] += (k * row[j]) >> 8
 *   - L1 SCReLU:  v = clamp(acc[j], 0, 255); h1_q[j] = (int8_t)((v * v) >> 9) in [0, 127]
 *   - L2 weights: int8_t  = round(clamp(w2, -127/64, 127/64) * 64)       [QW2 = 64]
 *   - L2 bias:    int32_t = round(b2 * 8128.0)                           [S2 = 127 * 64]
 *   - L2 out:     x = (float)(b2[i] + dot(h1_q, w2[i])) * (1.0f / 8128.0f); SCReLU(x)
 *   - L3 & L4:    exact fp32 with SCReLU (and residual skip h3 += h2 in V_v3).
 * ============================================================================ */

#define PV3_V_IN   484
#define PV3_V_H1   512
#define PV3_V_H2   32
#define PV3_V_H3   32
#define PV3_V_OUT  8

#define PV3_P_IN   644
#define PV3_P_H1   512
#define PV3_P_H2   64
#define PV3_P_H3   32
#define PV3_P_OUT  52

#define PV3_V_OFF_W1 0
#define PV3_V_OFF_B1 (PV3_V_OFF_W1 + PV3_V_IN * PV3_V_H1 * 2)
#define PV3_V_OFF_W2 (PV3_V_OFF_B1 + PV3_V_H1 * 2)
#define PV3_V_OFF_B2 (PV3_V_OFF_W2 + PV3_V_H2 * PV3_V_H1)
#define PV3_V_OFF_W3 (PV3_V_OFF_B2 + PV3_V_H2 * 4)
#define PV3_V_OFF_B3 (PV3_V_OFF_W3 + PV3_V_H3 * PV3_V_H2 * 4)
#define PV3_V_OFF_W4 (PV3_V_OFF_B3 + PV3_V_H3 * 4)
#define PV3_V_OFF_B4 (PV3_V_OFF_W4 + PV3_V_OUT * PV3_V_H3 * 4)
#define PV3_V_BYTES  (PV3_V_OFF_B4 + PV3_V_OUT * 4)

#define PV3_P_OFF_W1 0
#define PV3_P_OFF_B1 (PV3_P_OFF_W1 + PV3_P_IN * PV3_P_H1 * 2)
#define PV3_P_OFF_W2 (PV3_P_OFF_B1 + PV3_P_H1 * 2)
#define PV3_P_OFF_B2 (PV3_P_OFF_W2 + PV3_P_H2 * PV3_P_H1)
#define PV3_P_OFF_W3 (PV3_P_OFF_B2 + PV3_P_H2 * 4)
#define PV3_P_OFF_B3 (PV3_P_OFF_W3 + PV3_P_H3 * PV3_P_H2 * 4)
#define PV3_P_OFF_W4 (PV3_P_OFF_B3 + PV3_P_H3 * 4)
#define PV3_P_OFF_B4 (PV3_P_OFF_W4 + PV3_P_OUT * PV3_P_H3 * 4)
#define PV3_P_BYTES  (PV3_P_OFF_B4 + PV3_P_OUT * 4)

int c_pv3_v_bytes(void) { return PV3_V_BYTES; }
int c_pv3_p_bytes(void) { return PV3_P_BYTES; }

static inline void pv3_add_i16_512(int16_t * __restrict acc, const int16_t * __restrict row) {
#if defined(__wasm_simd128__)
    for (int j = 0; j < 512; j += 16) {
        wasm_v128_store(acc + j,     wasm_i16x8_add(wasm_v128_load(acc + j),     wasm_v128_load(row + j)));
        wasm_v128_store(acc + j + 8, wasm_i16x8_add(wasm_v128_load(acc + j + 8), wasm_v128_load(row + j + 8)));
    }
#elif defined(__ARM_NEON)
    for (int j = 0; j < 512; j += 16) {
        vst1q_s16(acc + j,     vaddq_s16(vld1q_s16(acc + j),     vld1q_s16(row + j)));
        vst1q_s16(acc + j + 8, vaddq_s16(vld1q_s16(acc + j + 8), vld1q_s16(row + j + 8)));
    }
#else
    for (int j = 0; j < 512; j++) acc[j] = (int16_t)(acc[j] + row[j]);
#endif
}

static inline void pv3_add_scaled_i16_512(int16_t * __restrict acc, const int16_t * __restrict row, float val) {
    int32_t k = (int32_t)lrintf(val * 256.0f);
    if (k <= 0) return;
    if (k >= 256) {
        pv3_add_i16_512(acc, row);
        return;
    }
    for (int j = 0; j < 512; j++) {
        acc[j] = (int16_t)(acc[j] + (int16_t)((k * (int32_t)row[j]) >> 8));
    }
}

static inline int32_t pv3_dot_i8_512(const int8_t * __restrict a, const int8_t * __restrict b) {
#if defined(__wasm_simd128__)
    v128_t acc0 = wasm_i32x4_splat(0);
    v128_t acc1 = wasm_i32x4_splat(0);
    for (int j = 0; j < 512; j += 16) {
        v128_t a_lo = wasm_i16x8_load8x8(a + j);
        v128_t b_lo = wasm_i16x8_load8x8(b + j);
        acc0 = wasm_i32x4_add(acc0, wasm_i32x4_dot_i16x8(a_lo, b_lo));
        v128_t a_hi = wasm_i16x8_load8x8(a + j + 8);
        v128_t b_hi = wasm_i16x8_load8x8(b + j + 8);
        acc1 = wasm_i32x4_add(acc1, wasm_i32x4_dot_i16x8(a_hi, b_hi));
    }
    v128_t sum = wasm_i32x4_add(acc0, acc1);
    return wasm_i32x4_extract_lane(sum, 0) + wasm_i32x4_extract_lane(sum, 1)
         + wasm_i32x4_extract_lane(sum, 2) + wasm_i32x4_extract_lane(sum, 3);
#elif defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (int j = 0; j < 512; j += 32) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + j),      vld1q_s8(b + j));
        acc1 = vdotq_s32(acc1, vld1q_s8(a + j + 16), vld1q_s8(b + j + 16));
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
#else
    int32_t s = 0;
    for (int j = 0; j < 512; j++) s += (int32_t)a[j] * (int32_t)b[j];
    return s;
#endif
}

static inline void pv3_trick_status(const EnvState *s, int *out_winner, int *out_pts) {
    if (s->trick_len == 0) {
        *out_winner = -1;
        *out_pts = 0;
        return;
    }
    int led_suit = s->trick_cards[0] / 13;
    int best_rank = s->trick_cards[0] % 13;
    int winner = (int)s->trick_players[0];
    int pts = 0;
    for (int i = 0; i < s->trick_len; i++) {
        int c = (int)s->trick_cards[i];
        if (c >= 39) pts += 1;
        else if (c == QUEEN_OF_SPADES) pts += 13;
        if ((c / 13) == led_suit) {
            int rk = c % 13;
            if (rk > best_rank) {
                best_rank = rk;
                winner = (int)s->trick_players[i];
            }
        }
    }
    *out_winner = winner;
    *out_pts = pts;
}

/* Dense 484-feature encoder for V_v3 (mirrors pv3_eval_value feature-for-feature). */
static void pv3_encode_v_one(const EnvState *s, int ref, float *out) {
    memset(out, 0, PV3_V_IN * sizeof(float));
    for (int off = 0; off < 4; off++) {
        write_bitmask_f32(s->hands[(ref + off) & 3], out + off * 52);
    }
    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            int roff = ((int)s->trick_players[i] - ref) & 3;
            if (roff >= 1 && roff <= 3) {
                out[208 + (roff - 1) * 52 + s->trick_cards[i]] = 1.0f;
            }
        }
        out[364 + (s->trick_cards[0] / 13)] = 1.0f;
    }
    const float inv26 = 1.0f / 26.0f;
    int scored_cnt = 0;
    int scored_sum = 0;
    for (int off = 0; off < 4; off++) {
        int sc = (int)s->scores[(ref + off) & 3];
        out[368 + off] = (float)sc * inv26;
        if (sc > 0) {
            out[375 + off] = 1.0f;
            scored_cnt++;
            scored_sum += sc;
        }
    }
    out[372] = (float)((double)s->trick_index / 12.0);
    out[373] = (float)((double)s->trick_len / 3.0);
    if (s->hearts_broken) out[374] = 1.0f;

    if (scored_cnt >= 2) out[379] = 1.0f;
    if ((s->played >> QUEEN_OF_SPADES) & 1ULL) out[380] = 1.0f;
    int pts_rem = 26 - scored_sum;
    if (pts_rem < 0) pts_rem = 0;
    out[381] = (float)pts_rem * inv26;

    int tw, tpts;
    pv3_trick_status(s, &tw, &tpts);
    if (tw >= 0) {
        out[382 + ((tw - ref) & 3)] = 1.0f;
        out[386] = (float)tpts * (1.0f / 16.0f);
    }

    /* [387:467] suit_len_bucket[off=0..3][suit=0..3][b=0..4] */
    for (int off = 0; off < 4; off++) {
        uint64_t h = s->hands[(ref + off) & 3];
        for (int su = 0; su < 4; su++) {
            int cnt = __builtin_popcountll(h & SUIT_MASK[su]);
            int b = (cnt > 4) ? 4 : cnt;
            out[387 + (off * 4 + su) * 5 + b] = 1.0f;
        }
    }

    /* [467:483] boss_owner[suit=0..3][off=0..3] */
    uint64_t all_rem = s->hands[0] | s->hands[1] | s->hands[2] | s->hands[3];
    for (int su = 0; su < 4; su++) {
        uint64_t sm = all_rem & SUIT_MASK[su];
        if (sm) {
            int top = 63 - __builtin_clzll(sm);
            uint64_t tbit = 1ULL << top;
            for (int off = 0; off < 4; off++) {
                if (s->hands[(ref + off) & 3] & tbit) {
                    out[467 + su * 4 + off] = 1.0f;
                    break;
                }
            }
        }
    }
}

/* Dense 644-feature encoder for P_v3 (strictly info-set legal, mirrors pv3_eval_policy_probs). */
static void pv3_encode_p_one(const EnvState *s, int player, float *out) {
    memset(out, 0, PV3_P_IN * sizeof(float));
    uint64_t my_h = s->hands[player];
    write_bitmask_f32(my_h, out);
    write_bitmask_f32(s->played, out + 52);

    /* [104:260] current_trick by rel seat (off = 1..3) */
    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            int roff = ((int)s->trick_players[i] - player) & 3;
            if (roff >= 1 && roff <= 3) {
                out[104 + (roff - 1) * 52 + s->trick_cards[i]] = 1.0f;
            }
        }
        out[260 + (s->trick_cards[0] / 13)] = 1.0f;
    }

    out[264] = (float)((double)s->trick_index / 12.0);
    out[265] = (float)((double)s->trick_len / 3.0);
    if (s->hearts_broken) out[266] = 1.0f;

    const float inv26 = 1.0f / 26.0f;
    int scored_cnt = 0;
    int scored_sum = 0;
    for (int off = 0; off < 4; off++) {
        int sc = (int)s->scores[(player + off) & 3];
        out[267 + off] = (float)sc * inv26;
        if (sc > 0) {
            out[601 + off] = 1.0f;
            scored_cnt++;
            scored_sum += sc;
        }
    }

    for (int opp = 0; opp < 3; opp++) {
        uint8_t vd = s->voids[(player + opp + 1) & 3];
        for (int su = 0; su < 4; su++) {
            if (vd & (1u << su)) out[271 + opp * 4 + su] = 1.0f;
        }
    }

    uint64_t pmask = (s->phase == 1) ? s->pending_pass[player] : s->passed_cards[player];
    write_bitmask_f32(pmask, out + 283);
    write_bitmask_f32(s->received_cards[player], out + 335);
    if (s->pass_direction < 4) out[387 + s->pass_direction] = 1.0f;
    if (s->phase == 1) {
        out[391] = 1.0f;
        out[392] = (float)((double)__builtin_popcountll(s->pending_pass[player]) / 3.0);
    }

    /* [393:601] played_by_rel[0..3] (completed + current trick) */
    uint64_t pb[4] = { s->completed_by[0], s->completed_by[1], s->completed_by[2], s->completed_by[3] };
    for (int i = 0; i < s->trick_len; i++) {
        pb[s->trick_players[i]] |= (1ULL << s->trick_cards[i]);
    }
    for (int off = 0; off < 4; off++) {
        write_bitmask_f32(pb[(player + off) & 3], out + 393 + off * 52);
    }

    /* [601:641] Tactical info-set features */
    if (scored_cnt >= 2) out[605] = 1.0f;
    if ((s->played >> QUEEN_OF_SPADES) & 1ULL) out[606] = 1.0f;
    int pts_rem = 26 - scored_sum;
    if (pts_rem < 0) pts_rem = 0;
    out[607] = (float)pts_rem * inv26;

    int tw, tpts;
    pv3_trick_status(s, &tw, &tpts);
    if (tw >= 0) {
        out[608 + ((tw - player) & 3)] = 1.0f;
        out[612] = (float)tpts * (1.0f / 16.0f);
    }

    uint64_t unplayed_all = FULL_DECK_MASK & ~s->played;
    for (int su = 0; su < 4; su++) {
        uint64_t my_su = my_h & SUIT_MASK[su];
        int cnt = __builtin_popcountll(my_su);
        int b = (cnt > 4) ? 4 : cnt;
        out[613 + su * 5 + b] = 1.0f;

        uint64_t unp_su = unplayed_all & SUIT_MASK[su];
        if (unp_su) {
            int top = 63 - __builtin_clzll(unp_su);
            if ((my_h >> top) & 1ULL) out[633 + su] = 1.0f;
            if ((unp_su & ~my_h) == 0ULL) out[637 + su] = 1.0f;
        }
    }
}

/* Quantized SIMD V_v3 forward pass (484 -> 512 -> 32 -> 32+skip -> 8). */
static void pv3_eval_value(
    const EnvState *s,
    const uint8_t * __restrict wv3,
    double out_scores_abs[4],
    double *out_tail_logits_abs
) {
    const int16_t *w1 = (const int16_t *)(wv3 + PV3_V_OFF_W1);
    const int16_t *b1 = (const int16_t *)(wv3 + PV3_V_OFF_B1);
    const int8_t  *w2 = (const int8_t  *)(wv3 + PV3_V_OFF_W2);
    const int32_t *b2 = (const int32_t *)(wv3 + PV3_V_OFF_B2);
    const float   *w3 = (const float   *)(wv3 + PV3_V_OFF_W3);
    const float   *b3 = (const float   *)(wv3 + PV3_V_OFF_B3);
    const float   *w4 = (const float   *)(wv3 + PV3_V_OFF_W4);
    const float   *b4 = (const float   *)(wv3 + PV3_V_OFF_B4);

    int16_t acc[PV3_V_H1] __attribute__((aligned(16)));
    memcpy(acc, b1, sizeof(acc));

    const int ref = s->current_player;
    for (int off = 0; off < 4; off++) {
        uint64_t h = s->hands[(ref + off) & 3];
        size_t base = (size_t)(off * 52);
        while (h) {
            int c = __builtin_ctzll(h); h &= (h - 1ULL);
            pv3_add_i16_512(acc, w1 + (base + (size_t)c) * PV3_V_H1);
        }
    }
    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            int roff = ((int)s->trick_players[i] - ref) & 3;
            if (roff >= 1 && roff <= 3) {
                size_t idx = (size_t)(208 + (roff - 1) * 52 + s->trick_cards[i]);
                pv3_add_i16_512(acc, w1 + idx * PV3_V_H1);
            }
        }
        pv3_add_i16_512(acc, w1 + (size_t)(364 + (s->trick_cards[0] / 13)) * PV3_V_H1);
    }

    const float inv26 = 1.0f / 26.0f;
    int scored_cnt = 0;
    int scored_sum = 0;
    for (int off = 0; off < 4; off++) {
        int sc = (int)s->scores[(ref + off) & 3];
        if (sc > 0) {
            pv3_add_scaled_i16_512(acc, w1 + (size_t)(368 + off) * PV3_V_H1, (float)sc * inv26);
            pv3_add_i16_512(acc, w1 + (size_t)(375 + off) * PV3_V_H1);
            scored_cnt++;
            scored_sum += sc;
        }
    }
    if (s->trick_index > 0) pv3_add_scaled_i16_512(acc, w1 + (size_t)372 * PV3_V_H1, (float)((double)s->trick_index / 12.0));
    if (s->trick_len > 0)   pv3_add_scaled_i16_512(acc, w1 + (size_t)373 * PV3_V_H1, (float)((double)s->trick_len / 3.0));
    if (s->hearts_broken)   pv3_add_i16_512(acc, w1 + (size_t)374 * PV3_V_H1);
    if (scored_cnt >= 2)    pv3_add_i16_512(acc, w1 + (size_t)379 * PV3_V_H1);
    if ((s->played >> QUEEN_OF_SPADES) & 1ULL) pv3_add_i16_512(acc, w1 + (size_t)380 * PV3_V_H1);
    int pts_rem = 26 - scored_sum;
    if (pts_rem > 0) pv3_add_scaled_i16_512(acc, w1 + (size_t)381 * PV3_V_H1, (float)pts_rem * inv26);

    int tw, tpts;
    pv3_trick_status(s, &tw, &tpts);
    if (tw >= 0) {
        pv3_add_i16_512(acc, w1 + (size_t)(382 + ((tw - ref) & 3)) * PV3_V_H1);
        if (tpts > 0) pv3_add_scaled_i16_512(acc, w1 + (size_t)386 * PV3_V_H1, (float)tpts * (1.0f / 16.0f));
    }

    for (int off = 0; off < 4; off++) {
        uint64_t h = s->hands[(ref + off) & 3];
        for (int su = 0; su < 4; su++) {
            int cnt = __builtin_popcountll(h & SUIT_MASK[su]);
            int b = (cnt > 4) ? 4 : cnt;
            pv3_add_i16_512(acc, w1 + (size_t)(387 + (off * 4 + su) * 5 + b) * PV3_V_H1);
        }
    }

    uint64_t all_rem = s->hands[0] | s->hands[1] | s->hands[2] | s->hands[3];
    for (int su = 0; su < 4; su++) {
        uint64_t sm = all_rem & SUIT_MASK[su];
        if (sm) {
            int top = 63 - __builtin_clzll(sm);
            uint64_t tbit = 1ULL << top;
            for (int off = 0; off < 4; off++) {
                if (s->hands[(ref + off) & 3] & tbit) {
                    pv3_add_i16_512(acc, w1 + (size_t)(467 + su * 4 + off) * PV3_V_H1);
                    break;
                }
            }
        }
    }

    int8_t h1_q[PV3_V_H1] __attribute__((aligned(16)));
    for (int j = 0; j < PV3_V_H1; j++) {
        int v = acc[j];
        if (v < 0) v = 0;
        else if (v > 255) v = 255;
        h1_q[j] = (int8_t)((v * v) >> 9);
    }

    float h2[PV3_V_H2];
    const float inv_s2 = 1.0f / 8128.0f;
    for (int i = 0; i < PV3_V_H2; i++) {
        int32_t dot = b2[i] + pv3_dot_i8_512(h1_q, w2 + (size_t)i * PV3_V_H1);
        float x = (float)dot * inv_s2;
        if (x < 0.0f) x = 0.0f;
        else if (x > 1.0f) x = 1.0f;
        h2[i] = x * x;
    }

    float h3[PV3_V_H3];
    for (int i = 0; i < PV3_V_H3; i++) {
        const float *row = w3 + (size_t)i * PV3_V_H2;
        float sum = b3[i];
        for (int j = 0; j < PV3_V_H2; j++) sum += row[j] * h2[j];
        if (sum < 0.0f) sum = 0.0f;
        else if (sum > 1.0f) sum = 1.0f;
        h3[i] = sum * sum + h2[i]; /* residual skip */
    }

    for (int off = 0; off < 4; off++) {
        const float *row = w4 + (size_t)off * PV3_V_H3;
        float sum = b4[off];
        for (int j = 0; j < PV3_V_H3; j++) sum += row[j] * h3[j];
        if (sum < 0.0f) sum = 0.0f;
        else if (sum > 1.0f) sum = 1.0f;
        out_scores_abs[(ref + off) & 3] = (double)sum;
    }
    if (out_tail_logits_abs != NULL) {
        for (int off = 0; off < 4; off++) {
            const float *row = w4 + (size_t)(4 + off) * PV3_V_H3;
            float sum = b4[4 + off];
            for (int j = 0; j < PV3_V_H3; j++) sum += row[j] * h3[j];
            out_tail_logits_abs[(ref + off) & 3] = (double)sum;
        }
    }
}

/* Quantized SIMD P_v3 forward pass (644 -> 512 -> 64 -> 32 -> 52 legal-masked softmax). */
static void pv3_eval_policy_probs(
    const EnvState *s,
    int player,
    uint64_t lm,
    const uint8_t * __restrict wp3,
    float out_probs[52]
) {
    memset(out_probs, 0, 52 * sizeof(float));
    if (wp3 == NULL) {
        int cnt = __builtin_popcountll(lm);
        float u = (cnt > 0) ? (1.0f / (float)cnt) : 0.0f;
        uint64_t t = lm;
        while (t) {
            int c = __builtin_ctzll(t); t &= (t - 1ULL);
            out_probs[c] = u;
        }
        return;
    }

    const int16_t *w1 = (const int16_t *)(wp3 + PV3_P_OFF_W1);
    const int16_t *b1 = (const int16_t *)(wp3 + PV3_P_OFF_B1);
    const int8_t  *w2 = (const int8_t  *)(wp3 + PV3_P_OFF_W2);
    const int32_t *b2 = (const int32_t *)(wp3 + PV3_P_OFF_B2);
    const float   *w3 = (const float   *)(wp3 + PV3_P_OFF_W3);
    const float   *b3 = (const float   *)(wp3 + PV3_P_OFF_B3);
    const float   *w4 = (const float   *)(wp3 + PV3_P_OFF_W4);
    const float   *b4 = (const float   *)(wp3 + PV3_P_OFF_B4);

    int16_t acc[PV3_P_H1] __attribute__((aligned(16)));
    memcpy(acc, b1, sizeof(acc));

    uint64_t my_h = s->hands[player];
    uint64_t m = my_h;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv3_add_i16_512(acc, w1 + (size_t)c * PV3_P_H1);
    }
    m = s->played;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv3_add_i16_512(acc, w1 + (size_t)(52 + c) * PV3_P_H1);
    }

    if (s->trick_len > 0) {
        for (int i = 0; i < s->trick_len; i++) {
            int roff = ((int)s->trick_players[i] - player) & 3;
            if (roff >= 1 && roff <= 3) {
                pv3_add_i16_512(acc, w1 + (size_t)(104 + (roff - 1) * 52 + s->trick_cards[i]) * PV3_P_H1);
            }
        }
        pv3_add_i16_512(acc, w1 + (size_t)(260 + (s->trick_cards[0] / 13)) * PV3_P_H1);
    }

    if (s->trick_index > 0) pv3_add_scaled_i16_512(acc, w1 + (size_t)264 * PV3_P_H1, (float)((double)s->trick_index / 12.0));
    if (s->trick_len > 0)   pv3_add_scaled_i16_512(acc, w1 + (size_t)265 * PV3_P_H1, (float)((double)s->trick_len / 3.0));
    if (s->hearts_broken)   pv3_add_i16_512(acc, w1 + (size_t)266 * PV3_P_H1);

    const float inv26 = 1.0f / 26.0f;
    int scored_cnt = 0;
    int scored_sum = 0;
    for (int off = 0; off < 4; off++) {
        int sc = (int)s->scores[(player + off) & 3];
        if (sc > 0) {
            pv3_add_scaled_i16_512(acc, w1 + (size_t)(267 + off) * PV3_P_H1, (float)sc * inv26);
            pv3_add_i16_512(acc, w1 + (size_t)(601 + off) * PV3_P_H1);
            scored_cnt++;
            scored_sum += sc;
        }
    }

    for (int opp = 0; opp < 3; opp++) {
        uint8_t vd = s->voids[(player + opp + 1) & 3];
        if (vd) {
            for (int su = 0; su < 4; su++) {
                if (vd & (1u << su)) pv3_add_i16_512(acc, w1 + (size_t)(271 + opp * 4 + su) * PV3_P_H1);
            }
        }
    }

    m = (s->phase == 1) ? s->pending_pass[player] : s->passed_cards[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv3_add_i16_512(acc, w1 + (size_t)(283 + c) * PV3_P_H1);
    }
    m = s->received_cards[player];
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        pv3_add_i16_512(acc, w1 + (size_t)(335 + c) * PV3_P_H1);
    }
    if (s->pass_direction < 4) pv3_add_i16_512(acc, w1 + (size_t)(387 + s->pass_direction) * PV3_P_H1);
    if (s->phase == 1) {
        pv3_add_i16_512(acc, w1 + (size_t)391 * PV3_P_H1);
        int pc = __builtin_popcountll(s->pending_pass[player]);
        if (pc > 0) pv3_add_scaled_i16_512(acc, w1 + (size_t)392 * PV3_P_H1, (float)((double)pc / 3.0));
    }

    uint64_t pb[4] = { s->completed_by[0], s->completed_by[1], s->completed_by[2], s->completed_by[3] };
    for (int i = 0; i < s->trick_len; i++) {
        pb[s->trick_players[i]] |= (1ULL << s->trick_cards[i]);
    }
    for (int off = 0; off < 4; off++) {
        uint64_t pbm = pb[(player + off) & 3];
        size_t base_idx = (size_t)(393 + off * 52);
        while (pbm) {
            int c = __builtin_ctzll(pbm); pbm &= (pbm - 1ULL);
            pv3_add_i16_512(acc, w1 + (base_idx + (size_t)c) * PV3_P_H1);
        }
    }

    if (scored_cnt >= 2) pv3_add_i16_512(acc, w1 + (size_t)605 * PV3_P_H1);
    if ((s->played >> QUEEN_OF_SPADES) & 1ULL) pv3_add_i16_512(acc, w1 + (size_t)606 * PV3_P_H1);
    int pts_rem = 26 - scored_sum;
    if (pts_rem > 0) pv3_add_scaled_i16_512(acc, w1 + (size_t)607 * PV3_P_H1, (float)pts_rem * inv26);

    int tw, tpts;
    pv3_trick_status(s, &tw, &tpts);
    if (tw >= 0) {
        pv3_add_i16_512(acc, w1 + (size_t)(608 + ((tw - player) & 3)) * PV3_P_H1);
        if (tpts > 0) pv3_add_scaled_i16_512(acc, w1 + (size_t)612 * PV3_P_H1, (float)tpts * (1.0f / 16.0f));
    }

    uint64_t unplayed_all = FULL_DECK_MASK & ~s->played;
    for (int su = 0; su < 4; su++) {
        uint64_t my_su = my_h & SUIT_MASK[su];
        int cnt = __builtin_popcountll(my_su);
        int b = (cnt > 4) ? 4 : cnt;
        pv3_add_i16_512(acc, w1 + (size_t)(613 + su * 5 + b) * PV3_P_H1);

        uint64_t unp_su = unplayed_all & SUIT_MASK[su];
        if (unp_su) {
            int top = 63 - __builtin_clzll(unp_su);
            if ((my_h >> top) & 1ULL) pv3_add_i16_512(acc, w1 + (size_t)(633 + su) * PV3_P_H1);
            if ((unp_su & ~my_h) == 0ULL) pv3_add_i16_512(acc, w1 + (size_t)(637 + su) * PV3_P_H1);
        }
    }

    int8_t h1_q[PV3_P_H1] __attribute__((aligned(16)));
    for (int j = 0; j < PV3_P_H1; j++) {
        int v = acc[j];
        if (v < 0) v = 0;
        else if (v > 255) v = 255;
        h1_q[j] = (int8_t)((v * v) >> 9);
    }

    float h2[PV3_P_H2];
    const float inv_s2 = 1.0f / 8128.0f;
    for (int i = 0; i < PV3_P_H2; i++) {
        int32_t dot = b2[i] + pv3_dot_i8_512(h1_q, w2 + (size_t)i * PV3_P_H1);
        float x = (float)dot * inv_s2;
        if (x < 0.0f) x = 0.0f;
        else if (x > 1.0f) x = 1.0f;
        h2[i] = x * x;
    }

    float h3[PV3_P_H3];
    for (int i = 0; i < PV3_P_H3; i++) {
        const float *row = w3 + (size_t)i * PV3_P_H2;
        float sum = b3[i];
        for (int j = 0; j < PV3_P_H2; j++) sum += row[j] * h2[j];
        if (sum < 0.0f) sum = 0.0f;
        else if (sum > 1.0f) sum = 1.0f;
        h3[i] = sum * sum;
    }

    int cands[13];
    float logits[13];
    int n_c = 0;
    float max_l = -1e30f;
    uint64_t t = lm;
    while (t) {
        int c = __builtin_ctzll(t); t &= (t - 1ULL);
        const float *row = w4 + (size_t)c * PV3_P_H3;
        float sum = b4[c];
        for (int j = 0; j < PV3_P_H3; j++) sum += row[j] * h3[j];
        cands[n_c] = c;
        logits[n_c] = sum;
        if (sum > max_l) max_l = sum;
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

/* Batch encode & eval parity helpers for PV3 */
void c_pv3_encode_v_batch(const EnvState *envs, int n, float *out_x) {
    for (int i = 0; i < n; i++) {
        pv3_encode_v_one(&envs[i], envs[i].current_player, out_x + (size_t)i * PV3_V_IN);
    }
}

void c_pv3_encode_p_batch(const EnvState *envs, int n, float *out_x) {
    for (int i = 0; i < n; i++) {
        pv3_encode_p_one(&envs[i], envs[i].current_player, out_x + (size_t)i * PV3_P_IN);
    }
}

void c_pv3_eval_v_batch(
    const EnvState *envs, int n, const uint8_t *wv3, float *out_scores_rel, float *out_tail_rel
) {
    for (int i = 0; i < n; i++) {
        double abs_sc[4], abs_tl[4];
        pv3_eval_value(&envs[i], wv3, abs_sc, abs_tl);
        int ref = envs[i].current_player;
        for (int off = 0; off < 4; off++) {
            out_scores_rel[i * 4 + off] = (float)abs_sc[(ref + off) & 3];
            out_tail_rel[i * 4 + off] = (float)abs_tl[(ref + off) & 3];
        }
    }
}

void c_pv3_eval_p_batch(const EnvState *envs, int n, const uint8_t *wp3, float *out_probs) {
    memset(out_probs, 0, (size_t)n * 52 * sizeof(float));
    for (int i = 0; i < n; i++) {
        uint64_t lm = legal_mask_u64(&envs[i]);
        pv3_eval_policy_probs(&envs[i], envs[i].current_player, lm, wp3, out_probs + (size_t)i * 52);
    }
}

int c_pv3_policy_act(
    const ObsInput *obs,
    const uint8_t *wp3,
    uint64_t my_passed_mask,
    uint64_t my_received_mask
) {
    EnvState s;
    memset(&s, 0, sizeof(EnvState));
    s.hands[obs->player] = obs->my_hand;
    s.played = obs->played;
    for (int p = 0; p < 4; p++) {
        s.completed_by[p] = obs->completed_by[p];
        s.scores[p] = obs->scores[p];
        s.voids[p] = obs->voids[p];
    }
    s.trick_len = obs->trick_len;
    for (int i = 0; i < obs->trick_len; i++) {
        s.trick_players[i] = obs->trick_players[i];
        s.trick_cards[i] = obs->trick_cards[i];
    }
    s.current_player = obs->player;
    s.trick_leader = obs->trick_leader;
    s.trick_index = obs->trick_index;
    s.hearts_broken = obs->hearts_broken;
    s.phase = obs->phase;
    s.pass_direction = obs->pass_direction;
    s.passed_cards[obs->player] = my_passed_mask;
    s.received_cards[obs->player] = my_received_mask;

    uint64_t lm = legal_mask_u64(&s);
    if (!lm) return -1;
    if (__builtin_popcountll(lm) == 1) return __builtin_ctzll(lm);

    float probs[52];
    pv3_eval_policy_probs(&s, obs->player, lm, wp3, probs);
    int best = __builtin_ctzll(lm);
    float best_p = -1.0f;
    uint64_t t = lm;
    while (t) {
        int c = __builtin_ctzll(t); t &= (t - 1ULL);
        if (probs[c] > best_p) { best_p = probs[c]; best = c; }
    }
    return best;
}

int c_pv3_pass_plan(
    const ObsInput *obs,
    const uint8_t *wv3,
    const float *wpass,
    int num_worlds,
    double opp_pass_temp,
    int32_t out_best_three[3],
    uint64_t seed
) {
    int cards[13];
    int n_cards = 0;
    uint64_t hm = obs->my_hand;
    while (hm) {
        int c = __builtin_ctzll(hm); hm &= (hm - 1ULL);
        if (n_cards < 13) cards[n_cards++] = c;
    }
    if (n_cards != 13) return 0;

    int me = obs->player;
    int pd = obs->pass_direction;
    int shift = (pd == 1) ? 1 : ((pd == 2) ? 2 : 3);
    int target = (me + shift) & 3;

    uint64_t rem_mask = FULL_DECK_MASK & ~obs->my_hand;
    int rem_cards[39];
    int n_rem = 0;
    while (rem_mask) {
        int c = __builtin_ctzll(rem_mask); rem_mask &= (rem_mask - 1ULL);
        rem_cards[n_rem++] = c;
    }
    if (n_rem != 39) return 0;

    uint64_t combo_masks[286];
    uint8_t combo_cards[286][3];
    int nc = 0;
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

    double totals[286];
    memset(totals, 0, sizeof(totals));
    Rng r;
    rng_seed(&r, seed);
    if (num_worlds < 1) num_worlds = 1;

    for (int w = 0; w < num_worlds; w++) {
        for (int i = 38; i > 0; i--) {
            int j = (int)rng_bound(&r, (uint32_t)(i + 1));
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
            opp_pass[p] = pv2_pick_pass_mask(opp_hands[p], pd, wpass, opp_pass_temp, &r);
        }
        uint64_t base_hands[4];
        base_hands[me] = obs->my_hand;
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            base_hands[p] = opp_hands[p] & ~opp_pass[p];
        }
        for (int p = 0; p < 4; p++) {
            if (p == me) continue;
            base_hands[(p + shift) & 3] |= opp_pass[p];
        }

        EnvState sim;
        memset(&sim, 0, sizeof(EnvState));
        sim.moon_shooter = -1;
        sim.pass_direction = (uint8_t)pd;

        for (int ci = 0; ci < 286; ci++) {
            uint64_t pm = combo_masks[ci];
            for (int p = 0; p < 4; p++) sim.hands[p] = base_hands[p];
            sim.hands[me] &= ~pm;
            sim.hands[target] |= pm;

            int starter = 0;
            for (int p = 0; p < 4; p++) {
                if (sim.hands[p] & 1ULL) { starter = p; break; }
            }
            sim.current_player = (uint8_t)starter;
            sim.trick_leader = (uint8_t)starter;

            double pred[4];
            pv3_eval_value(&sim, wv3, pred, NULL);
            totals[ci] += pred[me];
        }
    }

    int best_ci = 0;
    double best_val = totals[0];
    for (int ci = 1; ci < 286; ci++) {
        if (totals[ci] < best_val) {
            best_val = totals[ci];
            best_ci = ci;
        }
    }
    out_best_three[0] = (int32_t)combo_cards[best_ci][0];
    out_best_three[1] = (int32_t)combo_cards[best_ci][1];
    out_best_three[2] = (int32_t)combo_cards[best_ci][2];
    return 1;
}

/* Pure-C L6 v3 SO-ISMCTS PUCT + KataGo Forced Playouts/Pruning + Max^n@9 */
static int c_puct_pv3_core(
    const ObsInput *obs,
    const uint8_t *wv3,
    const uint8_t *wp3,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    double dirichlet_eps,
    int endgame_trick,
    int endgame_worlds,
    uint64_t seed,
    float *out_root_pi,
    uint64_t my_passed_mask,
    uint64_t my_received_mask
) {
    DetSpec spec;
    build_det_spec(obs, &spec);
    Rng r;
    rng_seed(&r, seed);

    EnvState sim;
    if (!determinize_one(obs, &spec, &sim, &r)) return -1;
    sim.passed_cards[obs->player] = my_passed_mask;
    sim.received_cards[obs->player] = my_received_mask;
    sim.pass_direction = obs->pass_direction;

    uint64_t root_legal = legal_mask_u64(&sim);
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

    if (endgame_trick < HAND_SIZE && obs->trick_index >= endgame_trick && out_root_pi == NULL) {
        int eg = c_pimc_maxn_act(obs, endgame_worlds, 0, 120000, seed);
        if (eg >= 0) return eg;
    }

    int max_nodes = num_iterations * 14 + 256;
    PUCTNode *pool = (PUCTNode *)malloc((size_t)max_nodes * sizeof(PUCTNode));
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
    pv3_eval_policy_probs(&sim, obs->player, root_legal, wp3, root_probs);

    if (dirichlet_eps > 1e-6 && root_cnt > 1) {
        double noise[13];
        double nsum = 0.0;
        int rc = 0;
        uint64_t rt = root_legal;
        while (rt) {
            rt &= (rt - 1ULL);
            double u = ((double)(rng_next(&r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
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
        PUCTNode *ch = &pool[ci];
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

    rng_seed(&r, seed ^ 0x9e3779b97f4a7c15ULL);
    const double inv_max = 1.0 / (double)MAX_HAND_POINTS;

    for (int it = 0; it < num_iterations; it++) {
        if (!determinize_one(obs, &spec, &sim, &r)) continue;
        sim.passed_cards[obs->player] = my_passed_mask;
        sim.received_cards[obs->player] = my_received_mask;
        sim.pass_direction = obs->pass_direction;

        int node_idx = 0;
        while (!sim.done && pool[node_idx].expanded) {
            uint64_t lm = legal_mask_u64(&sim);
            if (!lm) break;

            uint64_t missing = lm & ~pool[node_idx].child_mask;
            if (missing && num_nodes + 13 < max_nodes) {
                float probs[52];
                pv3_eval_policy_probs(&sim, sim.current_player, lm, wp3, probs);
                uint64_t mt = missing;
                while (mt) {
                    int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                    int ci = num_nodes++;
                    PUCTNode *ch = &pool[ci];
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

            int legal_visits = 0;
            double legal_prior_sum = 0.0;
            double visited_q_sum = 0.0;
            int visited_cnt = 0;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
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
                ? (visited_q_sum / (double)visited_cnt - fpu_reduction)
                : 0.75;
            double sqrt_n = sqrt((double)(legal_visits + 1));
            double inv_p = (legal_prior_sum > 1e-9) ? (1.0 / legal_prior_sum) : 1.0;

            int best_idx = -1;
            double best_score = -1e18;
            int use_forced = (node_idx == 0 && dirichlet_eps > 1e-6 && out_root_pi != NULL && legal_visits > 0);
            int forced_idx = -1;
            double forced_best_pri = -1.0;
            for (int ci = pool[node_idx].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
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
                    double score = q + c_puct * p_norm * sqrt_n / (1.0 + (double)ch->visits);
                    if (score > best_score) {
                        best_score = score;
                        best_idx = ci;
                    }
                }
            }
            if (forced_idx >= 0) best_idx = forced_idx;
            if (best_idx < 0) break;
            node_idx = best_idx;
            env_step_one(&sim, pool[node_idx].move);
            if (pool[node_idx].visits == 0) break;
        }

        if (!sim.done && !pool[node_idx].expanded && num_nodes + 13 < max_nodes) {
            uint64_t lm = legal_mask_u64(&sim);
            float probs[52];
            pv3_eval_policy_probs(&sim, sim.current_player, lm, wp3, probs);
            uint64_t mt = lm;
            while (mt) {
                int mv = __builtin_ctzll(mt); mt &= (mt - 1ULL);
                int ci = num_nodes++;
                PUCTNode *ch = &pool[ci];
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
            for (int p = 0; p < 4; p++) rewards[p] = 1.0 - ((double)sim.scores[p] * inv_max);
        } else {
            double pred[4];
            pv3_eval_value(&sim, wv3, pred, NULL);
            for (int p = 0; p < 4; p++) rewards[p] = 1.0 - pred[p];
        }

        while (node_idx != -1) {
            PUCTNode *nd = &pool[node_idx];
            nd->visits++;
            if (nd->player_just_moved < 4) nd->total_reward += rewards[nd->player_just_moved];
            node_idx = nd->parent;
        }
    }

    int best_move = __builtin_ctzll(root_legal);
    int best_ci = -1;
    int best_visits = -1;
    int total_visits = 0;
    double root_p_sum = 0.0;
    for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
        PUCTNode *ch = &pool[ci];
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
            double inv_rp = (root_p_sum > 1e-9) ? (1.0 / root_p_sum) : 1.0;
            double sqrt_n = sqrt((double)(total_visits + 1));
            PUCTNode *bch = &pool[best_ci];
            double best_q = (bch->visits > 0) ? (bch->total_reward / (double)bch->visits) : 0.75;
            double best_puct = best_q + c_puct * ((double)bch->prior * inv_rp) * sqrt_n / (1.0 + (double)bch->visits);

            double pruned[52];
            memset(pruned, 0, sizeof(pruned));
            double p_tot = 0.0;
            for (int ci = pool[0].first_child; ci != -1; ci = pool[ci].next_sibling) {
                PUCTNode *ch = &pool[ci];
                if (!((root_legal >> ch->move) & 1ULL) || ch->visits <= 0) continue;
                int v_eff = ch->visits;
                if (ci != best_ci) {
                    double p_norm = (double)ch->prior * inv_rp;
                    int n_forced = (int)floor(sqrt(2.0 * p_norm * (double)total_visits));
                    double ch_q = ch->total_reward / (double)ch->visits;
                    int max_sub = (n_forced < v_eff) ? n_forced : v_eff;
                    while (max_sub > 0 && v_eff > 0) {
                        double puct_after = ch_q + c_puct * p_norm * sqrt_n / (1.0 + (double)(v_eff - 1));
                        if (puct_after < best_puct) {
                            v_eff--;
                            max_sub--;
                        } else {
                            break;
                        }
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
                PUCTNode *ch = &pool[ci];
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

int c_puct_pv3_act(
    const ObsInput *obs,
    const uint8_t *wv3,
    const uint8_t *wp3,
    int num_iterations,
    double c_puct,
    double fpu_reduction,
    int endgame_trick,
    int endgame_worlds,
    uint64_t my_passed_mask,
    uint64_t my_received_mask,
    uint64_t seed
) {
    return c_puct_pv3_core(
        obs, wv3, wp3, num_iterations, c_puct, fpu_reduction, 0.0,
        endgame_trick, endgame_worlds, seed, NULL, my_passed_mask, my_received_mask
    );
}

/* Unified L6 v3 KataGo-Aux Data Generator:
 *   - teacher_mode == 1: plays games with v2 fp32 teacher (wv_v2, wp_v2), encodes v3 features (484 / 644)!
 *   - teacher_mode == 0: plays games with v3 quantized (wv3, wp3), optional 15% league (wv3_opp/wp3_opp
 *                        OR v2 opponent wv_v2/wp_v2 when wv3_opp == NULL && wv_v2 != NULL).
 * Always uses KataGo Playout Cap + Forced Playouts + Policy Pruning + Aux targets. */
void c_generate_pv3_data(
    int n_hands,
    int teacher_mode,
    int full_iters,
    int fast_iters,
    double full_prob,
    const uint8_t *wv3,
    const uint8_t *wp3,
    const float *wpass,
    const uint8_t *wv3_opp,
    const uint8_t *wp3_opp,
    const float *wv_v2,
    const float *wp_v2,
    double league_prob,
    double c_puct,
    double dirichlet_eps,
    double opp_pass_temp,
    int pass_worlds,
    int endgame_trick,
    uint64_t seed,
    float *out_vx,
    float *out_vy,
    float *out_v_aux,
    int32_t *out_v_count,
    float *out_px,
    uint8_t *out_pmask,
    float *out_ppi,
    int8_t *out_p_aux,
    int32_t *out_p_count,
    float *out_pass_x,
    uint8_t *out_pass_mask,
    float *out_pass_y,
    int32_t *out_pass_count
) {
    Rng r;
    rng_seed(&r, seed);
    const float inv26 = 1.0f / 26.0f;
    const float inv13 = 1.0f / 13.0f;
    int32_t v_total = 0;
    int32_t p_total = 0;
    int32_t pass_total = 0;

    float *h_vx = (float *)malloc((size_t)64 * PV3_V_IN * sizeof(float));
    int32_t h_vref[64];
    if (!h_vx) return;

    int has_opp = (!teacher_mode) && (wv3_opp != NULL || wv_v2 != NULL) && (league_prob > 1e-6);

    for (int h = 0; h < n_hands; h++) {
        EnvState s;
        env_reset_one(&s, &r);
        int pd = h & 3;
        s.pass_direction = (uint8_t)pd;

        /* Seat type: 0 = primary (v3 or teacher), 1 = v3 league opp, 2 = v2 league opp */
        uint8_t seat_type[4] = { 0, 0, 0, 0 };
        if (has_opp) {
            double u = ((double)(rng_next(&r) >> 11)) * (1.0 / 9007199254740992.0);
            if (u < league_prob) {
                int os = (int)rng_bound(&r, 4);
                int os2 = (os + 1 + (int)rng_bound(&r, 3)) & 3;
                uint8_t otype = (wv3_opp != NULL) ? 1 : 2;
                seat_type[os] = otype;
                if ((rng_next(&r) & 1ULL) != 0ULL) seat_type[os2] = otype;
            }
        }

        if (pd != 0) {
            s.phase = 1;
            s.current_player = 0;
            s.trick_leader = 0;
            int planned_seat = (int)rng_bound(&r, 4);
            for (int p = 0; p < 4; p++) {
                if (p == planned_seat) {
                    ObsInput obs;
                    obs_from_env(&s, p, &obs);
                    int32_t best3[3] = { 0, 1, 2 };
                    int ok = 0;
                    if (teacher_mode || seat_type[p] == 2) {
                        ok = c_pv2_pass_plan(&obs, wv_v2, wpass, pass_worlds, opp_pass_temp, best3, rng_next(&r));
                    } else {
                        const uint8_t *wv_use = (seat_type[p] == 1) ? wv3_opp : wv3;
                        ok = c_pv3_pass_plan(&obs, wv_use, wpass, pass_worlds, opp_pass_temp, best3, rng_next(&r));
                    }
                    if (ok) {
                        uint64_t pm = (1ULL << best3[0]) | (1ULL << best3[1]) | (1ULL << best3[2]);
                        s.pending_pass[p] = pm;
                        if (out_pass_x != NULL && out_pass_mask != NULL && out_pass_y != NULL && seat_type[p] == 0) {
                            float *px_row = out_pass_x + (size_t)pass_total * PV2_PASS_IN;
                            uint8_t *pm_row = out_pass_mask + (size_t)pass_total * 52;
                            float *py_row = out_pass_y + (size_t)pass_total * 52;
                            memset(px_row, 0, PV2_PASS_IN * sizeof(float));
                            memset(pm_row, 0, 52);
                            memset(py_row, 0, 52 * sizeof(float));
                            write_bitmask_f32(s.hands[p], px_row);
                            px_row[52 + pd] = 1.0f;
                            uint64_t hm = s.hands[p];
                            while (hm) {
                                int c = __builtin_ctzll(hm); hm &= (hm - 1ULL);
                                pm_row[c] = 1;
                            }
                            py_row[best3[0]] = 1.0f;
                            py_row[best3[1]] = 1.0f;
                            py_row[best3[2]] = 1.0f;
                            pass_total++;
                        }
                    } else {
                        s.pending_pass[p] = pv2_pick_pass_mask(s.hands[p], pd, wpass, opp_pass_temp, &r);
                    }
                } else {
                    s.pending_pass[p] = pv2_pick_pass_mask(s.hands[p], pd, wpass, opp_pass_temp, &r);
                }
            }
            env_finish_pass_swap(&s);
        }

        int n_vrec = 0;
        int q_spades_owner = -1;
        int q_in_cur_trick = 0;
        int tricks_won[4] = { 0, 0, 0, 0 };

        for (int rp = 0; rp < 4; rp++) {
            pv3_encode_v_one(&s, rp, h_vx + (size_t)n_vrec * PV3_V_IN);
            h_vref[n_vrec++] = rp;
        }

        while (!s.done) {
            int p = s.current_player;
            uint64_t lm = legal_mask_u64(&s);
            int lcnt = __builtin_popcountll(lm);
            int mv;

            if (lcnt <= 1) {
                mv = __builtin_ctzll(lm);
            } else if (endgame_trick < HAND_SIZE && s.trick_index >= endgame_trick) {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                mv = c_pimc_maxn_act(&obs, 8, 0, 60000, rng_next(&r));
                if (mv < 0) mv = __builtin_ctzll(lm);
            } else {
                ObsInput obs;
                obs_from_env(&s, p, &obs);
                double u_cap = ((double)(rng_next(&r) >> 11)) * (1.0 / 9007199254740992.0);
                int is_full = (seat_type[p] == 0) && (u_cap < full_prob);
                int iters = is_full ? full_iters : fast_iters;
                double d_eps = is_full ? dirichlet_eps : 0.0;

                float pi[52];
                if (teacher_mode || seat_type[p] == 2) {
                    mv = c_puct_pv2_core(
                        &obs, wv_v2, wp_v2, iters, c_puct, 0.08, 0.0, d_eps,
                        endgame_trick, 24, rng_next(&r), pi,
                        s.passed_cards[p], s.received_cards[p]
                    );
                } else {
                    const uint8_t *wv_use = (seat_type[p] == 1) ? wv3_opp : wv3;
                    const uint8_t *wp_use = (seat_type[p] == 1) ? wp3_opp : wp3;
                    mv = c_puct_pv3_core(
                        &obs, wv_use, wp_use, iters, c_puct, 0.08, d_eps,
                        endgame_trick, 24, rng_next(&r), pi,
                        s.passed_cards[p], s.received_cards[p]
                    );
                }
                if (mv < 0) mv = __builtin_ctzll(lm);

                if (is_full) {
                    pv3_encode_p_one(&s, p, out_px + (size_t)p_total * PV3_P_IN);
                    uint8_t *mrow = out_pmask + (size_t)p_total * 52;
                    memset(mrow, 0, 52);
                    uint64_t t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        mrow[c] = 1;
                    }
                    memcpy(out_ppi + (size_t)p_total * 52, pi, 52 * sizeof(float));

                    int8_t *arow = out_p_aux + (size_t)p_total * 52;
                    memset(arow, -1, 52);
                    for (int off = 1; off <= 3; off++) {
                        uint64_t oh = s.hands[(p + off) & 3];
                        while (oh) {
                            int c = __builtin_ctzll(oh); oh &= (oh - 1ULL);
                            arow[c] = (int8_t)(off - 1);
                        }
                    }
                    p_total++;
                }

                if (s.trick_index < 4 && ((is_full && (rng_next(&r) & 3ULL) == 0ULL) ||
                                          (!is_full && (rng_next(&r) & 7ULL) == 0ULL))) {
                    double u = ((double)(rng_next(&r) >> 11)) * (1.0 / 9007199254740992.0);
                    double acc_p = 0.0;
                    uint64_t t = lm;
                    while (t) {
                        int c = __builtin_ctzll(t); t &= (t - 1ULL);
                        acc_p += (double)pi[c];
                        if (u <= acc_p) { mv = c; break; }
                    }
                }
            }

            if (mv == QUEEN_OF_SPADES) q_in_cur_trick = 1;
            int prev_tidx = s.trick_index;
            env_step_one(&s, mv);
            if (s.trick_index > prev_tidx) {
                int w = s.trick_leader;
                tricks_won[w]++;
                if (q_in_cur_trick) {
                    q_spades_owner = w;
                    q_in_cur_trick = 0;
                }
            }

            if (!s.done && n_vrec < 64) {
                pv3_encode_v_one(&s, s.current_player, h_vx + (size_t)n_vrec * PV3_V_IN);
                h_vref[n_vrec] = s.current_player;
                n_vrec++;
            }
        }

        for (int i = 0; i < n_vrec; i++) {
            int ref = h_vref[i];
            memcpy(out_vx + (size_t)v_total * PV3_V_IN, h_vx + (size_t)i * PV3_V_IN, PV3_V_IN * sizeof(float));
            float *y = out_vy + (size_t)v_total * PV3_V_OUT;
            float *va = out_v_aux + (size_t)v_total * 8;
            for (int off = 0; off < 4; off++) {
                int seat = (ref + off) & 3;
                y[off] = (float)s.scores[seat] * inv26;
                y[4 + off] = (s.moon_shooter == seat) ? 1.0f : 0.0f;
                va[off] = (q_spades_owner == seat) ? 1.0f : 0.0f;
                va[4 + off] = (float)tricks_won[seat] * inv13;
            }
            v_total++;
        }
    }

    free(h_vx);
    *out_v_count = v_total;
    *out_p_count = p_total;
    *out_pass_count = pass_total;
}
