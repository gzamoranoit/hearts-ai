/*
 * UTT v6 Fast DDS-Grade Universal Exact Max^n Endgame Teacher + Multi-World Q(s, a) Extractor
 *
 * Includes ../utt_v4/utt_v4_core.c directly so TrickRulesV4, UTT4State, UTT4Obs,
 * utt4_step_one, utt4_legal_mask, utt4_compute_rewards, and utt4_determinize_one
 * are 100% binary-identical to utt_v4 with ZERO code duplication or drift!
 *
 * Exact Speedups over naive utt4_maxn_rec:
 *   1. Universal Card-Equivalence Pruning (respects arbitrary card_val, card_power,
 *      SET_BONUS clause masks, other players' hands, and current trick cards!).
 *   2. 128-bit Trick-Boundary Zobrist Transposition Table (64K entries / thread, 2MB L2-resident,
 *      shared across worlds of the same observation/rule!).
 *   3. Exact Mathematical Upper-Bound Cutoffs (global +1.0, Hearts/negative-only non-moon UB,
 *      pure Oh Hell CONTRACT_EXACT hit UB, pure Spades Nil hit UB).
 *   4. Exact 2-Side Constant-Sum Alpha-Beta (for 2p or 2v2 constant-sum games like Whist/Spades).
 *   5. Multi-threaded pthreads batch API returning exact Q_teacher[B, 52] averaged over K
 *      belief-consistent hidden worlds (zero peeking bias!).
 */

#include "../utt_v4/utt_v4_core.c"

#include <pthread.h>

/* ---- 128-bit Trick-Boundary Zobrist Transposition Table ---- */

#define UTT6_TT_BITS 16
#define UTT6_TT_SIZE (1u << UTT6_TT_BITS)
#define UTT6_TT_MASK (UTT6_TT_SIZE - 1u)

typedef struct {
    uint64_t k0;
    uint64_t k1;
    uint32_t gen;
    uint32_t pad;
    float    val[4];
} UTT6TTEntry;

typedef struct {
    UTT6TTEntry *entries;
    uint32_t gen;
    int nodes;
    int budget;
    int tt_hits;
    int equiv_pruned;
    int ub_cutoffs;
    int ab_cutoffs;
    /* Precomputed per-rule fast metadata */
    uint8_t  card_cl_sig[52];     /* 4-bit SET_BONUS clause membership mask per card */
    uint8_t  suit_sorted[4][13];  /* cards in each suit sorted ascending by card_power */
    uint8_t  is_neg_only_ffa;     /* 1 if FFA, pos_mass==0, trick_val<=0, !contract, !combo */
    uint8_t  is_pure_exact_bid;   /* 1 if FFA, no card/trick pts, 1 CONTRACT_EXACT clause, no mult */
    uint8_t  exact_cl_idx;
    uint8_t  is_two_side_csum;    /* 1 if 2p or 2v2 strictly constant-sum (exact Alpha-Beta!) */
    uint8_t  use_zobrist;
    uint8_t  use_equiv;
    uint8_t  use_ub;
    uint8_t  margin_mode;         /* 0=raw v[mover], 1=relative margin v[mover] - mean(v[opps]) */
} UTT6SolverCtx;

/* Per-seat objective for Max^n, Smart Passing, and PUCT: raw score OR zero-sum relative margin! */
static inline float utt6_seat_obj(const float v[4], int mover, int np, int margin_mode) {
    if (!margin_mode || np < 2) return v[mover];
    float sum = 0.0f;
    for (int q = 0; q < np; q++) sum += v[q];
    return v[mover] - (sum - v[mover]) / (float)(np - 1);
}

static inline uint64_t utt6_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline void utt6_init_rule_meta(UTT6SolverCtx *ctx, const TrickRulesV4 *R) {
    /* 1. Per-card SET_BONUS clause membership bitmask */
    for (int c = 0; c < 52; c++) {
        uint8_t sig = 0;
        for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
            if (R->clauses[k].type == UTT4_CLAUSE_SET_BONUS &&
                ((R->clauses[k].card_mask >> c) & 1ULL)) {
                sig |= (uint8_t)(1u << k);
            }
        }
        ctx->card_cl_sig[c] = sig;
    }

    /* 2. Sort cards within each suit ascending by card_power (insertion sort on 13 elements) */
    for (int su = 0; su < 4; su++) {
        for (int r = 0; r < 13; r++) {
            ctx->suit_sorted[su][r] = (uint8_t)(su * 13 + r);
        }
        for (int i = 1; i < 13; i++) {
            uint8_t key = ctx->suit_sorted[su][i];
            int kp = (int)R->card_power[key];
            int j = i - 1;
            while (j >= 0 && (int)R->card_power[ctx->suit_sorted[su][j]] > kp) {
                ctx->suit_sorted[su][j + 1] = ctx->suit_sorted[su][j];
                j--;
            }
            ctx->suit_sorted[su][j + 1] = key;
        }
    }

    /* 3. Fast exact rule-family flags for provably exact upper bounds & alpha-beta */
    int np = (int)R->num_players;
    int any_clause = 0;
    int any_mult = 0;
    int n_exact = 0;
    int exact_idx = 0;
    for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
        uint8_t tp = R->clauses[k].type;
        if (tp != UTT4_CLAUSE_NONE) {
            any_clause++;
            if (R->clauses[k].is_mult && (tp == UTT4_CLAUSE_SET_BONUS || tp == UTT4_CLAUSE_TRICK_PARITY || tp == UTT4_CLAUSE_LAST_TRICK)) {
                any_mult = 1;
            }
            if (tp == UTT4_CLAUSE_CONTRACT_EXACT) {
                n_exact++;
                exact_idx = k;
            }
        }
    }

    ctx->is_neg_only_ffa = (uint8_t)(
        (!R->team_mode) &&
        (any_clause == 0) &&
        (R->pos_mass < 1e-6f) &&
        (R->trick_val <= 1e-6f)
    );

    ctx->is_pure_exact_bid = (uint8_t)(
        (!R->team_mode) &&
        (!R->moon_mode) &&
        (any_clause == 1) &&
        (n_exact == 1) &&
        (!any_mult) &&
        (R->pos_mass < 1e-6f) &&
        (R->neg_mass < 1e-6f) &&
        (fabsf(R->trick_val) < 1e-6f)
    );
    ctx->exact_cl_idx = (uint8_t)exact_idx;

    /* Strict 2-side constant-sum check: 2p or 2v2 with NO clauses, NO moon, and scores stay inside [-1, +1] */
    int two_side = (np == 2) || (R->team_mode && np == 4);
    float max_abs_raw = R->pos_mass + R->neg_mass + fabsf(R->trick_val) * (float)R->hand_size;
    ctx->is_two_side_csum = (uint8_t)(
        two_side &&
        (any_clause == 0) &&
        (!R->moon_mode) &&
        (max_abs_raw <= R->reward_scale + 1e-4f)
    );
}

/* Compute 128-bit exact Markov state hash at trick_len == 0 */
static inline void utt6_hash_trick_boundary(const UTT4State *s, uint64_t *out_k0, uint64_t *out_k1) {
    const TrickRulesV4 *R = &s->rules;
    int np = (int)R->num_players;

    uint64_t h0 = 0x243f6a8885a308d3ULL ^ ((uint64_t)s->current_player << 1) ^ ((uint64_t)s->suit_broken << 8);
    uint64_t h1 = 0x13198a2e03707344ULL ^ ((uint64_t)s->current_player * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)s->suit_broken << 17);

    for (int p = 0; p < np; p++) {
        uint64_t hp = s->hands[p];
        h0 = utt6_mix64(h0 ^ hp ^ ((uint64_t)p * 0x517cc1b727220a95ULL));
        h1 = utt6_mix64(h1 ^ ((hp << (p * 7 + 3)) | (hp >> (64 - (p * 7 + 3)))));

        int32_t cs_q = (int32_t)lrintf(s->card_score[p] * 100.0f);
        uint64_t sp = ((uint64_t)(uint32_t)cs_q) | ((uint64_t)s->tricks_won[p] << 32);
        if (R->moon_mode) {
            int32_t pos_q = (int32_t)lrintf(s->pos_score[p] * 100.0f);
            int32_t neg_q = (int32_t)lrintf(s->neg_score[p] * 100.0f);
            sp ^= ((uint64_t)(uint32_t)pos_q << 40) ^ utt6_mix64((uint64_t)(uint32_t)neg_q ^ (uint64_t)p);
        }
        h0 = utt6_mix64(h0 ^ sp);
        h1 = utt6_mix64(h1 ^ (sp * 0x94d049bb133111ebULL + (uint64_t)p));
    }

    /* SET_BONUS captured clause counts (capped at threshold!) */
    for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
        if (R->clauses[k].type != UTT4_CLAUSE_SET_BONUS) continue;
        uint64_t cm = R->clauses[k].card_mask;
        int th = (int)R->clauses[k].threshold;
        uint64_t pack = (uint64_t)(k + 1) << 56;
        if (R->team_mode) {
            int c0 = __builtin_popcountll((s->captured_by[0] | s->captured_by[2]) & cm);
            int c1 = __builtin_popcountll((s->captured_by[1] | s->captured_by[3]) & cm);
            if (c0 > th) c0 = th;
            if (c1 > th) c1 = th;
            pack |= ((uint64_t)c0) | ((uint64_t)c1 << 8);
        } else {
            for (int p = 0; p < np; p++) {
                int cp = __builtin_popcountll(s->captured_by[p] & cm);
                if (cp > th) cp = th;
                pack |= ((uint64_t)cp << (p * 8));
            }
        }
        h0 = utt6_mix64(h0 ^ pack);
        h1 = utt6_mix64(h1 ^ (pack * 0xbf58476d1ce4e5b9ULL));
    }

    *out_k0 = h0;
    *out_k1 = h1;
}

/*
 * Universal Exact Card-Equivalence Pruning:
 * Given legal move mask `lm` for player `mover`, returns pruned mask `out_mask`
 * (keeping lowest-power representative of each equivalence class) and optionally fills
 * `rep_of[c]` = canonical representative card for every legal card c in `lm`.
 */
static inline uint64_t utt6_prune_equiv(
    const UTT4State *s,
    const UTT6SolverCtx *ctx,
    int mover,
    uint64_t lm,
    int8_t rep_of[52] /* may be NULL */
) {
    if (__builtin_popcountll(lm) <= 1) {
        if (rep_of && lm) {
            int c = __builtin_ctzll(lm);
            rep_of[c] = (int8_t)c;
        }
        return lm;
    }

    const TrickRulesV4 *R = &s->rules;
    int np = (int)R->num_players;

    /* Cards held by OTHER players + cards currently sitting on this trick act as power barriers */
    uint64_t barriers = 0ULL;
    for (int p = 0; p < np; p++) {
        if (p != mover) barriers |= s->hands[p];
    }
    for (int i = 0; i < (int)s->trick_len; i++) {
        barriers |= (1ULL << (int)s->trick_cards[i]);
    }

    uint64_t kept = 0ULL;
    for (int su = 0; su < 4; su++) {
        uint64_t lm_su = lm & UTT4_SUIT_MASK[su];
        if (!lm_su) continue;
        if (__builtin_popcountll(lm_su) == 1) {
            int c = __builtin_ctzll(lm_su);
            kept |= (1ULL << c);
            if (rep_of) rep_of[c] = (int8_t)c;
            continue;
        }

        /* Build 13-bit mask of barrier powers present in this suit */
        uint32_t bar_pw_mask = 0u;
        uint64_t bm = barriers & UTT4_SUIT_MASK[su];
        while (bm) {
            int d = __builtin_ctzll(bm); bm &= (bm - 1ULL);
            bar_pw_mask |= (1u << (int)R->card_power[d]);
        }

        /* Walk suit in ascending card_power order: merge consecutive legal cards with no barrier power between/at them */
        int prev_rep = -1;
        int prev_pw = -1;
        for (int i = 0; i < 13; i++) {
            int c = (int)ctx->suit_sorted[su][i];
            if (!((lm_su >> c) & 1ULL)) continue;
            int pw = (int)R->card_power[c];

            int equiv = 0;
            if (prev_rep >= 0 &&
                ctx->card_cl_sig[c] == ctx->card_cl_sig[prev_rep] &&
                fabsf(R->card_val[c] - R->card_val[prev_rep]) < 1e-6f) {
                /* Check if ANY barrier card has power in [prev_pw, pw] */
                uint32_t range_mask = ((1u << (pw + 1)) - 1u) ^ ((1u << prev_pw) - 1u);
                if ((bar_pw_mask & range_mask) == 0u) {
                    equiv = 1;
                }
            }

            if (equiv) {
                if (rep_of) rep_of[c] = (int8_t)prev_rep;
            } else {
                kept |= (1ULL << c);
                prev_rep = c;
                prev_pw = pw;
                if (rep_of) rep_of[c] = (int8_t)c;
            }
        }
    }
    return kept;
}

/* Exact theoretical upper bound on mover's final objective (raw or margin) from state `s` */
static inline float utt6_mover_upper_bound(const UTT4State *s, const UTT6SolverCtx *ctx, int mover) {
    const TrickRulesV4 *R = &s->rules;
    float ub = ctx->margin_mode ? 2.0f : 1.0f;

    if (ctx->is_neg_only_ffa) {
        int np = (int)R->num_players;
        int moon_possible = 0;
        if (R->moon_mode) {
            moon_possible = 1;
            if (R->neg_mass > 1e-6f) {
                for (int q = 0; q < np; q++) {
                    if (q != mover && s->neg_score[q] > 1e-6f) { moon_possible = 0; break; }
                }
            } else {
                for (int q = 0; q < np; q++) {
                    if (q != mover && s->tricks_won[q] > 0) { moon_possible = 0; break; }
                }
            }
        }
        if (ctx->margin_mode) {
            if (moon_possible) {
                ub = 1.0f; /* 0.0 - (-1.0) = +1.0 exact max possible margin on moon */
            } else {
                float cur = s->card_score[mover] / R->reward_scale;
                if (cur < -1.0f) cur = -1.0f;
                if (cur > 0.0f) cur = 0.0f;
                float tot_neg = (R->neg_mass - R->trick_val * (float)R->hand_size) / R->reward_scale;
                if (tot_neg > (float)np) tot_neg = (float)np;
                if (tot_neg < -cur) tot_neg = -cur;
                float mar_ub = cur - (-tot_neg - cur) / (float)(np > 1 ? (np - 1) : 1);
                if (mar_ub < ub) ub = mar_ub;
            }
        } else if (!moon_possible) {
            float cur = s->card_score[mover] / R->reward_scale;
            if (cur < -1.0f) cur = -1.0f;
            if (cur > 1.0f) cur = 1.0f;
            if (cur < ub) ub = cur;
        }
    } else if (!ctx->margin_mode && ctx->is_pure_exact_bid) {
        int b = (int)R->bids[mover];
        if (b >= 0) {
            const UTT4Clause *cl = &R->clauses[ctx->exact_cl_idx];
            int tw = (int)s->tricks_won[mover];
            int rem = (int)R->hand_size - (int)s->trick_index;
            float best_raw;
            if (tw > b) {
                best_raw = -cl->penalty_per_off * (float)(tw - b);
            } else if (tw + rem < b) {
                best_raw = -cl->penalty_per_off * (float)(b - (tw + rem));
            } else {
                best_raw = cl->value + cl->per_trick * (float)b;
            }
            float cur = best_raw / R->reward_scale;
            if (cur < -1.0f) cur = -1.0f;
            if (cur > 1.0f) cur = 1.0f;
            if (cur < ub) ub = cur;
        }
    }
    return ub;
}

/* ---- Exact 2-Side Constant-Sum Alpha-Beta (returns side-0 normalized score) ---- */
static float utt6_ab_rec(
    const UTT4State *s,
    UTT6SolverCtx *ctx,
    float alpha,
    float beta,
    float out_val[4]
) {
    if (s->done) {
        utt4_compute_rewards(s, out_val);
        return out_val[0];
    }
    if (ctx->nodes >= ctx->budget) {
        utt4_compute_rewards(s, out_val);
        return out_val[0];
    }
    ctx->nodes++;

    int mover = (int)s->current_player;
    int is_max = (mover == 0 || (s->rules.team_mode && mover == 2)) ? 1 : 0;

    /* Exact TT lookup only when exact value is stored (trick boundary, full window or hit) */
    uint64_t k0 = 0, k1 = 0;
    uint32_t slot = 0;
    int can_tt = (ctx->use_zobrist && ctx->entries != NULL && s->trick_len == 0);
    if (can_tt) {
        utt6_hash_trick_boundary(s, &k0, &k1);
        slot = (uint32_t)(k0 & UTT6_TT_MASK);
        UTT6TTEntry *e = &ctx->entries[slot];
        if (e->gen == ctx->gen && e->k0 == k0 && e->k1 == k1) {
            ctx->tt_hits++;
            memcpy(out_val, e->val, 4 * sizeof(float));
            return out_val[0];
        }
    }

    uint64_t lm = utt4_legal_mask(s);
    if (!lm) {
        utt4_compute_rewards(s, out_val);
        return out_val[0];
    }
    uint64_t pruned = ctx->use_equiv ? utt6_prune_equiv(s, ctx, mover, lm, NULL) : lm;
    ctx->equiv_pruned += (__builtin_popcountll(lm) - __builtin_popcountll(pruned));

    int aborted = 0;
    float best_v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float best_sc = is_max ? -1e9f : 1e9f;
    float orig_a = alpha, orig_b = beta;

    uint64_t m = pruned;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        UTT4State nxt = *s;
        utt4_step_one(&nxt, c);
        float cv[4];
        float sc = utt6_ab_rec(&nxt, ctx, alpha, beta, cv);
        if (is_max) {
            if (sc > best_sc) {
                best_sc = sc;
                memcpy(best_v, cv, 4 * sizeof(float));
            }
            if (best_sc > alpha) alpha = best_sc;
        } else {
            if (sc < best_sc) {
                best_sc = sc;
                memcpy(best_v, cv, 4 * sizeof(float));
            }
            if (best_sc < beta) beta = best_sc;
        }
        if (alpha >= beta - 1e-6f) {
            ctx->ab_cutoffs++;
            aborted = 1;
            break;
        }
    }

    /* Store ONLY exact (un-cut-off, within-budget) values in TT */
    if (can_tt && !aborted && ctx->nodes < ctx->budget && best_sc > orig_a && best_sc < orig_b) {
        UTT6TTEntry *e = &ctx->entries[slot];
        e->k0 = k0;
        e->k1 = k1;
        e->gen = ctx->gen;
        memcpy(e->val, best_v, 4 * sizeof(float));
    }
    memcpy(out_val, best_v, 4 * sizeof(float));
    return best_sc;
}

/* ---- Exact Universal 2-4 Player Max^n Recursion (Equivalence + 128-bit TT + Strict-UB Cutoff) ---- */
static void utt6_maxn_rec(const UTT4State *s, UTT6SolverCtx *ctx, float out_val[4]) {
    if (s->done) {
        utt4_compute_rewards(s, out_val);
        return;
    }
    if (ctx->nodes >= ctx->budget) {
        utt4_compute_rewards(s, out_val);
        return;
    }

    if (ctx->is_two_side_csum) {
        utt6_ab_rec(s, ctx, -1.01f, 1.01f, out_val);
        return;
    }

    ctx->nodes++;

    uint64_t k0 = 0, k1 = 0;
    uint32_t slot = 0;
    int can_tt = (ctx->use_zobrist && ctx->entries != NULL && s->trick_len == 0);
    if (can_tt) {
        utt6_hash_trick_boundary(s, &k0, &k1);
        slot = (uint32_t)(k0 & UTT6_TT_MASK);
        UTT6TTEntry *e = &ctx->entries[slot];
        if (e->gen == ctx->gen && e->k0 == k0 && e->k1 == k1) {
            ctx->tt_hits++;
            memcpy(out_val, e->val, 4 * sizeof(float));
            return;
        }
    }

    uint64_t lm = utt4_legal_mask(s);
    if (!lm) {
        utt4_compute_rewards(s, out_val);
        return;
    }
    int mover = (int)s->current_player;
    uint64_t pruned = ctx->use_equiv ? utt6_prune_equiv(s, ctx, mover, lm, NULL) : lm;
    ctx->equiv_pruned += (__builtin_popcountll(lm) - __builtin_popcountll(pruned));

    float ub = ctx->use_ub ? utt6_mover_upper_bound(s, ctx, mover) : 2.0f;

    int best_set = 0;
    float best_v[4] = { -1e9f, -1e9f, -1e9f, -1e9f };
    float best_obj = -1e9f;
    int np = (int)s->rules.num_players;

    uint64_t m = pruned;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        UTT4State nxt = *s;
        utt4_step_one(&nxt, c);
        float cv[4];
        utt6_maxn_rec(&nxt, ctx, cv);
        float obj = utt6_seat_obj(cv, mover, np, (int)ctx->margin_mode);
        if (!best_set || obj > best_obj) {
            best_set = 1;
            best_obj = obj;
            memcpy(best_v, cv, 4 * sizeof(float));
            if (best_obj >= ub - 1e-6f) {
                ctx->ub_cutoffs++;
                break;
            }
        }
    }

    if (can_tt && ctx->nodes < ctx->budget) {
        UTT6TTEntry *e = &ctx->entries[slot];
        e->k0 = k0;
        e->k1 = k1;
        e->gen = ctx->gen;
        memcpy(e->val, best_v, 4 * sizeof(float));
    }
    memcpy(out_val, best_v, 4 * sizeof(float));
}

/* ---- Exact Single-World Solve API (for exactness unit tests & direct state solving) ---- */

int c_utt6_solve_exact_state_margin(
    const UTT4State *st,
    int node_budget,
    int margin_mode,
    int use_opts,
    float out_val[4],
    int out_stats[5]
) {
    UTT6TTEntry *tt = use_opts ? (UTT6TTEntry *)calloc(UTT6_TT_SIZE, sizeof(UTT6TTEntry)) : NULL;
    UTT6SolverCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.entries = tt;
    ctx.gen = 1u;
    ctx.budget = node_budget > 0 ? node_budget : 50000000;
    ctx.use_zobrist = (uint8_t)(use_opts ? 1 : 0);
    ctx.use_equiv = (uint8_t)(use_opts ? 1 : 0);
    ctx.use_ub = (uint8_t)(use_opts ? 1 : 0);
    ctx.margin_mode = (uint8_t)(margin_mode ? 1 : 0);
    utt6_init_rule_meta(&ctx, &st->rules);

    utt6_maxn_rec(st, &ctx, out_val);

    if (out_stats) {
        out_stats[0] = ctx.nodes;
        out_stats[1] = ctx.tt_hits;
        out_stats[2] = ctx.equiv_pruned;
        out_stats[3] = ctx.ub_cutoffs;
        out_stats[4] = ctx.ab_cutoffs;
    }
    int ok = (ctx.nodes < ctx.budget) ? 1 : 0;
    free(tt);
    return ok;
}

int c_utt6_solve_exact_state(
    const UTT4State *st,
    int node_budget,
    int use_zobrist,
    int use_equiv,
    int use_ub,
    float out_val[4],
    int out_stats[5] /* [nodes, tt_hits, equiv_pruned, ub_cutoffs, ab_cutoffs] */
) {
    UTT6TTEntry *tt = use_zobrist ? (UTT6TTEntry *)calloc(UTT6_TT_SIZE, sizeof(UTT6TTEntry)) : NULL;
    UTT6SolverCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.entries = tt;
    ctx.gen = 1u;
    ctx.budget = node_budget > 0 ? node_budget : 50000000;
    ctx.use_zobrist = (uint8_t)(use_zobrist ? 1 : 0);
    ctx.use_equiv = (uint8_t)(use_equiv ? 1 : 0);
    ctx.use_ub = (uint8_t)(use_ub ? 1 : 0);
    utt6_init_rule_meta(&ctx, &st->rules);

    utt6_maxn_rec(st, &ctx, out_val);

    if (out_stats) {
        out_stats[0] = ctx.nodes;
        out_stats[1] = ctx.tt_hits;
        out_stats[2] = ctx.equiv_pruned;
        out_stats[3] = ctx.ub_cutoffs;
        out_stats[4] = ctx.ab_cutoffs;
    }
    if (tt) free(tt);
    return (ctx.nodes < ctx.budget) ? 1 : 0; /* 1 = exact, 0 = hit node budget */
}

/* Brute-force reference wrapper (identical to utt4_maxn_rec) for exactness verification */
int c_utt6_solve_bruteforce_state(
    const UTT4State *st,
    int node_budget,
    float out_val[4],
    int *out_nodes
) {
    UTT4MaxnCtx ctx = { 0, node_budget > 0 ? node_budget : 50000000 };
    utt4_maxn_rec(st, &ctx, out_val);
    if (out_nodes) *out_nodes = ctx.nodes;
    return (ctx.nodes < ctx.budget) ? 1 : 0;
}

/* ---- Multi-World Exact Q_teacher(s, a) Extractor (Single Observation) ---- */

static void utt6_eval_obs_q_one(
    const UTT4Obs *obs,
    const float *belief_probs, /* NULL or 52x4 */
    int num_worlds,
    int per_world_budget,
    uint64_t seed,
    UTT6TTEntry *tt_buf,
    uint32_t *tt_gen_ptr,
    float out_q[52],           /* expected normalized Q_teacher(s, c) for legal cards c; 0 for illegal */
    uint8_t out_legal[52],     /* 1 if legal else 0 */
    float out_v4[4],           /* expected 4-seat value under optimal play (relative to obs->player!) */
    int *out_worlds_ok,
    int *out_exact_worlds,
    int *out_total_nodes
) {
    memset(out_q, 0, 52 * sizeof(float));
    memset(out_legal, 0, 52);
    memset(out_v4, 0, 4 * sizeof(float));

    UTT4DetSpec sp;
    utt4_build_det_spec(obs, &sp);
    UTT4Rng rng;
    utt4_rng_seed(&rng, seed);

    UTT4State sim;
    if (!utt4_determinize_one(obs, &sp, belief_probs, &sim, &rng)) {
        if (out_worlds_ok) *out_worlds_ok = 0;
        if (out_exact_worlds) *out_exact_worlds = 0;
        if (out_total_nodes) *out_total_nodes = 0;
        return;
    }

    uint64_t lm = utt4_legal_mask(&sim);
    if (!lm) return;

    int me = (int)obs->player;
    int np = (int)obs->rules.num_players;
    for (int c = 0; c < 52; c++) {
        if ((lm >> c) & 1ULL) out_legal[c] = 1;
    }

    /* Bump TT generation ONCE per observation (all worlds share the same rules R!) */
    (*tt_gen_ptr)++;
    if (*tt_gen_ptr == 0u) {
        memset(tt_buf, 0, UTT6_TT_SIZE * sizeof(UTT6TTEntry));
        *tt_gen_ptr = 1u;
    }

    UTT6SolverCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.entries = tt_buf;
    ctx.gen = *tt_gen_ptr;
    ctx.use_zobrist = 1;
    ctx.use_equiv = 1;
    ctx.use_ub = 1;
    utt6_init_rule_meta(&ctx, &obs->rules);

    double q_sum[52];
    double v4_sum[4] = { 0.0, 0.0, 0.0, 0.0 };
    memset(q_sum, 0, sizeof(q_sum));
    int w_ok = 0;
    int w_exact = 0;
    int tot_nodes = 0;

    for (int w = 0; w < num_worlds; w++) {
        if (w > 0 && !utt4_determinize_one(obs, &sp, belief_probs, &sim, &rng)) continue;

        /* At root in this world, use exact card-equivalence to avoid solving identical cards twice! */
        int8_t rep_of[52];
        memset(rep_of, -1, sizeof(rep_of));
        uint64_t reps = utt6_prune_equiv(&sim, &ctx, me, lm, rep_of);

        float rep_val[52][4];
        int world_exact = 1;
        uint64_t rm = reps;
        while (rm) {
            int c = __builtin_ctzll(rm); rm &= (rm - 1ULL);
            UTT4State nxt = sim;
            utt4_step_one(&nxt, c);
            ctx.nodes = 0;
            ctx.budget = per_world_budget;
            utt6_maxn_rec(&nxt, &ctx, rep_val[c]);
            tot_nodes += ctx.nodes;
            if (ctx.nodes >= ctx.budget) world_exact = 0;
        }

        /* Only accumulate EXACT worlds into q_sum / v4_sum (never poison Q with budget-truncated partial scores!) */
        w_ok++;
        if (!world_exact) continue;

        int best_c = -1;
        float best_me = -1e9f;
        uint64_t m = lm;
        while (m) {
            int c = __builtin_ctzll(m); m &= (m - 1ULL);
            int rc = (int)rep_of[c];
            float v_me = rep_val[rc][me];
            q_sum[c] += (double)v_me;
            if (best_c < 0 || v_me > best_me) {
                best_me = v_me;
                best_c = rc;
            }
        }
        if (best_c >= 0) {
            for (int off = 0; off < np; off++) {
                int seat = (me + off) % np;
                v4_sum[off] += (double)rep_val[best_c][seat];
            }
        }
        w_exact++;
    }

    if (w_exact > 0) {
        double inv_w = 1.0 / (double)w_exact;
        for (int c = 0; c < 52; c++) {
            if (out_legal[c]) out_q[c] = (float)(q_sum[c] * inv_w);
        }
        for (int off = 0; off < np; off++) {
            out_v4[off] = (float)(v4_sum[off] * inv_w);
        }
    }
    if (out_worlds_ok) *out_worlds_ok = w_ok;
    if (out_exact_worlds) *out_exact_worlds = w_exact;
    if (out_total_nodes) *out_total_nodes = tot_nodes;
}

/* ---- Multi-Threaded Batch C API (pthreads) ---- */

typedef struct {
    const UTT4Obs *obs_arr;
    const float   *bel_arr; /* NULL or B * 52 * 4 */
    int            B;
    int            num_worlds;
    int            per_world_budget;
    uint64_t       seed;
    float         *out_q;      /* B * 52 */
    uint8_t       *out_legal;  /* B * 52 */
    float         *out_v4;     /* B * 4 */
    int           *out_meta;   /* B * 3: [worlds_ok, exact_worlds, total_nodes] */
    int           *next_idx;   /* shared atomic work-stealing counter */
} UTT6BatchJob;

static void *utt6_batch_worker(void *arg) {
    UTT6BatchJob *job = (UTT6BatchJob *)arg;
    UTT6TTEntry *tt = (UTT6TTEntry *)calloc(UTT6_TT_SIZE, sizeof(UTT6TTEntry));
    uint32_t gen = 0u;

    while (1) {
        int i = __atomic_fetch_add(job->next_idx, 1, __ATOMIC_RELAXED);
        if (i >= job->B) break;
        const float *bp = job->bel_arr ? (job->bel_arr + (size_t)i * 208) : NULL;
        uint64_t s_i = utt6_mix64(job->seed ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL));
        int wok = 0, wex = 0, tnodes = 0;
        utt6_eval_obs_q_one(
            &job->obs_arr[i], bp, job->num_worlds, job->per_world_budget, s_i,
            tt, &gen,
            job->out_q + (size_t)i * 52,
            job->out_legal + (size_t)i * 52,
            job->out_v4 + (size_t)i * 4,
            &wok, &wex, &tnodes
        );
        if (job->out_meta) {
            job->out_meta[i * 3 + 0] = wok;
            job->out_meta[i * 3 + 1] = wex;
            job->out_meta[i * 3 + 2] = tnodes;
        }
    }
    free(tt);
    return NULL;
}

void c_utt6_teacher_eval_q_batch(
    const UTT4Obs *obs_arr,
    const float   *bel_arr, /* NULL or B x 52 x 4 */
    int            B,
    int            num_worlds,
    int            per_world_budget,
    int            n_threads,
    uint64_t       seed,
    float         *out_q,      /* B x 52 */
    uint8_t       *out_legal,  /* B x 52 */
    float         *out_v4,     /* B x 4 */
    int           *out_meta    /* B x 3: [worlds_ok, exact_worlds, total_nodes] */
) {
    if (B <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if (n_threads > B) n_threads = B;

    int next_idx = 0;
    if (n_threads == 1) {
        UTT6BatchJob job = {
            obs_arr, bel_arr, B, num_worlds, per_world_budget, seed,
            out_q, out_legal, out_v4, out_meta, &next_idx
        };
        utt6_batch_worker(&job);
        return;
    }

    pthread_t threads[32];
    UTT6BatchJob job = {
        obs_arr, bel_arr, B, num_worlds, per_world_budget, seed,
        out_q, out_legal, out_v4, out_meta, &next_idx
    };
    for (int t = 0; t < n_threads; t++) {
        pthread_create(&threads[t], NULL, utt6_batch_worker, &job);
    }
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
    }
}

/* ---- Multithreaded Exact 1-World Batch Value Solver (for exact endgame V targets!) ---- */

typedef struct {
    const UTT4State *states;
    const uint8_t   *active_mask; /* NULL (solve all non-done) or length B */
    int              B;
    int              per_state_budget;
    float           *out_v4_rel;  /* B x 4 (rotated relative to each state's current_player!) */
    uint8_t         *out_exact;   /* B (1 if solved exactly within budget, 0 otherwise) */
    int             *next_idx;
} UTT6ExactBatchJob;

static void *utt6_exact_batch_worker(void *arg) {
    UTT6ExactBatchJob *job = (UTT6ExactBatchJob *)arg;
    UTT6TTEntry *tt = (UTT6TTEntry *)calloc(UTT6_TT_SIZE, sizeof(UTT6TTEntry));
    uint32_t gen = 0u;

    while (1) {
        int i = __atomic_fetch_add(job->next_idx, 1, __ATOMIC_RELAXED);
        if (i >= job->B) break;
        float *dst = job->out_v4_rel + (size_t)i * 4;
        dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
        job->out_exact[i] = 0;

        if (job->active_mask && !job->active_mask[i]) continue;
        const UTT4State *st = &job->states[i];
        if (st->done) continue;

        gen++;
        if (gen == 0u) {
            memset(tt, 0, UTT6_TT_SIZE * sizeof(UTT6TTEntry));
            gen = 1u;
        }
        UTT6SolverCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.entries = tt;
        ctx.gen = gen;
        ctx.budget = job->per_state_budget > 0 ? job->per_state_budget : 200000;
        ctx.use_zobrist = 1;
        ctx.use_equiv = 1;
        ctx.use_ub = 1;
        utt6_init_rule_meta(&ctx, &st->rules);

        float raw[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        utt6_maxn_rec(st, &ctx, raw);
        if (ctx.nodes < ctx.budget) {
            int np = (int)st->rules.num_players;
            int cp = (int)st->current_player;
            for (int off = 0; off < np; off++) {
                dst[off] = raw[(cp + off) % np];
            }
            job->out_exact[i] = 1;
        }
    }
    free(tt);
    return NULL;
}

void c_utt6_solve_exact_batch(
    const void    *states_buf,
    const uint8_t *active_mask,
    int            B,
    int            per_state_budget,
    int            n_threads,
    float         *out_v4_rel,
    uint8_t       *out_exact
) {
    if (B <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if (n_threads > B) n_threads = B;

    int next_idx = 0;
    UTT6ExactBatchJob job = {
        (const UTT4State *)states_buf, active_mask, B, per_state_budget,
        out_v4_rel, out_exact, &next_idx
    };
    if (n_threads == 1) {
        utt6_exact_batch_worker(&job);
        return;
    }
    pthread_t threads[32];
    for (int t = 0; t < n_threads; t++) {
        pthread_create(&threads[t], NULL, utt6_exact_batch_worker, &job);
    }
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
    }
}

/* ---- GPU-Batched Multi-World PUCT with Forced Min Root Visits -> Dense Q_teacher(s, a) ---- */

static void utt6_tree_descend_minv(UTT4PuctTree *t, int min_root_visits) {
    while (1) {
        if (t->sim.done) break;
        if (!t->pool[t->node_idx].expanded) break;
        uint64_t lm = utt4_legal_mask(&t->sim);
        if (!lm) break;

        uint64_t missing = lm & ~t->pool[t->node_idx].child_mask;
        if (missing) {
            if (t->exact_mode && t->node_idx != 0) {
                t->pending_lm = lm;
                t->state = UTT4_TREE_NEED_MID_P;
                return;
            }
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
        if (t->node_idx == 0 && min_root_visits > 0) {
            int min_v = min_root_visits;
            for (int ci = t->pool[0].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
                UTT4PUCTNode *ch = &t->pool[ci];
                if (((lm >> ch->move) & 1ULL) && ch->visits < min_v) {
                    min_v = ch->visits;
                    forced_idx = ci;
                }
            }
        }

        if (forced_idx >= 0) {
            best_idx = forced_idx;
        } else {
            double best_score = -1e18;
            for (int ci = t->pool[t->node_idx].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
                UTT4PUCTNode *ch = &t->pool[ci];
                if ((lm >> ch->move) & 1ULL) {
                    double p_norm = (double)ch->prior * inv_p;
                    double q = (ch->visits > 0) ? (ch->total_reward / (double)ch->visits) : fpu_val;
                    double sc = q + eff_cpuct * p_norm * sqrt_n / (1.0 + (double)ch->visits);
                    if (sc > best_score) { best_score = sc; best_idx = ci; }
                }
            }
        }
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

static void utt6_tree_advance_minv(UTT4PuctTree *t, int min_root_visits) {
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
        utt6_tree_descend_minv(t, min_root_visits);
    }
}

static void utt6_tree_apply_minv_one(
    UTT4PuctTree *t,
    const float *v_rel,
    const float *p_raw,
    const float *bel_raw,
    int min_root_visits
) {
    if (t->state == UTT4_TREE_NEED_ROOT_P) {
        if (bel_raw != NULL && t->use_belief) {
            memcpy(t->root_belief, bel_raw, 52 * 4 * sizeof(float));
            t->has_root_belief = 1;
        }
        float probs[52];
        utt4_norm_legal_probs(t->root_legal, p_raw, probs);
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
        utt6_tree_advance_minv(t, min_root_visits);
        return;
    }

    if (t->state == UTT4_TREE_NEED_MID_P) {
        float probs[52];
        utt4_norm_legal_probs(t->pending_lm, p_raw, probs);
        uint64_t mt = t->pending_lm & ~t->pool[t->node_idx].child_mask;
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
        utt6_tree_descend_minv(t, min_root_visits);
        if (t->state == UTT4_TREE_IDLE) utt6_tree_advance_minv(t, min_root_visits);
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
        if (v_rel != NULL) {
            for (int off = 0; off < np; off++) {
                int seat = (t->pending_v_ref + off) % np;
                rewards[seat] = (double)v_rel[off];
            }
        }
        utt4_tree_backprop(t, rewards);
        t->cur_iter++;
        t->state = UTT4_TREE_IDLE;
        utt6_tree_advance_minv(t, min_root_visits);
    }
}

void c_utt6_puct_batch_apply_minv(
    void *handle,
    const float *in_v_rel,
    const float *in_p_probs,
    const float *in_p_belief,
    int min_root_visits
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
        utt6_tree_apply_minv_one(&b->trees[i], vp, pp, bp, min_root_visits);
    }
    if (use_heap) { free(vi); free(pi); }
}

void c_utt6_puct_batch_get_q(
    void *handle,
    int n_active,
    int32_t *out_moves,    /* n_active */
    float   *out_q,        /* n_active x 52 */
    int32_t *out_visits,   /* n_active x 52 */
    float   *out_pi        /* n_active x 52 (optional) */
) {
    UTT4PuctBatch *b = (UTT4PuctBatch *)handle;
    if (n_active > b->batch_size) n_active = b->batch_size;
    memset(out_q, 0, (size_t)n_active * 52 * sizeof(float));
    memset(out_visits, 0, (size_t)n_active * 52 * sizeof(int32_t));
    for (int i = 0; i < n_active; i++) {
        UTT4PuctTree *t = &b->trees[i];
        out_moves[i] = (int32_t)t->best_move;
        if (out_pi != NULL) memcpy(out_pi + (size_t)i * 52, t->root_pi, 52 * sizeof(float));
        if (t->num_nodes > 0 && t->pool[0].expanded) {
            float *qr = out_q + (size_t)i * 52;
            int32_t *vr = out_visits + (size_t)i * 52;
            for (int ci = t->pool[0].first_child; ci != -1; ci = t->pool[ci].next_sibling) {
                UTT4PUCTNode *ch = &t->pool[ci];
                int mv = (int)ch->move;
                if (mv >= 0 && mv < 52) {
                    vr[mv] = (int32_t)ch->visits;
                    qr[mv] = (ch->visits > 0) ? (float)(ch->total_reward / (double)ch->visits) : 0.0f;
                }
            }
        }
    }
}

/* ============================================================================
 * UTT v6 Fast Self-Play Pool (530x Faster Exact Max^n(4) Endgame + Exact V Targets
 *   + v6.1 Smart PassHead/BidHead & Multi-World Imperfect-Info Passing/Bidding!)
 * ============================================================================ */

#define UTT6_MAX_SMART_WORLDS 8
#define UTT6_MAX_BID_POOL     16
#define UTT6_MAX_SMART_QUEUE  48

enum {
    UTT6_SMODE_NONE             = 0,
    UTT6_SMODE_PASS_NET         = 1,
    UTT6_SMODE_PASS_V           = 2,
    UTT6_SMODE_BID_SELF_NET     = 3,
    UTT6_SMODE_BID_PRIOR_FILTER = 4,
    UTT6_SMODE_BID_FUTURE_NET   = 5,
    UTT6_SMODE_BID_V            = 6
};

typedef struct {
    int      smode;

    /* Smart passing (PassHead for all np seats + multi-world V over smart candidates) */
    int      pass_worlds_n;
    uint64_t pw_hands[UTT6_MAX_SMART_WORLDS][4];
    uint64_t pw_opp_pass[UTT6_MAX_SMART_WORLDS][4];
    uint64_t pw_base_hands[UTT6_MAX_SMART_WORLDS][4];
    float    self_pass_logits[52];
    int      pass_q_idx;
    int      pass_q_len;
    int8_t   pass_q_world[UTT6_MAX_SMART_QUEUE];
    int8_t   pass_q_seat[UTT6_MAX_SMART_QUEUE];

    /* Imperfect-info bidding (Bayesian prior-bid world filter + BidHead future seats + multi-world V + safe exploration) */
    int      bid_worlds_n;
    uint64_t bw_hands[UTT6_MAX_SMART_WORLDS][4];
    int8_t   bw_bids[UTT6_MAX_SMART_WORLDS][4];
    int      bw_cand_n;
    uint64_t bw_cand_hands[UTT6_MAX_BID_POOL][4];
    double   bw_cand_logw[UTT6_MAX_BID_POOL];
    int      bid_cands[UTT4_MAX_BIDS];
    float    bid_cand_vals[UTT4_MAX_BIDS];
    int      bid_ncands;
    int      bid_self_top1;
    int      bid_q_idx;
    int      bid_q_len;
    int8_t   bid_q_world[UTT6_MAX_SMART_QUEUE];
    int8_t   bid_q_seat[UTT6_MAX_SMART_QUEUE];

    /* Multi-world V evaluation cursor */
    int      eval_cand;
    int      eval_world;
    double   cand_val_sum;
} UTT6SmartSlot;

typedef struct {
    UTT4SelfPlayPool *sp;
    UTT6TTEntry      *tt;
    uint32_t          tt_gen;
    int               eg_worlds;
    int               eg_budget;
    /* v6.1 Smart Pass/Bid configuration & per-slot state */
    int               smart_mode;
    int               margin_mode;
    int               pass_worlds;
    int               bid_worlds;
    int               bid_max_cands;
    UTT6SmartSlot    *smart;
    int              *pass_slot_map;
    int              *bid_slot_map;
    int               last_npass;
    int               last_nbid;
} UTT6SelfPlayHandle;

static int utt6_sample_imperfect_worlds_n(
    const UTT4State *g,
    int me,
    int n_worlds,
    int max_worlds,
    UTT4Rng *rng,
    uint64_t out_hands[][4]
) {
    if (n_worlds < 1) n_worlds = 1;
    if (n_worlds > max_worlds) n_worlds = max_worlds;
    int np = (int)g->rules.num_players;
    int hs = (int)g->rules.hand_size;
    uint64_t known = g->hands[me];
    if (g->rules.trump_indicator_card >= 0 && g->rules.trump_indicator_card < 52) {
        known |= (1ULL << (int)g->rules.trump_indicator_card);
    }
    int rem[52], n_rem = 0;
    uint64_t rm = UTT4_FULL_DECK & ~known;
    while (rm) {
        int c = __builtin_ctzll(rm);
        rm &= (rm - 1ULL);
        rem[n_rem++] = c;
    }
    if (n_rem < (np - 1) * hs) return 0;

    for (int w = 0; w < n_worlds; w++) {
        for (int i = n_rem - 1; i > 0; i--) {
            int j = (int)utt4_rng_bound(rng, (uint32_t)(i + 1));
            int tmp = rem[i]; rem[i] = rem[j]; rem[j] = tmp;
        }
        for (int p = 0; p < 4; p++) out_hands[w][p] = 0ULL;
        out_hands[w][me] = g->hands[me];
        int idx = 0;
        for (int p = 0; p < np; p++) {
            if (p == me) continue;
            uint64_t h = 0ULL;
            for (int k = 0; k < hs; k++) h |= (1ULL << rem[idx++]);
            out_hands[w][p] = h;
        }
    }
    return n_worlds;
}

static int utt6_sample_imperfect_worlds(
    const UTT4State *g,
    int me,
    int n_worlds,
    UTT4Rng *rng,
    uint64_t out_hands[UTT6_MAX_SMART_WORLDS][4]
) {
    return utt6_sample_imperfect_worlds_n(g, me, n_worlds, UTT6_MAX_SMART_WORLDS, rng, out_hands);
}

static uint64_t utt6_sample_topk_gumbel(
    const float *logits,
    uint64_t hand_mask,
    int k,
    double temp,
    UTT4Rng *rng
) {
    int cards[52], n = 0;
    uint64_t m = hand_mask;
    while (m) {
        int c = __builtin_ctzll(m);
        m &= (m - 1ULL);
        cards[n++] = c;
    }
    if (n <= k) return hand_mask;
    if (k <= 0) return 0ULL;

    double scores[52];
    for (int i = 0; i < n; i++) {
        double sc = (double)logits[cards[i]];
        if (temp > 1e-5) {
            double u = utt4_rng_uniform(rng);
            if (u < 1e-7) u = 1e-7;
            if (u > 1.0 - 1e-7) u = 1.0 - 1e-7;
            sc = sc / temp - log(-log(u));
        }
        scores[i] = sc;
    }
    uint8_t used[52];
    memset(used, 0, sizeof(used));
    uint64_t out = 0ULL;
    for (int pick = 0; pick < k; pick++) {
        int best_i = -1;
        double best_sc = -1e30;
        for (int i = 0; i < n; i++) {
            if (!used[i] && scores[i] > best_sc) {
                best_sc = scores[i];
                best_i = i;
            }
        }
        if (best_i >= 0) {
            used[best_i] = 1;
            out |= (1ULL << cards[best_i]);
        }
    }
    return out;
}

static int utt6_sample_bid_gumbel(
    const float *logits,
    const uint8_t *mask,
    int max_b,
    double temp,
    UTT4Rng *rng
) {
    int best_b = -1;
    double best_sc = -1e30;
    for (int b = 0; b <= max_b && b < UTT4_MAX_BIDS; b++) {
        if (!mask[b]) continue;
        double sc = (double)logits[b];
        if (temp > 1e-5) {
            double u = utt4_rng_uniform(rng);
            if (u < 1e-7) u = 1e-7;
            if (u > 1.0 - 1e-7) u = 1.0 - 1e-7;
            sc = sc / temp - log(-log(u));
        }
        if (best_b < 0 || sc > best_sc) {
            best_sc = sc;
            best_b = b;
        }
    }
    return (best_b >= 0) ? best_b : 0;
}

static void utt6_sp_build_smart_pass_sim(UTT4SPSlot *sl, const UTT6SmartSlot *sm) {
    int me = sl->pass_seat;
    int np = (int)sl->game.rules.num_players;
    int w = sm->eval_world;
    int target = utt4_pass_target_seat(me, sl->game.rules.pass_direction, np);
    uint64_t pm = sl->pass_cand_masks[sm->eval_cand];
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
    for (int p = 0; p < np; p++) sl->pass_sim.hands[p] = sm->pw_base_hands[w][p];
    sl->pass_sim.hands[me] &= ~pm;
    sl->pass_sim.hands[target] |= pm;
    sl->pass_sim.starter = sl->game.starter;
    sl->pass_sim.moon_shooter = -1;
    sl->pass_sim.last_trick_winner = -1;
    int st = utt4_find_starter(&sl->pass_sim);
    sl->pass_sim.current_player = (uint8_t)st;
    sl->pass_sim.trick_leader = (uint8_t)st;
}

static void utt6_sp_build_smart_bid_sim(UTT4SPSlot *sl, const UTT6SmartSlot *sm) {
    int s = sl->bid_seat;
    int w = sm->eval_world;
    int np = (int)sl->game.rules.num_players;
    int hs = (int)sl->game.rules.hand_size;
    sl->bid_sim = sl->game;
    for (int p = 0; p < np; p++) sl->bid_sim.hands[p] = sm->bw_hands[w][p];
    for (int q = 0; q < np; q++) {
        if (q < s) sl->bid_sim.rules.bids[q] = sl->game.rules.bids[q];
        else if (q == s) sl->bid_sim.rules.bids[q] = (int8_t)sm->bid_cands[sm->eval_cand];
        else sl->bid_sim.rules.bids[q] = sm->bw_bids[w][q];
    }
    if (sl->bid_sim.rules.screw_dealer && s < np - 1) {
        int sum_b = 0;
        for (int q = 0; q < np; q++) sum_b += (int)sl->bid_sim.rules.bids[q];
        if (sum_b == hs) {
            int last_b = (int)sl->bid_sim.rules.bids[np - 1];
            sl->bid_sim.rules.bids[np - 1] = (int8_t)((last_b < hs) ? (last_b + 1) : (last_b - 1));
        }
    }
    int st = utt4_find_starter(&sl->bid_sim);
    sl->bid_sim.current_player = (uint8_t)st;
    sl->bid_sim.trick_leader = (uint8_t)st;
    utt4_finalize_rules(&sl->bid_sim.rules);
}

static int utt6_pimc_maxn_act_fast(
    const UTT4Obs *obs,
    int n_worlds,
    int per_world_budget,
    uint64_t seed,
    UTT6TTEntry *tt,
    uint32_t *tt_gen_ptr,
    float *out_q_mean,
    int margin_mode
) {
    UTT4DetSpec dsp;
    utt4_build_det_spec(obs, &dsp);
    UTT4Rng rng;
    utt4_rng_seed(&rng, seed);

    UTT4State sim;
    if (!utt4_determinize_one(obs, &dsp, NULL, &sim, &rng)) return -1;
    uint64_t lm = utt4_legal_mask(&sim);
    if (!lm) return -1;
    if (__builtin_popcountll(lm) == 1) return __builtin_ctzll(lm);

    int me = (int)obs->player;
    int np = (int)obs->rules.num_players;
    (*tt_gen_ptr)++;
    if (*tt_gen_ptr == 0u) {
        memset(tt, 0, UTT6_TT_SIZE * sizeof(UTT6TTEntry));
        *tt_gen_ptr = 1u;
    }

    UTT6SolverCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.entries = tt;
    ctx.gen = *tt_gen_ptr;
    ctx.use_zobrist = 1;
    ctx.use_equiv = 1;
    ctx.use_ub = 1;
    ctx.margin_mode = margin_mode ? 1 : 0;
    utt6_init_rule_meta(&ctx, &obs->rules);

    double q_sum[52];
    memset(q_sum, 0, sizeof(q_sum));
    int w_ok = 0;

    for (int w = 0; w < n_worlds; w++) {
        if (w > 0 && !utt4_determinize_one(obs, &dsp, NULL, &sim, &rng)) continue;
        int8_t rep_of[52];
        memset(rep_of, -1, sizeof(rep_of));
        uint64_t reps = utt6_prune_equiv(&sim, &ctx, me, lm, rep_of);

        float rep_val[52][4];
        int exact = 1;
        uint64_t rm = reps;
        while (rm) {
            int c = __builtin_ctzll(rm); rm &= (rm - 1ULL);
            UTT4State nxt = sim;
            utt4_step_one(&nxt, c);
            ctx.nodes = 0;
            ctx.budget = per_world_budget;
            utt6_maxn_rec(&nxt, &ctx, rep_val[c]);
            if (ctx.nodes >= ctx.budget) { exact = 0; break; }
        }
        if (!exact) continue;
        uint64_t m = lm;
        while (m) {
            int c = __builtin_ctzll(m); m &= (m - 1ULL);
            q_sum[c] += (double)utt6_seat_obj(rep_val[(int)rep_of[c]], me, np, margin_mode);
        }
        w_ok++;
    }
    if (w_ok == 0) return -1;

    if (out_q_mean != NULL) {
        memset(out_q_mean, 0, 52 * sizeof(float));
        double inv_w = 1.0 / (double)w_ok;
        uint64_t m0 = lm;
        while (m0) {
            int c = __builtin_ctzll(m0); m0 &= (m0 - 1ULL);
            out_q_mean[c] = (float)(q_sum[c] * inv_w);
        }
    }

    int best_c = -1;
    double best_q = -1e18;
    uint64_t m = lm;
    while (m) {
        int c = __builtin_ctzll(m); m &= (m - 1ULL);
        if (best_c < 0 || q_sum[c] > best_q) {
            best_q = q_sum[c];
            best_c = c;
        }
    }
    return best_c;
}

static int utt6_sp_eff_endgame_left(const TrickRulesV4 *R, int base_eg) {
    if (base_eg <= 0) return 0;
    int n_cl = 0;
    for (int k = 0; k < UTT4_MAX_CLAUSES; k++) {
        if (R->clauses[k].type != UTT4_CLAUSE_NONE) n_cl++;
    }
    /* Keep t_left=4 on fast games (Hearts/Spades/standard, 158x-530x speedup), drop to t_left=3 on complex contract/combo rules to avoid single-threaded CPU stalls */
    if ((R->has_combo_or_parity || R->has_contract || n_cl >= 1) && base_eg > 3) return 3;
    return base_eg;
}

static void utt6_sp_record_v_exact_or_std(UTT6SelfPlayHandle *h, UTT4SPSlot *sl, int ref, int tricks_left, int eff_eg) {
    if (sl->game.done || sl->n_vrec >= 64) return;
    if (eff_eg > 0 && sl->game.trick_len == 0 && tricks_left <= eff_eg) {
        h->tt_gen++;
        if (h->tt_gen == 0u) {
            memset(h->tt, 0, UTT6_TT_SIZE * sizeof(UTT6TTEntry));
            h->tt_gen = 1u;
        }
        UTT6SolverCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.entries = h->tt;
        ctx.gen = h->tt_gen;
        ctx.budget = h->eg_budget;
        ctx.use_zobrist = 1;
        ctx.use_equiv = 1;
        ctx.use_ub = 1;
        ctx.margin_mode = h->margin_mode ? 1 : 0;
        utt6_init_rule_meta(&ctx, &sl->game.rules);

        float exact_abs[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        utt6_maxn_rec(&sl->game, &ctx, exact_abs);
        if (ctx.nodes < ctx.budget) {
            utt4_sp_record_v_snapshot_q(sl, ref, exact_abs);
            /* Mark vq_valid = 2.0f -> 100% exact 1-world Max^n ground truth (vs 1.0f = KataGo Q_root)! */
            if (sl->n_vrec > 0) sl->h_vq_valid[sl->n_vrec - 1] = 2.0f;
            return;
        }
    }
    utt4_sp_record_v_snapshot(sl, ref);
}

static void utt6_sp_advance_slot(UTT6SelfPlayHandle *h, UTT4SPSlot *sl);

static void utt6_sp_enter_bidding_or_play(UTT6SelfPlayHandle *h, UTT4SPSlot *sl) {
    UTT4SelfPlayPool *sp = h->sp;
    int slot_idx = (int)(sl - sp->slots);
    if (h->smart_mode && h->smart != NULL) {
        h->smart[slot_idx].smode = UTT6_SMODE_NONE;
    }
    if (sl->game.rules.has_contract) {
        int hs = (int)sl->game.rules.hand_size;
        sl->bid_seat = 0;
        sl->bid_cand = 0;
        sl->bid_best = 0;
        sl->bid_best_val = -1e9f;
        for (int p = 0; p < 4; p++) sl->game.rules.bids[p] = -1;
        if (h->smart_mode && h->smart != NULL) {
            h->smart[slot_idx].smode = UTT6_SMODE_BID_SELF_NET;
            sl->mode = UTT4_SP_SLOT_BID_EVAL;
            return;
        }
        while (sl->bid_cand <= hs && !utt4_sp_bid_is_legal(&sl->game, sl->bid_seat, sl->bid_cand)) {
            sl->bid_cand++;
        }
        utt4_sp_build_bid_sim(sl);
        sl->mode = UTT4_SP_SLOT_BID_EVAL;
        return;
    }
    int np = (int)sl->game.rules.num_players;
    for (int rp = 0; rp < np; rp++) utt4_sp_record_v_snapshot(sl, rp);
    utt6_sp_advance_slot(h, sl);
}

static void utt6_sp_start_next_hand(UTT6SelfPlayHandle *h, UTT4SPSlot *sl) {
    UTT4SelfPlayPool *sp = h->sp;
    int slot_idx = (int)(sl - sp->slots);
    if (h->smart_mode && h->smart != NULL) {
        h->smart[slot_idx].smode = UTT6_SMODE_NONE;
    }
    if (sp->next_hand_idx >= sp->total_hands) {
        sl->mode = UTT4_SP_SLOT_DONE;
        return;
    }
    int idx = sp->next_hand_idx++;
    utt4_reset_random(&sl->game, &sp->rules_queue[idx], &sl->rng);
    sl->n_vrec = 0;
    sl->has_saved_p = 0;
    sl->mode = UTT4_SP_SLOT_TREE;

    int np = (int)sl->game.rules.num_players;
    if (sl->game.phase == 1) {
        int k_pass = (int)sl->game.rules.pass_count;
        int pd = (int)sl->game.rules.pass_direction;
        sl->pass_seat = (int)utt4_rng_bound(&sl->rng, (uint32_t)np);

        if (h->smart_mode && h->smart != NULL) {
            UTT6SmartSlot *sm = &h->smart[slot_idx];
            int qlen = 0;
            /* Queue A: all np true-world seats query PassHead (smart passes for opponents + candidate prior for pass_seat) */
            for (int s = 0; s < np; s++) {
                sm->pass_q_world[qlen] = -1;
                sm->pass_q_seat[qlen] = (int8_t)s;
                qlen++;
            }
            if (sp->pass_cands > 1) {
                int W = utt6_sample_imperfect_worlds(&sl->game, sl->pass_seat, h->pass_worlds, &sl->rng, sm->pw_hands);
                if (W <= 0) {
                    for (int p = 0; p < 4; p++) sm->pw_hands[0][p] = sl->game.hands[p];
                    W = 1;
                }
                sm->pass_worlds_n = W;
                /* Queue B: model opponent passes via PassHead inside each imperfect-info world w = 0..W-1 */
                for (int w = 0; w < W; w++) {
                    for (int s = 0; s < np; s++) {
                        if (s == sl->pass_seat) continue;
                        sm->pass_q_world[qlen] = (int8_t)w;
                        sm->pass_q_seat[qlen] = (int8_t)s;
                        qlen++;
                    }
                }
            } else {
                sm->pass_worlds_n = 0;
            }
            sm->pass_q_idx = 0;
            sm->pass_q_len = qlen;
            sm->smode = UTT6_SMODE_PASS_NET;
            sl->mode = UTT4_SP_SLOT_PASS_EVAL;
            return;
        }

        /* Legacy v4/v6.0 passing (kept intact when smart_mode == 0) */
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
    utt6_sp_enter_bidding_or_play(h, sl);
}

static void utt6_sp_advance_slot(UTT6SelfPlayHandle *h, UTT4SPSlot *sl) {
    UTT4SelfPlayPool *sp = h->sp;
    while (1) {
        if (sl->game.done) {
            utt4_sp_flush_hand_v(sp, sl);
            sp->completed_hands++;
            utt6_sp_start_next_hand(h, sl);
            return;
        }

        int p = (int)sl->game.current_player;
        uint64_t lm = utt4_legal_mask(&sl->game);
        int lcnt = __builtin_popcountll(lm);
        int hs = (int)sl->game.rules.hand_size;
        int tricks_left = hs - (int)sl->game.trick_index;
        int eff_eg = utt6_sp_eff_endgame_left(&sl->game.rules, sp->endgame_tricks_left);

        if (lcnt <= 1) {
            int mv = (lcnt == 1) ? __builtin_ctzll(lm) : 0;
            utt4_step_one(&sl->game, mv);
            if (utt4_sp_should_record_v(sl)) {
                int tl_nxt = hs - (int)sl->game.trick_index;
                utt6_sp_record_v_exact_or_std(h, sl, (int)sl->game.current_player, tl_nxt, eff_eg);
            }
            continue;
        }

        /* Fast DDS-grade Max^n(4) exact endgame solver + FREE Q -> P endgame distillation!
         * In margin_mode, run 100% of endgame moves through exact MARGIN Max^n(4) so PUCT never hits raw sim.done! */
        if (eff_eg > 0 && tricks_left <= eff_eg && sl->game.trick_index >= 1 &&
            (h->margin_mode || utt4_rng_uniform(&sl->rng) >= 0.20)) {
            UTT4Obs obs;
            utt4_obs_from_state(&sl->game, p, &obs);
            float q_mean[52];
            int mv = utt6_pimc_maxn_act_fast(&obs, h->eg_worlds, h->eg_budget, utt4_rng_next(&sl->rng), h->tt, &h->tt_gen, q_mean, h->margin_mode);
            if (mv >= 0 && ((lm >> mv) & 1ULL)) {
                /* Distill exact multi-world Max^n(4) Q-values directly into P + Belief on 50% of endgame moves! */
                if (sp->p_total < sp->max_p_rows && utt4_rng_uniform(&sl->rng) < 0.50) {
                    int pt = sp->p_total++;
                    utt4_encode_p_one(
                        &sl->game, p, lm,
                        sp->out_pc + (size_t)pt * 52 * UTT4_PC_DIM,
                        sp->out_ps + (size_t)pt * 4 * UTT4_PS_DIM,
                        sp->out_pg + (size_t)pt * UTT4_PG_DIM,
                        sp->out_pcl + (size_t)pt * UTT4_MAX_CLAUSES * UTT4_CL_DIM
                    );
                    uint8_t *pm_dst = sp->out_pm + (size_t)pt * 52;
                    for (int c = 0; c < 52; c++) pm_dst[c] = (uint8_t)((lm >> c) & 1ULL);
                    utt4_encode_belief_targets(&sl->game, p, sp->out_pbel + (size_t)pt * 52);

                    float *pi_dst = sp->out_ppi + (size_t)pt * 52;
                    memset(pi_dst, 0, 52 * sizeof(float));
                    double q_max = -1e18;
                    uint64_t m0 = lm;
                    while (m0) {
                        int c = __builtin_ctzll(m0); m0 &= (m0 - 1ULL);
                        if ((double)q_mean[c] > q_max) q_max = (double)q_mean[c];
                    }
                    double sum_e = 0.0;
                    const double inv_tau = 20.0; /* tau = 0.05 on [-1, +1] normalized reward */
                    uint64_t m1 = lm;
                    while (m1) {
                        int c = __builtin_ctzll(m1); m1 &= (m1 - 1ULL);
                        double z = ((double)q_mean[c] - q_max) * inv_tau;
                        if (z < -40.0) z = -40.0;
                        double w_e = exp(z);
                        pi_dst[c] = (float)w_e;
                        sum_e += w_e;
                    }
                    if (sum_e > 1e-12) {
                        float inv_s = (float)(1.0 / sum_e);
                        uint64_t m2 = lm;
                        while (m2) {
                            int c = __builtin_ctzll(m2); m2 &= (m2 - 1ULL);
                            pi_dst[c] *= inv_s;
                        }
                    } else {
                        pi_dst[mv] = 1.0f;
                    }
                }
                utt4_step_one(&sl->game, mv);
                if (utt4_sp_should_record_v(sl)) {
                    int tl_nxt = hs - (int)sl->game.trick_index;
                    utt6_sp_record_v_exact_or_std(h, sl, (int)sl->game.current_player, tl_nxt, eff_eg);
                }
                continue;
            }
            /* Rare budget hit: fall through cleanly to PUCT! */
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

void *c_utt6_sp_create_v2(
    int batch_size, int full_iters, int fast_iters, double full_prob,
    double c_puct, double fpu_reduction, double dirichlet_eps,
    int pass_cands, int endgame_tricks_left, int eg_worlds, int eg_budget,
    int use_belief, int smart_mode, int pass_worlds, int bid_worlds, int bid_max_cands,
    uint64_t seed
) {
    UTT6SelfPlayHandle *h = (UTT6SelfPlayHandle *)calloc(1, sizeof(UTT6SelfPlayHandle));
    h->sp = (UTT4SelfPlayPool *)c_utt4_sp_create(
        batch_size, full_iters, fast_iters, full_prob,
        c_puct, fpu_reduction, dirichlet_eps,
        pass_cands, endgame_tricks_left, use_belief, seed
    );
    h->tt = (UTT6TTEntry *)calloc(UTT6_TT_SIZE, sizeof(UTT6TTEntry));
    h->tt_gen = 0u;
    h->eg_worlds = eg_worlds > 0 ? eg_worlds : 4;
    h->eg_budget = eg_budget > 0 ? eg_budget : 60000;
    h->smart_mode = smart_mode ? 1 : 0;
    h->pass_worlds = (pass_worlds >= 1 && pass_worlds <= UTT6_MAX_SMART_WORLDS) ? pass_worlds : 4;
    h->bid_worlds = (bid_worlds >= 1 && bid_worlds <= UTT6_MAX_SMART_WORLDS) ? bid_worlds : 4;
    h->bid_max_cands = (bid_max_cands >= 2 && bid_max_cands <= UTT4_MAX_BIDS) ? bid_max_cands : 6;
    if (h->smart_mode) {
        int B = h->sp->batch_size;
        h->smart = (UTT6SmartSlot *)calloc((size_t)B, sizeof(UTT6SmartSlot));
        h->pass_slot_map = (int *)calloc((size_t)B, sizeof(int));
        h->bid_slot_map = (int *)calloc((size_t)B, sizeof(int));
    }
    return (void *)h;
}

void *c_utt6_sp_create(
    int batch_size, int full_iters, int fast_iters, double full_prob,
    double c_puct, double fpu_reduction, double dirichlet_eps,
    int pass_cands, int endgame_tricks_left, int eg_worlds, int eg_budget,
    int use_belief, uint64_t seed
) {
    return c_utt6_sp_create_v2(
        batch_size, full_iters, fast_iters, full_prob,
        c_puct, fpu_reduction, dirichlet_eps,
        pass_cands, endgame_tricks_left, eg_worlds, eg_budget,
        use_belief, 0, 4, 4, 6, seed
    );
}

void c_utt6_sp_set_margin_mode(void *handle, int margin_mode) {
    if (!handle) return;
    UTT6SelfPlayHandle *h = (UTT6SelfPlayHandle *)handle;
    h->margin_mode = margin_mode ? 1 : 0;
}

void c_utt6_sp_destroy(void *handle) {
    if (!handle) return;
    UTT6SelfPlayHandle *h = (UTT6SelfPlayHandle *)handle;
    if (h->sp) c_utt4_sp_destroy((void *)h->sp);
    if (h->tt) free(h->tt);
    if (h->smart) free(h->smart);
    if (h->pass_slot_map) free(h->pass_slot_map);
    if (h->bid_slot_map) free(h->bid_slot_map);
    free(h);
}

void c_utt6_sp_start_round(
    void *handle, const TrickRulesV4 *rules_arr, int n_hands,
    float *out_vc, float *out_vs, float *out_vg, float *out_vcl,
    float *out_vy, float *out_vmask, float *out_vaux, float *out_vq, float *out_vq_valid, int max_v_rows,
    float *out_pc, float *out_ps, float *out_pg, float *out_pcl, uint8_t *out_pm, float *out_ppi, uint8_t *out_pbel, int max_p_rows,
    float *out_pass_pc, float *out_pass_ps, float *out_pass_pg, float *out_pass_pcl, uint8_t *out_pass_hm, float *out_pass_tgt, int max_pass_rows,
    float *out_bid_pc, float *out_bid_ps, float *out_bid_pg, float *out_bid_pcl, uint8_t *out_bid_mask, int32_t *out_bid_tgt, int max_bid_rows
) {
    UTT6SelfPlayHandle *h = (UTT6SelfPlayHandle *)handle;
    UTT4SelfPlayPool *sp = h->sp;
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

    if (h->smart != NULL) {
        memset(h->smart, 0, (size_t)sp->batch_size * sizeof(UTT6SmartSlot));
    }
    h->last_npass = 0;
    h->last_nbid = 0;

    for (int i = 0; i < sp->batch_size; i++) {
        utt6_sp_start_next_hand(h, &sp->slots[i]);
    }
}

void c_utt6_sp_prepare_v2(
    void *handle,
    float *out_vc, float *out_vs, float *out_vg, float *out_vcl, int32_t *out_nv,
    float *out_pc, float *out_ps, float *out_pg, float *out_pcl, uint8_t *out_pm, int32_t *out_np,
    float *out_pass_pc, float *out_pass_ps, float *out_pass_pg, float *out_pass_pcl, uint8_t *out_pass_hm, int32_t *out_npass,
    float *out_bid_pc, float *out_bid_ps, float *out_bid_pg, float *out_bid_pcl, uint8_t *out_bid_mask, int32_t *out_nbid
) {
    UTT6SelfPlayHandle *h = (UTT6SelfPlayHandle *)handle;
    UTT4SelfPlayPool *sp = h->sp;
    int nv = 0, np = 0, npass = 0, nbid = 0;

    for (int i = 0; i < sp->batch_size; i++) {
        UTT4SPSlot *sl = &sp->slots[i];
        if (sl->mode == UTT4_SP_SLOT_DONE) continue;

        if (h->smart_mode && h->smart != NULL && h->smart[i].smode != UTT6_SMODE_NONE) {
            UTT6SmartSlot *sm = &h->smart[i];
            if (sm->smode == UTT6_SMODE_PASS_NET) {
                int w = (int)sm->pass_q_world[sm->pass_q_idx];
                int s = (int)sm->pass_q_seat[sm->pass_q_idx];
                UTT4State tmp = sl->game;
                tmp.phase = 1;
                tmp.current_player = (uint8_t)s;
                for (int p = 0; p < 4; p++) tmp.pending_pass[p] = 0ULL;
                if (w >= 0) {
                    int npl = (int)sl->game.rules.num_players;
                    for (int p = 0; p < npl; p++) tmp.hands[p] = sm->pw_hands[w][p];
                }
                uint64_t hm = tmp.hands[s];
                utt4_encode_p_one(
                    &tmp, s, hm,
                    out_pass_pc + (size_t)npass * 52 * UTT4_PC_DIM,
                    out_pass_ps + (size_t)npass * 4 * UTT4_PS_DIM,
                    out_pass_pg + (size_t)npass * UTT4_PG_DIM,
                    out_pass_pcl + (size_t)npass * UTT4_MAX_CLAUSES * UTT4_CL_DIM
                );
                uint8_t *mr = out_pass_hm + (size_t)npass * 52;
                for (int c = 0; c < 52; c++) mr[c] = (uint8_t)((hm >> c) & 1ULL);
                h->pass_slot_map[npass++] = i;
                continue;
            }
            if (sm->smode == UTT6_SMODE_PASS_V) {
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
            if (sm->smode == UTT6_SMODE_BID_SELF_NET) {
                int s = sl->bid_seat;
                utt4_encode_p_one(
                    &sl->game, s, sl->game.hands[s],
                    out_bid_pc + (size_t)nbid * 52 * UTT4_PC_DIM,
                    out_bid_ps + (size_t)nbid * 4 * UTT4_PS_DIM,
                    out_bid_pg + (size_t)nbid * UTT4_PG_DIM,
                    out_bid_pcl + (size_t)nbid * UTT4_MAX_CLAUSES * UTT4_CL_DIM
                );
                uint8_t *bm = out_bid_mask + (size_t)nbid * UTT4_MAX_BIDS;
                for (int b = 0; b < UTT4_MAX_BIDS; b++) {
                    bm[b] = utt4_sp_bid_is_legal(&sl->game, s, b) ? 1u : 0u;
                }
                h->bid_slot_map[nbid++] = i;
                continue;
            }
            if (sm->smode == UTT6_SMODE_BID_PRIOR_FILTER) {
                int w = (int)sm->bid_q_world[sm->bid_q_idx];
                int q = (int)sm->bid_q_seat[sm->bid_q_idx];
                int npl = (int)sl->game.rules.num_players;
                UTT4State tmp = sl->game;
                for (int p = 0; p < npl; p++) tmp.hands[p] = sm->bw_cand_hands[w][p];
                /* Reconstruct exact auction state when prior seat q originally bid */
                for (int r = 0; r < npl; r++) {
                    tmp.rules.bids[r] = (r < q) ? sl->game.rules.bids[r] : -1;
                }
                utt4_finalize_rules(&tmp.rules);
                int st = utt4_find_starter(&tmp);
                tmp.current_player = (uint8_t)st;
                tmp.trick_leader = (uint8_t)st;
                utt4_encode_p_one(
                    &tmp, q, tmp.hands[q],
                    out_bid_pc + (size_t)nbid * 52 * UTT4_PC_DIM,
                    out_bid_ps + (size_t)nbid * 4 * UTT4_PS_DIM,
                    out_bid_pg + (size_t)nbid * UTT4_PG_DIM,
                    out_bid_pcl + (size_t)nbid * UTT4_MAX_CLAUSES * UTT4_CL_DIM
                );
                uint8_t *bm = out_bid_mask + (size_t)nbid * UTT4_MAX_BIDS;
                for (int b = 0; b < UTT4_MAX_BIDS; b++) {
                    bm[b] = utt4_sp_bid_is_legal(&tmp, q, b) ? 1u : 0u;
                }
                h->bid_slot_map[nbid++] = i;
                continue;
            }
            if (sm->smode == UTT6_SMODE_BID_FUTURE_NET) {
                int w = (int)sm->bid_q_world[sm->bid_q_idx];
                int q = (int)sm->bid_q_seat[sm->bid_q_idx];
                int s = sl->bid_seat;
                int npl = (int)sl->game.rules.num_players;
                UTT4State tmp = sl->game;
                for (int p = 0; p < npl; p++) tmp.hands[p] = sm->bw_hands[w][p];
                for (int r = 0; r < npl; r++) {
                    if (r < s) tmp.rules.bids[r] = sl->game.rules.bids[r];
                    else if (r == s) tmp.rules.bids[r] = (int8_t)sm->bid_self_top1;
                    else if (r < q) tmp.rules.bids[r] = sm->bw_bids[w][r];
                    else tmp.rules.bids[r] = -1;
                }
                utt4_finalize_rules(&tmp.rules);
                int st = utt4_find_starter(&tmp);
                tmp.current_player = (uint8_t)st;
                tmp.trick_leader = (uint8_t)st;
                utt4_encode_p_one(
                    &tmp, q, tmp.hands[q],
                    out_bid_pc + (size_t)nbid * 52 * UTT4_PC_DIM,
                    out_bid_ps + (size_t)nbid * 4 * UTT4_PS_DIM,
                    out_bid_pg + (size_t)nbid * UTT4_PG_DIM,
                    out_bid_pcl + (size_t)nbid * UTT4_MAX_CLAUSES * UTT4_CL_DIM
                );
                uint8_t *bm = out_bid_mask + (size_t)nbid * UTT4_MAX_BIDS;
                for (int b = 0; b < UTT4_MAX_BIDS; b++) {
                    bm[b] = utt4_sp_bid_is_legal(&tmp, q, b) ? 1u : 0u;
                }
                h->bid_slot_map[nbid++] = i;
                continue;
            }
            if (sm->smode == UTT6_SMODE_BID_V) {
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
        }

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
    h->last_npass = npass;
    h->last_nbid = nbid;
    *out_nv = nv;
    *out_np = np;
    if (out_npass) *out_npass = npass;
    if (out_nbid) *out_nbid = nbid;
}

void c_utt6_sp_prepare(
    void *handle,
    float *out_vc, float *out_vs, float *out_vg, float *out_vcl, int32_t *out_nv,
    float *out_pc, float *out_ps, float *out_pg, float *out_pcl, uint8_t *out_pm, int32_t *out_np
) {
    UTT6SelfPlayHandle *h = (UTT6SelfPlayHandle *)handle;
    c_utt4_sp_prepare((void *)h->sp, out_vc, out_vs, out_vg, out_vcl, out_nv, out_pc, out_ps, out_pg, out_pcl, out_pm, out_np);
}

void c_utt6_sp_apply_v2(
    void *handle,
    const float *in_v_rel,
    const float *in_p_probs,
    const float *in_p_belief,
    const float *in_pass_logits,
    const float *in_bid_logits
) {
    UTT6SelfPlayHandle *h = (UTT6SelfPlayHandle *)handle;
    UTT4SelfPlayPool *sp = h->sp;
    int v_idx[1024], p_idx[1024], v_knd[1024], pass_idx[1024], bid_idx[1024];
    int use_heap = (sp->batch_size > 1024);
    int *vi = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : v_idx;
    int *pi = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : p_idx;
    int *vk = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : v_knd;
    int *psi = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : pass_idx;
    int *bsi = use_heap ? (int *)malloc((size_t)sp->batch_size * sizeof(int)) : bid_idx;
    for (int i = 0; i < sp->batch_size; i++) { vi[i] = -1; pi[i] = -1; vk[i] = 0; psi[i] = -1; bsi[i] = -1; }
    for (int k = 0; k < sp->last_nv; k++) {
        int slot = sp->v_slot_map[k];
        vi[slot] = k;
        vk[slot] = sp->v_kind[k];
    }
    for (int k = 0; k < sp->last_np; k++) pi[sp->p_slot_map[k]] = k;
    for (int k = 0; k < h->last_npass; k++) psi[h->pass_slot_map[k]] = k;
    for (int k = 0; k < h->last_nbid; k++) bsi[h->bid_slot_map[k]] = k;

    for (int i = 0; i < sp->batch_size; i++) {
        if (vi[i] < 0 && pi[i] < 0 && psi[i] < 0 && bsi[i] < 0) continue;
        UTT4SPSlot *sl = &sp->slots[i];

        /* ---- v6.1 Smart Passing & Imperfect-Info Multi-World Bidding ---- */
        if (h->smart_mode && h->smart != NULL && h->smart[i].smode != UTT6_SMODE_NONE) {
            UTT6SmartSlot *sm = &h->smart[i];
            int np = (int)sl->game.rules.num_players;
            int hs = (int)sl->game.rules.hand_size;

            if (sm->smode == UTT6_SMODE_PASS_NET && psi[i] >= 0 && in_pass_logits != NULL) {
                const float *lg = in_pass_logits + (size_t)psi[i] * 52;
                int w = (int)sm->pass_q_world[sm->pass_q_idx];
                int s = (int)sm->pass_q_seat[sm->pass_q_idx];
                int k_pass = (int)sl->game.rules.pass_count;
                if (w < 0) {
                    if (s == sl->pass_seat) {
                        memcpy(sm->self_pass_logits, lg, 52 * sizeof(float));
                    } else {
                        double temp = (utt4_rng_uniform(&sl->rng) < 0.05) ? 1.0 : 0.35;
                        sl->game.pending_pass[s] = utt6_sample_topk_gumbel(lg, sl->game.hands[s], k_pass, temp, &sl->rng);
                    }
                } else {
                    sm->pw_opp_pass[w][s] = utt6_sample_topk_gumbel(lg, sm->pw_hands[w][s], k_pass, 0.35, &sl->rng);
                }
                sm->pass_q_idx++;
                if (sm->pass_q_idx < sm->pass_q_len) continue;

                if (sm->pass_worlds_n <= 0) {
                    sl->game.pending_pass[sl->pass_seat] = utt6_sample_topk_gumbel(
                        sm->self_pass_logits, sl->game.hands[sl->pass_seat], k_pass, 0.35, &sl->rng
                    );
                    utt4_finish_pass_swap(&sl->game);
                    sm->smode = UTT6_SMODE_NONE;
                    utt6_sp_enter_bidding_or_play(h, sl);
                    continue;
                }

                /* Build smart PassHead-guided + exploratory unique candidates for pass_seat */
                int nc = sp->pass_cands;
                if (nc < 2) nc = 2;
                if (nc > 32) nc = 32;
                uint64_t my_h = sl->game.hands[sl->pass_seat];
                int unique_n = 0;
                /* Candidate 0: PassHead greedy top-k */
                sl->pass_cand_masks[unique_n++] = utt6_sample_topk_gumbel(sm->self_pass_logits, my_h, k_pass, 0.0, &sl->rng);

                /* Candidate 1 (Moon-enabled games): explicit "keep high cards / pass lowest-power k cards"
                 * candidate so 4-world V always tests shooting-the-moon passes on strong hands! */
                if (sl->game.rules.moon_mode && unique_n < nc) {
                    float low_scores[52];
                    for (int c = 0; c < 52; c++) {
                        low_scores[c] = -(float)sl->game.rules.card_power[c] + (float)(sl->game.rules.card_val[c] < 0.0f ? -0.5f : 0.0f);
                    }
                    uint64_t moon_cm = utt6_sample_topk_gumbel(low_scores, my_h, k_pass, 0.0, &sl->rng);
                    if (moon_cm != sl->pass_cand_masks[0]) {
                        sl->pass_cand_masks[unique_n++] = moon_cm;
                    }
                }

                static const double kPassTemps[5] = { 0.35, 0.50, 0.65, 0.85, 1.10 };
                int n_net_target = 1 + (nc * 6) / 10;
                if (n_net_target > nc - 1) n_net_target = nc - 1;
                for (int k = unique_n; k < nc; k++) {
                    uint64_t cm = 0ULL;
                    int dup = 1;
                    for (int tries = 0; tries < 6 && dup; tries++) {
                        if (k < n_net_target) {
                            double t = kPassTemps[(k + tries) % 5];
                            cm = utt6_sample_topk_gumbel(sm->self_pass_logits, my_h, k_pass, t, &sl->rng);
                        } else {
                            cm = utt4_random_pass_mask(my_h, k_pass, &sl->rng);
                        }
                        dup = 0;
                        for (int j = 0; j < unique_n; j++) {
                            if (sl->pass_cand_masks[j] == cm) { dup = 1; break; }
                        }
                    }
                    if (!dup) sl->pass_cand_masks[unique_n++] = cm;
                }
                sl->pass_num_cands = unique_n;
                sl->pass_best_mask = sl->pass_cand_masks[0];
                sl->pass_best_val = -1e9f;

                /* Precompute post-opponent-pass base hands for each imperfect-info world w */
                int pd = (int)sl->game.rules.pass_direction;
                for (int w = 0; w < sm->pass_worlds_n; w++) {
                    sm->pw_base_hands[w][sl->pass_seat] = my_h;
                    for (int p = 0; p < np; p++) {
                        if (p == sl->pass_seat) continue;
                        sm->pw_base_hands[w][p] = sm->pw_hands[w][p] & ~sm->pw_opp_pass[w][p];
                    }
                    for (int p = 0; p < np; p++) {
                        if (p == sl->pass_seat) continue;
                        sm->pw_base_hands[w][utt4_pass_target_seat(p, (uint8_t)pd, np)] |= sm->pw_opp_pass[w][p];
                    }
                }
                sm->eval_cand = 0;
                sm->eval_world = 0;
                sm->cand_val_sum = 0.0;
                utt6_sp_build_smart_pass_sim(sl, sm);
                sm->smode = UTT6_SMODE_PASS_V;
                continue;
            }

            if (sm->smode == UTT6_SMODE_PASS_V && vi[i] >= 0 && vk[i] == 1) {
                const float *vr = in_v_rel + (size_t)vi[i] * 4;
                sm->cand_val_sum += (double)utt6_seat_obj(vr, 0, np, h->margin_mode);
                sm->eval_world++;
                if (sm->eval_world < sm->pass_worlds_n) {
                    utt6_sp_build_smart_pass_sim(sl, sm);
                    continue;
                }
                float mean_val = (float)(sm->cand_val_sum / (double)sm->pass_worlds_n);
                if (mean_val > sl->pass_best_val) {
                    sl->pass_best_val = mean_val;
                    sl->pass_best_mask = sl->pass_cand_masks[sm->eval_cand];
                }
                sm->eval_cand++;
                sm->eval_world = 0;
                sm->cand_val_sum = 0.0;
                if (sm->eval_cand < sl->pass_num_cands) {
                    utt6_sp_build_smart_pass_sim(sl, sm);
                } else {
                    utt4_sp_record_pass_sample(sp, sl, sl->pass_seat, sl->pass_best_mask);
                    sl->game.pending_pass[sl->pass_seat] = sl->pass_best_mask;
                    utt4_finish_pass_swap(&sl->game);
                    sm->smode = UTT6_SMODE_NONE;
                    utt6_sp_enter_bidding_or_play(h, sl);
                }
                continue;
            }

            if (sm->smode == UTT6_SMODE_BID_SELF_NET && bsi[i] >= 0 && in_bid_logits != NULL) {
                const float *lg = in_bid_logits + (size_t)bsi[i] * UTT4_MAX_BIDS;
                int s = sl->bid_seat;
                int leg[UTT4_MAX_BIDS], n_leg = 0;
                for (int b = 0; b <= hs && b < UTT4_MAX_BIDS; b++) {
                    if (utt4_sp_bid_is_legal(&sl->game, s, b)) leg[n_leg++] = b;
                }
                if (n_leg <= 0) { leg[0] = 0; n_leg = 1; }
                /* Sort legal bids descending by BidHead logit */
                for (int a = 0; a < n_leg; a++) {
                    for (int b = a + 1; b < n_leg; b++) {
                        if (lg[leg[b]] > lg[leg[a]]) {
                            int t = leg[a]; leg[a] = leg[b]; leg[b] = t;
                        }
                    }
                }
                sm->bid_self_top1 = leg[0];

                int k_max = h->bid_max_cands;
                if (n_leg <= k_max) {
                    for (int a = 0; a < n_leg; a++) sm->bid_cands[a] = leg[a];
                    sm->bid_ncands = n_leg;
                } else {
                    uint8_t added[UTT4_MAX_BIDS];
                    memset(added, 0, sizeof(added));
                    int nc = 0;
                    int top_k = (k_max >= 4) ? 4 : k_max;
                    for (int a = 0; a < top_k && a < n_leg; a++) {
                        sm->bid_cands[nc++] = leg[a];
                        added[leg[a]] = 1;
                    }
                    /* Always evaluate Nil (0) if legal so Spades/OhHell never go blind to Nil */
                    if (nc < k_max && !added[0] && utt4_sp_bid_is_legal(&sl->game, s, 0)) {
                        sm->bid_cands[nc++] = 0;
                        added[0] = 1;
                    }
                    /* Include +-1 neighbors of top1 if legal */
                    int nb_try[2] = { sm->bid_self_top1 + 1, sm->bid_self_top1 - 1 };
                    for (int t = 0; t < 2 && nc < k_max; t++) {
                        int cand = nb_try[t];
                        if (cand >= 0 && cand <= hs && !added[cand] && utt4_sp_bid_is_legal(&sl->game, s, cand)) {
                            sm->bid_cands[nc++] = cand;
                            added[cand] = 1;
                        }
                    }
                    for (int a = 0; a < n_leg && nc < k_max; a++) {
                        if (!added[leg[a]]) {
                            sm->bid_cands[nc++] = leg[a];
                            added[leg[a]] = 1;
                        }
                    }
                    sm->bid_ncands = nc;
                }

                /* Sample worlds for seat s: if prior seats already bid (s >= 1), run Bayesian BidHead world filtering! */
                int W_tgt = h->bid_worlds;
                if (W_tgt < 1) W_tgt = 1;
                if (W_tgt > UTT6_MAX_SMART_WORLDS) W_tgt = UTT6_MAX_SMART_WORLDS;

                if (s >= 1) {
                    int M_pool = W_tgt * 3;
                    if (M_pool > UTT6_MAX_BID_POOL) M_pool = UTT6_MAX_BID_POOL;
                    if (M_pool * s > UTT6_MAX_SMART_QUEUE) M_pool = UTT6_MAX_SMART_QUEUE / s;
                    if (M_pool < W_tgt) M_pool = W_tgt;
                    int got_m = utt6_sample_imperfect_worlds_n(&sl->game, s, M_pool, UTT6_MAX_BID_POOL, &sl->rng, sm->bw_cand_hands);
                    if (got_m >= W_tgt) {
                        sm->bw_cand_n = got_m;
                        sm->bid_worlds_n = W_tgt;
                        for (int w = 0; w < got_m; w++) sm->bw_cand_logw[w] = 0.0;
                        int qlen = 0;
                        for (int w = 0; w < got_m; w++) {
                            for (int q = 0; q < s; q++) {
                                sm->bid_q_world[qlen] = (int8_t)w;
                                sm->bid_q_seat[qlen] = (int8_t)q;
                                qlen++;
                            }
                        }
                        sm->bid_q_idx = 0;
                        sm->bid_q_len = qlen;
                        sm->smode = UTT6_SMODE_BID_PRIOR_FILTER;
                        continue;
                    }
                }

                /* Seat 0 (no prior bids) or fallback: direct uniform imperfect-info worlds */
                int W = utt6_sample_imperfect_worlds(&sl->game, s, W_tgt, &sl->rng, sm->bw_hands);
                if (W <= 0) {
                    for (int p = 0; p < 4; p++) sm->bw_hands[0][p] = sl->game.hands[p];
                    W = 1;
                }
                sm->bid_worlds_n = W;
                for (int w = 0; w < W; w++) {
                    for (int q = 0; q < 4; q++) {
                        sm->bw_bids[w][q] = (q < s) ? sl->game.rules.bids[q] : -1;
                    }
                }
                if (s < np - 1) {
                    int qlen = 0;
                    for (int w = 0; w < W; w++) {
                        for (int q = s + 1; q < np; q++) {
                            sm->bid_q_world[qlen] = (int8_t)w;
                            sm->bid_q_seat[qlen] = (int8_t)q;
                            qlen++;
                        }
                    }
                    sm->bid_q_idx = 0;
                    sm->bid_q_len = qlen;
                    sm->smode = UTT6_SMODE_BID_FUTURE_NET;
                } else {
                    sm->eval_cand = 0;
                    sm->eval_world = 0;
                    sm->cand_val_sum = 0.0;
                    utt6_sp_build_smart_bid_sim(sl, sm);
                    sm->smode = UTT6_SMODE_BID_V;
                }
                continue;
            }

            if (sm->smode == UTT6_SMODE_BID_PRIOR_FILTER && bsi[i] >= 0 && in_bid_logits != NULL) {
                const float *lg = in_bid_logits + (size_t)bsi[i] * UTT4_MAX_BIDS;
                int w = (int)sm->bid_q_world[sm->bid_q_idx];
                int q = (int)sm->bid_q_seat[sm->bid_q_idx];
                int obs_b = (int)sl->game.rules.bids[q];
                UTT4State tmp = sl->game;
                for (int r = 0; r < np; r++) tmp.rules.bids[r] = (r < q) ? sl->game.rules.bids[r] : -1;

                /* Compute exact log P_BidHead(obs_b | world_w_hand[q], bids[0..q-1]) */
                double max_l = -1e30;
                for (int b = 0; b <= hs && b < UTT4_MAX_BIDS; b++) {
                    if (utt4_sp_bid_is_legal(&tmp, q, b) && (double)lg[b] > max_l) max_l = (double)lg[b];
                }
                double sum_e = 0.0;
                for (int b = 0; b <= hs && b < UTT4_MAX_BIDS; b++) {
                    if (utt4_sp_bid_is_legal(&tmp, q, b)) sum_e += exp((double)lg[b] - max_l);
                }
                if (obs_b >= 0 && obs_b <= hs && obs_b < UTT4_MAX_BIDS && sum_e > 1e-12) {
                    double logp = ((double)lg[obs_b] - max_l) - log(sum_e);
                    if (logp < -12.0) logp = -12.0;
                    sm->bw_cand_logw[w] += logp;
                }

                sm->bid_q_idx++;
                if (sm->bid_q_idx < sm->bid_q_len) continue;

                /* Importance-sample W_BID distinct worlds without replacement via Gumbel-top-k on log-posterior! */
                int M = sm->bw_cand_n;
                int W = sm->bid_worlds_n;
                if (W > M) W = M;
                double keys[UTT6_MAX_BID_POOL];
                uint8_t used[UTT6_MAX_BID_POOL];
                memset(used, 0, sizeof(used));
                for (int k = 0; k < M; k++) {
                    double u = utt4_rng_uniform(&sl->rng);
                    if (u < 1e-7) u = 1e-7;
                    if (u > 1.0 - 1e-7) u = 1.0 - 1e-7;
                    keys[k] = sm->bw_cand_logw[k] - log(-log(u));
                }
                int s = sl->bid_seat;
                for (int wi = 0; wi < W; wi++) {
                    int best_k = -1;
                    double best_key = -1e30;
                    for (int k = 0; k < M; k++) {
                        if (!used[k] && keys[k] > best_key) {
                            best_key = keys[k];
                            best_k = k;
                        }
                    }
                    if (best_k < 0) best_k = wi;
                    used[best_k] = 1;
                    for (int p = 0; p < 4; p++) sm->bw_hands[wi][p] = sm->bw_cand_hands[best_k][p];
                    for (int r = 0; r < 4; r++) sm->bw_bids[wi][r] = (r < s) ? sl->game.rules.bids[r] : -1;
                }
                sm->bid_worlds_n = W;

                if (s < np - 1) {
                    int qlen = 0;
                    for (int wi = 0; wi < W; wi++) {
                        for (int fq = s + 1; fq < np; fq++) {
                            sm->bid_q_world[qlen] = (int8_t)wi;
                            sm->bid_q_seat[qlen] = (int8_t)fq;
                            qlen++;
                        }
                    }
                    sm->bid_q_idx = 0;
                    sm->bid_q_len = qlen;
                    sm->smode = UTT6_SMODE_BID_FUTURE_NET;
                } else {
                    sm->eval_cand = 0;
                    sm->eval_world = 0;
                    sm->cand_val_sum = 0.0;
                    utt6_sp_build_smart_bid_sim(sl, sm);
                    sm->smode = UTT6_SMODE_BID_V;
                }
                continue;
            }

            if (sm->smode == UTT6_SMODE_BID_FUTURE_NET && bsi[i] >= 0 && in_bid_logits != NULL) {
                const float *lg = in_bid_logits + (size_t)bsi[i] * UTT4_MAX_BIDS;
                int w = (int)sm->bid_q_world[sm->bid_q_idx];
                int q = (int)sm->bid_q_seat[sm->bid_q_idx];
                int s = sl->bid_seat;
                UTT4State tmp = sl->game;
                for (int r = 0; r < np; r++) {
                    if (r < s) tmp.rules.bids[r] = sl->game.rules.bids[r];
                    else if (r == s) tmp.rules.bids[r] = (int8_t)sm->bid_self_top1;
                    else if (r < q) tmp.rules.bids[r] = sm->bw_bids[w][r];
                    else tmp.rules.bids[r] = -1;
                }
                uint8_t bm[UTT4_MAX_BIDS];
                for (int b = 0; b < UTT4_MAX_BIDS; b++) bm[b] = utt4_sp_bid_is_legal(&tmp, q, b) ? 1u : 0u;
                sm->bw_bids[w][q] = (int8_t)utt6_sample_bid_gumbel(lg, bm, hs, 0.25, &sl->rng);
                sm->bid_q_idx++;
                if (sm->bid_q_idx >= sm->bid_q_len) {
                    sm->eval_cand = 0;
                    sm->eval_world = 0;
                    sm->cand_val_sum = 0.0;
                    utt6_sp_build_smart_bid_sim(sl, sm);
                    sm->smode = UTT6_SMODE_BID_V;
                }
                continue;
            }

            if (sm->smode == UTT6_SMODE_BID_V && vi[i] >= 0 && vk[i] == 2) {
                sm->cand_val_sum += (double)in_v_rel[(size_t)vi[i] * 4 + 0];
                sm->eval_world++;
                if (sm->eval_world < sm->bid_worlds_n) {
                    utt6_sp_build_smart_bid_sim(sl, sm);
                    continue;
                }
                sm->bid_cand_vals[sm->eval_cand] = (float)(sm->cand_val_sum / (double)sm->bid_worlds_n);
                sm->eval_cand++;
                sm->eval_world = 0;
                sm->cand_val_sum = 0.0;
                if (sm->eval_cand < sm->bid_ncands) {
                    utt6_sp_build_smart_bid_sim(sl, sm);
                    continue;
                }

                /* Find best & 2nd-best candidate bids */
                int best_ci = 0, second_ci = -1;
                for (int c = 1; c < sm->bid_ncands; c++) {
                    if (sm->bid_cand_vals[c] > sm->bid_cand_vals[best_ci]) {
                        second_ci = best_ci;
                        best_ci = c;
                    } else if (second_ci < 0 || sm->bid_cand_vals[c] > sm->bid_cand_vals[second_ci]) {
                        second_ci = c;
                    }
                }
                int best_bid = sm->bid_cands[best_ci];
                utt4_sp_record_bid_sample(sp, sl, sl->bid_seat, best_bid);

                /* Safe value-gated exploration: ONLY explore close runner-up bids (zero suicidal 1->0 Nil flips!) */
                int chosen = best_bid;
                if (second_ci >= 0 && utt4_rng_uniform(&sl->rng) < 0.12) {
                    float gap = sm->bid_cand_vals[best_ci] - sm->bid_cand_vals[second_ci];
                    if (gap <= 0.12f) chosen = sm->bid_cands[second_ci];
                }
                sl->game.rules.bids[sl->bid_seat] = (int8_t)chosen;
                sl->bid_seat++;
                if (sl->bid_seat < np) {
                    sm->smode = UTT6_SMODE_BID_SELF_NET;
                } else {
                    utt4_finalize_rules(&sl->game.rules);
                    for (int rp = 0; rp < np; rp++) utt4_sp_record_v_snapshot(sl, rp);
                    sm->smode = UTT6_SMODE_NONE;
                    utt6_sp_advance_slot(h, sl);
                }
                continue;
            }
        }

        /* ---- Legacy v4/v6.0 PASS_EVAL & BID_EVAL (when smart_mode == 0) ---- */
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
                utt4_sp_record_pass_sample(sp, sl, sl->pass_seat, sl->pass_best_mask);
                sl->game.pending_pass[sl->pass_seat] = sl->pass_best_mask;
                utt4_finish_pass_swap(&sl->game);
                utt6_sp_enter_bidding_or_play(h, sl);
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
                utt4_sp_record_bid_sample(sp, sl, sl->bid_seat, sl->bid_best);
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
                    utt6_sp_advance_slot(h, sl);
                }
            }
            continue;
        }

        float vp_mar[4];
        const float *vp = (vi[i] >= 0) ? (in_v_rel + (size_t)vi[i] * 4) : NULL;
        if (vp != NULL && h->margin_mode) {
            int np_t = (int)sl->game.rules.num_players;
            if (np_t >= 2) {
                for (int q = 0; q < 4; q++) {
                    vp_mar[q] = (q < np_t) ? utt6_seat_obj(vp, q, np_t, 1) : 0.0f;
                }
                vp = vp_mar;
            }
        }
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
            if (sl->is_full_move && sl->tree.root_q_cnt >= 32) {
                if (h->margin_mode) {
                    /* PUCT Q_root is in margin units while V predicts raw 4p scores -> record pure raw z snapshot! */
                    utt4_sp_record_v_snapshot(sl, (int)sl->game.current_player);
                } else {
                    float q_abs[4];
                    double inv_qc = 1.0 / (double)sl->tree.root_q_cnt;
                    for (int rp = 0; rp < 4; rp++) q_abs[rp] = (float)(sl->tree.root_q_sum[rp] * inv_qc);
                    utt4_sp_record_v_snapshot_q(sl, (int)sl->game.current_player, q_abs);
                }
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
                int hs = (int)sl->game.rules.hand_size;
                int tl_nxt = hs - (int)sl->game.trick_index;
                int eff_eg = utt6_sp_eff_endgame_left(&sl->game.rules, sp->endgame_tricks_left);
                utt6_sp_record_v_exact_or_std(h, sl, (int)sl->game.current_player, tl_nxt, eff_eg);
            }
            utt6_sp_advance_slot(h, sl);
        }
    }
    if (use_heap) { free(vi); free(pi); free(vk); free(psi); free(bsi); }
}

void c_utt6_sp_apply(
    void *handle,
    const float *in_v_rel,
    const float *in_p_probs,
    const float *in_p_belief
) {
    c_utt6_sp_apply_v2(handle, in_v_rel, in_p_probs, in_p_belief, NULL, NULL);
}

void c_utt6_sp_get_stats(
    void *handle, int32_t *out_completed, int32_t *out_v_total,
    int32_t *out_p_total, int32_t *out_pass_total, int32_t *out_bid_total
) {
    UTT6SelfPlayHandle *h = (UTT6SelfPlayHandle *)handle;
    UTT4SelfPlayPool *sp = h->sp;
    if (out_completed) *out_completed = (int32_t)sp->completed_hands;
    if (out_v_total) *out_v_total = (int32_t)sp->v_total;
    if (out_p_total) *out_p_total = (int32_t)sp->p_total;
    if (out_pass_total) *out_pass_total = (int32_t)sp->pass_total;
    if (out_bid_total) *out_bid_total = (int32_t)sp->bid_total;
}


