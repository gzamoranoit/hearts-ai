/* =====================================================================
   Trick-Taking Arena: a match, from its first hand to its last
   The engine plays one hand at a time. This file knows everything longer than
   that: what changes from hand to hand, when a match ends, and who has won.
   Nothing here touches the page, so it can be tested on its own.

   A match:  { end: [condition...], all, win, tie }
     end   what brings it to a close; an empty list never ends
     all   true: every condition must hold. false: any one will do
     win   score | first (whoever met the condition) | hands | tricks
     tie   share | more (keep dealing until somebody is ahead)

   Changes:  { cards: same|down|updown, trump: same|rotate, pass: same|rotate }

   ctx:      { rules, pen, totals, log, name(seat) }
     log is one entry a hand: { n, pts, tricks, bids, moon }, all by seat.
     Scores are the engine's own, where more is always better; pen says the
     game shows them turned round, as penalty points.
   ===================================================================== */
(() => {
  "use strict";

  const FEWEST = 4;          // the smallest hand the players know how to play
  const near = (a, b) => Math.abs(a - b) < 1e-6;
  const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
  const ORDINAL = ["", "1st", "2nd", "3rd", "4th"];

  /* ---- what can end a match: [lowest, usual, highest] number ---- */
  const KINDS = {
    hands: { n: [1, 5, 99] },
    score: { n: [1, 50, 9999] },
    lead: { n: [1, 20, 9999] },
    wins: { n: [1, 3, 50] },
    tricks: { n: [1, 25, 999] },
    place: { n: [1, 3, 20] },
    bids: { n: [1, 5, 50] },
    moon: { n: [1, 1, 9] },
    drop: { n: [1, 50, 9999] },
  };
  const WINS = ["score", "first", "hands", "tricks"];

  const whole = (v, lo, dflt, hi) => (Number.isFinite(Number(v)) && v !== "" && v !== null ? Math.min(hi, Math.max(lo, Math.round(Number(v)))) : dflt);

  // Links and other people's browsers can send anything: keep only what makes sense.
  function clean(m) {
    if (!m || typeof m !== "object" || !Array.isArray(m.end)) return null;
    const end = m.end.filter((c) => c && Object.hasOwn(KINDS, c.t)).slice(0, 4).map((c) => {
      const out = { t: c.t, n: whole(c.n, ...KINDS[c.t].n) };
      if (c.t === "place") { out.place = whole(c.place, 1, 1, 4); out.who = whole(c.who, -1, -1, 3); }
      return out;
    });
    return { end, all: Boolean(m.all), win: WINS.includes(m.win) ? m.win : "score", tie: m.tie === "more" ? "more" : "share" };
  }
  const cleanVary = (v) => ({
    cards: ["down", "updown"].includes(v?.cards) ? v.cards : "same",
    trump: v?.trump === "rotate" ? "rotate" : "same",
    pass: v?.pass === "rotate" ? "rotate" : "same",
  });
  const row = (a) => [0, 1, 2, 3].map((p) => Number(a?.[p]) || 0);
  const cleanLog = (log) => log.filter((h) => h && Number(h.n) > 0).slice(-999)
    .map((h) => ({ n: Number(h.n), pts: row(h.pts), tricks: row(h.tricks), bids: h.bids ? row(h.bids) : null, moon: Number(h.moon ?? -1) }));
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

  /* ---- what changes from hand to hand ---- */
  function cardsAt(r, vary, n) {
    const top = r.hand_size, span = top - FEWEST;
    if (vary.cards === "same" || span <= 0) return top;
    if (vary.cards === "down") return top - ((n - 1) % (span + 1));
    const at = (n - 1) % (2 * span);
    return top - (at <= span ? at : 2 * span - at);
  }
  const passOrder = (np) => ({ 2: [1, 0], 3: [1, 3, 0] }[np] || [1, 3, 2, 0]);

  // The rules for one hand of the match
  function rulesFor(r, n) {
    const vary = cleanVary(r.vary), out = { ...r }, np = r.num_players;
    out.hand_size = cardsAt(r, vary, n);
    if (vary.trump === "rotate" && r.trump_indicator_card !== -2) {
      const order = [0, 1, 2, 3, -1];
      out.trump_suit = order[(order.indexOf(r.trump_suit) + n - 1) % order.length];
    }
    if (vary.pass === "rotate" && r.pass_count > 0) {
      const order = passOrder(np), from = Math.max(0, order.indexOf(r.pass_direction));
      out.pass_direction = order[(from + n - 1) % order.length];
    }
    if (!out.pass_direction) out.pass_count = 0;
    out.pass_count = Math.min(out.pass_count, out.hand_size - 1);
    if (np * out.hand_size < 52) out.forced_opening_card = -1;       // the card might not be in play
    return out;
  }

  function varyWords(r) {
    const v = cleanVary(r.vary), out = [];
    if (v.cards === "down") out.push(`One card fewer each hand, from ${r.hand_size} down to ${FEWEST}, then again`);
    if (v.cards === "updown") out.push(`From ${r.hand_size} cards down to ${FEWEST}, then back up, one a hand`);
    if (v.trump === "rotate" && r.trump_indicator_card !== -2) out.push("The trump suit moves on every hand: clubs, diamonds, spades, hearts, then none");
    if (v.pass === "rotate" && r.pass_count > 0) {
      out.push(`Passing changes every hand: ${{ 2: "swap, then keep", 3: "left, right, then keep" }[r.num_players] || "left, right, across, then keep"}`);
    }
    return out;
  }

  /* ---- who is where ---- */
  const sidesOf = (r) => (r.team_mode && r.num_players === 4 ? [[0, 2], [1, 3]] : Array.from({ length: r.num_players }, (_, p) => [p]));

  // Everything the conditions ask about, side by side
  function tally(ctx) {
    const { rules, log } = ctx, sides = sidesOf(rules);
    const exact = (rules.clauses || []).some((c) => c && c.type === 4);
    const run = sides.map(() => 0);
    const t = { sides, total: sides.map((s) => Number(ctx.totals[s[0]] || 0)), wins: sides.map(() => 0), tricks: sides.map(() => 0), bids: sides.map(() => 0), moons: sides.map(() => 0), places: [], hands: log.length };
    for (const h of log) {
      const pts = sides.map((s) => Number(h.pts[s[0]] || 0)), top = Math.max(...pts);
      const took = pts.filter((v) => near(v, top)).length;
      sides.forEach((s, i) => {
        const won = s.reduce((a, p) => a + (h.tricks[p] || 0), 0);
        run[i] += pts[i];
        t.tricks[i] += won;
        if (took === 1 && near(pts[i], top)) t.wins[i]++;        // a shared hand is nobody's
        if (h.bids && s.every((p) => h.bids[p] >= 0)) {
          const bid = s.reduce((a, p) => a + h.bids[p], 0);
          if (exact ? won === bid : bid === 0 ? won === 0 : won >= bid) t.bids[i]++;
        }
        if (s.includes(h.moon)) t.moons[i]++;
      });
      // A place counts only when it is held alone
      t.places.push(run.map((v) => (run.filter((w) => near(w, v)).length === 1 ? 1 + run.filter((w) => w > v + 1e-6).length : 0)));
    }
    return t;
  }

  // For one condition: how far along each side is, or the match as a whole
  function reach(c, ctx, t) {
    const n = c.n;
    if (c.t === "hands") return { need: n, by: null, now: t.hands };
    if (c.t === "score") return { need: n, by: t.total.map((v) => (ctx.pen ? -v : v)) };
    if (c.t === "drop") return { need: n, by: t.total.map((v) => -v) };
    if (c.t === "lead") return { need: n, by: t.total.map((v, i) => v - Math.max(...t.total.filter((_, j) => j !== i))) };
    if (c.t === "wins") return { need: n, by: t.wins };
    if (c.t === "tricks") return { need: n, by: t.tricks };
    if (c.t === "bids") return { need: n, by: t.bids };
    if (c.t === "moon") return { need: n, by: t.moons };
    const place = Math.min(c.place, t.sides.length);
    return {
      need: n,
      by: t.sides.map((s, i) => {
        if (c.who >= 0 && !s.includes(c.who)) return 0;
        let run = 0;
        for (let k = t.places.length - 1; k >= 0 && t.places[k][i] === place; k--) run++;
        return run;
      }),
    };
  }

  /* ---- is it over, and who won ---- */
  function evaluate(match, ctx) {
    const t = tally(ctx), results = match.end.map((c) => {
      const r = reach(c, ctx, t), who = r.by ? r.by.map((v, i) => (v >= r.need - 1e-6 ? i : -1)).filter((i) => i >= 0) : [];
      return { c, ...r, who, met: r.by ? who.length > 0 : r.now >= r.need };
    });
    const met = results.filter((r) => r.met);
    let over = t.hands > 0 && results.length > 0 && (match.all ? met.length === results.length : met.length > 0);

    const best = (vals) => { const top = Math.max(...vals); return vals.map((v, i) => (near(v, top) ? i : -1)).filter((i) => i >= 0); };
    let won = best(match.win === "hands" ? t.wins : match.win === "tricks" ? t.tricks : t.total);
    if (match.win === "first" && over) {
      const by = [...new Set(met.flatMap((r) => r.who))];
      if (by.length) { const top = Math.max(...by.map((i) => t.total[i])); won = by.filter((i) => near(t.total[i], top)); }
    }
    const again = over && match.tie === "more" && won.length > 1;
    if (again) over = false;
    return { over, again, winners: won.flatMap((i) => t.sides[i]), sides: won.length, met, results, t };
  }

  /* ---- in words ---- */
  const someone = (r) => (r.team_mode && r.num_players === 4 ? "a side" : "someone");
  const pts = (n, pen) => plural(n, pen ? "penalty point" : "point");
  function who(c, ctx) {
    if (c.who < 0) return someone(ctx.rules);
    return (ctx.name ? ctx.name(c.who) : `player ${c.who + 1}`).replace(/^You$/, "you");
  }
  const verb = (name, one, many) => (/^you$/.test(name) ? many : one);
  const placeName = (c, r) => { const last = sidesOf(r).length, p = Math.min(c.place, last); return p === last && last > 2 ? "last" : ORDINAL[p]; };

  // "after 5 hands", "when someone reaches 50 points"
  function phrase(c, ctx) {
    const { rules, pen } = ctx, a = someone(rules);
    switch (c.t) {
      case "hands": return `after ${plural(c.n, "hand")}`;
      case "score": return `when ${a} ${pen ? "takes" : "reaches"} ${pts(c.n, pen)}`;
      case "drop": return `when ${a} falls to −${c.n} points`;
      case "lead": return `when ${a} is ${plural(c.n, "point")} ahead`;
      case "wins": return `when ${a} wins ${plural(c.n, "hand")}`;
      case "tricks": return `when ${a} wins ${plural(c.n, "trick")} in all`;
      case "bids": return `when ${a} makes ${plural(c.n, "bid")}`;
      case "moon": return c.n === 1 ? `when ${a} shoots the moon` : `when ${a} shoots the moon ${c.n} times`;
      default: {
        const w = who(c, ctx);
        return `when ${w} ${verb(w, "holds", "hold")} ${placeName(c, rules)} place${c.n > 1 ? ` for ${c.n} hands running` : ""}`;
      }
    }
  }
  function winWords(match, pen) {
    return { first: "Whoever gets there first wins", hands: "Most hands won wins", tricks: "Most tricks wins" }[match.win] || (pen ? "Lowest score wins" : "Highest score wins");
  }
  function describe(match, ctx) {
    if (!match.end.length) return "Goes on until you stop";
    const list = match.end.map((c) => phrase(c, ctx)), glue = match.all ? "and" : "or";
    const text = list.length < 2 ? list[0] : `${list.slice(0, -1).join(", ")} ${glue} ${list.at(-1)}`;
    return `Ends ${text}`;
  }

  // Where the match stands: one line and one bar for each condition
  function progress(match, ctx) {
    const res = evaluate(match, ctx), { t } = res;
    const name = (i) => (t.sides[i].length > 1 ? (ctx.name ? ctx.name(t.sides[i][0], true) : `Side ${i + 1}`) : ctx.name ? ctx.name(t.sides[i][0]) : `Player ${i + 1}`);
    const lines = res.results.map((r) => {
      const { c } = r;
      if (c.t === "hands") return { text: `Hand ${Math.min(c.n, Math.max(1, ctx.hand || t.hands))} of ${c.n}`, part: Math.min(1, t.hands / c.n), met: r.met };
      const top = Math.max(0, ...r.by), lead = r.by.map((v, i) => (near(v, top) ? i : -1)).filter((i) => i >= 0);
      const of = { score: "", lead: " ahead", drop: " below zero", wins: " hands", tricks: " tricks", bids: " bids", moon: c.n > 1 ? " moons" : "", place: "" }[c.t];
      const goal = c.t === "place" ? `${c.who >= 0 ? who(c, ctx).replace(/^y/, "Y") : ctx.rules.team_mode ? "A side" : "Someone"} in ${placeName(c, ctx.rules)} place${c.n > 1 ? `, ${c.n} hands running` : ""}` : c.t === "moon" && c.n === 1 ? "Someone shoots the moon" : "";
      const shown = Number(top.toFixed(1));
      const holder = top > 0 && lead.length === 1 ? `${name(lead[0])}: ` : top > 0 ? "Tied: " : "";
      return { text: goal ? `${goal}${top > 0 && c.n > 1 ? ` (${holder}${shown} of ${c.n})` : ""}` : `${holder}${shown}${r.met ? ", needs " : " of "}${c.n}${of}`, part: Math.min(1, top / c.n), met: r.met };
    });
    return { lines, res };
  }

  /* ---- can this ending ever come? ---- */
  function mostInAHand(r, pen) {
    const sum = (r.card_val || []).reduce((a, v) => a + (pen ? Math.max(0, -v) : Math.max(0, v)), 0);
    let most = sum + Math.max(0, (pen ? -1 : 1) * r.trick_val) * r.hand_size, times = 1;
    for (const c of r.clauses || []) {
      if (!c || !c.type) continue;
      if (c.type >= 4) most += Math.max(c.value + c.per_trick * r.hand_size, c.bag_or_nil || 0);
      else if (c.is_mult) times *= Math.max(1, c.value);
      else most += Math.max(0, pen ? -c.value : c.value);
    }
    return most * times;
  }
  // What a player can expect from an ordinary hand, before set and trick bonuses
  function usual(r) {
    const cards = (r.card_val || []).reduce((a, v) => a + v, 0) * (r.num_players * r.hand_size) / 52;
    const sides = sidesOf(r).length, bids = (r.clauses || []).filter((c) => c && c.type >= 4).reduce((a, c) => a + Math.max(0, c.value + (c.per_trick || 0) * (r.hand_size / r.num_players)), 0);
    const bonus = (r.clauses || []).filter((c) => c && c.type > 0 && c.type < 4 && !c.is_mult).reduce((a, c) => a + c.value, 0);
    return (cards + r.trick_val * r.hand_size + bonus) / sides + bids / 2;
  }
  function problems(match, r, pen) {
    const out = [], scores = (r.card_val || []).some(Boolean) || Boolean(r.trick_val) || (r.clauses || []).some((c) => c && c.type);
    const bids = (r.clauses || []).some((c) => c && c.type >= 4), most = mostInAHand(r, pen);
    if (!scores) out.push("Nothing scores yet. Give tricks, cards or a bonus some points.");
    for (const c of match.end) {
      if (c.t === "bids" && !bids) out.push("It ends on bids, but nobody bids in this game. Add a bid under Bonuses.");
      if (c.t === "moon" && !r.moon_mode) out.push("It ends on shooting the moon. Switch that on under Points.");
      if (c.t === "drop" && pen) out.push("Nobody can fall below zero here, because the points are all penalties. Use a score instead.");
      if (c.t === "score" && scores && !(most > 0)) out.push(`Nobody can reach ${c.n} points, because nothing here gives any.`);
      else if (c.t === "score" && scores && !pen && usual(r) <= 0) out.push(`Scores here mostly go down, so ${c.n} points may never come. Add a number of hands too, or use “Fall too low”.`);
      else if (c.t === "score" && most > 0 && c.n / most > 20) out.push(`${c.n} points will take at least ${Math.ceil(c.n / most)} hands.`);
    }
    if (match.win === "first" && pen && match.end.some((c) => c.t === "score")) out.push("Whoever takes the most penalties would win. Is that what you want?");
    return [...new Set(out)];
  }

  const DEFAULTS = (r) => ({
    end: [r.id === "hearts" ? { t: "score", n: 100 } : r.id === "spades_nil" ? { t: "score", n: 300 } : { t: "hands", n: 5 }],
    all: false, win: "score", tie: "share",
  });

  const api = { KINDS, clean, cleanVary, cleanLog, same, rulesFor, varyWords, sidesOf, evaluate, progress, phrase, describe, winWords, problems, defaults: DEFAULTS };
  if (typeof module === "object" && module.exports) module.exports = api; else window.ArenaMatch = api;
})();
