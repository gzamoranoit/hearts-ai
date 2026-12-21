/**
 * utt_rules.js — Exact TrickRulesV4 definitions, 12 established game presets,
 * procedural "Random Wild Game" generator, plain-English rule summarizer,
 * and shareable URL hash codec (#rule=...).
 *
 * Card encoding (exact match to utt_v4/rules.py & utt_v4_core.c):
 *   suit 0 = ♣ (0..12), suit 1 = ♦ (13..25), suit 2 = ♠ (26..38), suit 3 = ♥ (39..51)
 *   rank 0..12 = 2, 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K, A
 */

export const SUIT_SYMBOLS = ['♣', '♦', '♠', '♥'];
export const SUIT_NAMES   = ['Clubs', 'Diamonds', 'Spades', 'Hearts'];
export const SUIT_IS_RED  = [false, true, false, true];
export const RANKS        = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A'];

export const CLAUSE_NONE           = 0;
export const CLAUSE_SET_BONUS      = 1;
export const CLAUSE_TRICK_PARITY   = 2;
export const CLAUSE_LAST_TRICK     = 3;
export const CLAUSE_CONTRACT_EXACT = 4;
export const CLAUSE_CONTRACT_MIN   = 5;

export const PASS_DIR_NAMES = ['Hold (No Pass)', 'Pass Left', 'Pass Across', 'Pass Right'];

export function cardSuit(c) { return Math.floor(c / 13); }
export function cardRank(c) { return c % 13; }
export function cardLabel(c) { return `${RANKS[c % 13]}${SUIT_SYMBOLS[Math.floor(c / 13)]}`; }

export function standardPower() {
  return Array.from({ length: 52 }, (_, c) => c % 13);
}

export function reversedPower() {
  return Array.from({ length: 52 }, (_, c) => 12 - (c % 13));
}

export function sevenHighPower() {
  const r2p = [0, 1, 2, 3, 4, 12, 5, 6, 7, 8, 9, 10, 11];
  return Array.from({ length: 52 }, (_, c) => r2p[c % 13]);
}

export function rankMaskParts(ranks, suits = [0, 1, 2, 3]) {
  let lo = 0, hi = 0;
  for (const su of suits) {
    for (const rk of ranks) {
      const c = su * 13 + rk;
      if (c < 32) lo = (lo | (1 << c)) >>> 0;
      else hi = (hi | (1 << (c - 32))) >>> 0;
    }
  }
  return { mask_lo: lo >>> 0, mask_hi: hi >>> 0 };
}

export function maskToCards(lo, hi) {
  const out = [];
  for (let c = 0; c < 52; c++) {
    const bit = c < 32 ? ((lo >>> c) & 1) : ((hi >>> (c - 32)) & 1);
    if (bit) out.push(c);
  }
  return out;
}

export function cardsToMaskParts(cards) {
  let lo = 0, hi = 0;
  for (const c of cards) {
    if (c < 0 || c >= 52) continue;
    if (c < 32) lo = (lo | (1 << c)) >>> 0;
    else hi = (hi | (1 << (c - 32))) >>> 0;
  }
  return { mask_lo: lo >>> 0, mask_hi: hi >>> 0 };
}

export function emptyClause() {
  return {
    type: CLAUSE_NONE, mask_lo: 0, mask_hi: 0, threshold: 0, is_mult: false,
    value: 0, per_trick: 0, penalty_per_off: 0, bag_or_nil: 0, bag_penalty: 0,
  };
}

export function baseRule(overrides = {}) {
  const r = {
    id: 'custom',
    title: 'Custom Game',
    tagline: 'User-designed trick-taking rules',
    card_val: new Array(52).fill(0),
    trick_val: 0,
    reward_scale: 0,
    card_power: standardPower(),
    trump_suit: -1,
    broken_suit: -1,
    forced_opening_card: -1,
    trump_indicator_card: -1,
    num_players: 4,
    hand_size: 13,
    must_trump_if_void: false,
    must_overtrump: false,
    first_trick_no_penalty: false,
    team_mode: false,
    moon_mode: false,
    pass_count: 0,
    pass_direction: 0,
    screw_dealer: false,
    clauses: [emptyClause(), emptyClause(), emptyClause(), emptyClause()],
    ...overrides,
  };
  while (r.clauses.length < 4) r.clauses.push(emptyClause());
  r.clauses = r.clauses.slice(0, 4).map((cl) => ({ ...emptyClause(), ...cl }));
  return r;
}

/* ---- 12 Established Presets (exact match to utt_v4/rules.py & utt_v7/full/games.py) ---- */

function makeHearts(omnibus = false) {
  const cv = new Array(52).fill(0);
  for (let r = 0; r < 13; r++) cv[39 + r] = -1; // Hearts (suit 3)
  cv[2 * 13 + 10] = -13; // Q♠
  if (omnibus) cv[1 * 13 + 9] = +10; // J♦
  return baseRule({
    id: omnibus ? 'omnibus' : 'hearts',
    title: omnibus ? 'Omnibus Hearts' : 'Hearts',
    tagline: omnibus
      ? 'Classic Hearts + J♦ worth +10 bonus points.'
      : 'Avoid Hearts (−1) and Q♠ (−13), or Shoot the Moon.',
    card_val: cv,
    reward_scale: omnibus ? 36 : 26,
    broken_suit: 3,
    forced_opening_card: 0, // 2♣
    first_trick_no_penalty: true,
    moon_mode: true,
    pass_count: 3,
    pass_direction: 1,
  });
}

function makeSpadesNil() {
  return baseRule({
    id: 'spades_nil',
    title: 'Spades (Bid & NIL)',
    tagline: '2v2 Spades trump with team contract bidding, individual NIL (±100), and bag penalties.',
    reward_scale: 150,
    trump_suit: 2,
    broken_suit: 2,
    team_mode: true,
    clauses: [
      {
        type: CLAUSE_CONTRACT_MIN,
        value: 0, per_trick: 10, penalty_per_off: 10, bag_or_nil: 100, bag_penalty: 1,
      },
    ],
  });
}

function makeOhHell(handSize = 7, numPlayers = 4) {
  const isDuel = numPlayers === 2;
  return baseRule({
    id: isDuel ? 'duel' : 'oh_hell',
    title: isDuel ? '2-Player Oh Hell (Duel)' : 'Oh Hell',
    tagline: isDuel
      ? 'Heads-up 10-trick exact-bid battle with random face-up trump indicator.'
      : '7-trick exact-contract bidding with random trump indicator and screw-the-dealer.',
    reward_scale: 10 + 2 * handSize,
    trump_suit: 3,
    trump_indicator_card: numPlayers * handSize < 52 ? -2 : -1,
    num_players: numPlayers,
    hand_size: handSize,
    screw_dealer: true,
    clauses: [
      { type: CLAUSE_CONTRACT_EXACT, value: 10, per_trick: 2, penalty_per_off: 2 },
    ],
  });
}

function makeSevenHigh() {
  const cv = new Array(52).fill(0);
  for (let su = 0; su < 4; su++) cv[su * 13 + 5] = 3; // Sevens = +3
  return baseRule({
    id: 'seven_high',
    title: 'Seven-High (Overtrump)',
    tagline: 'Sevens are the highest cards (+3 pts each)! Diamonds trump with mandatory trump & overtrump.',
    card_val: cv,
    trick_val: 1,
    reward_scale: 25,
    card_power: sevenHighPower(),
    trump_suit: 1,
    must_trump_if_void: true,
    must_overtrump: true,
    pass_count: 2,
    pass_direction: 1,
  });
}

function makeComboParity() {
  const tens = rankMaskParts([8]); // all four 10s
  return baseRule({
    id: 'combo',
    title: 'Combo Parity',
    tagline: '10-trick Spades trump: capture 3+ Tens to 2× score, +4 for even tricks, +3 for last trick.',
    trick_val: 1,
    reward_scale: 34,
    trump_suit: 2,
    hand_size: 10,
    pass_count: 2,
    pass_direction: 1,
    clauses: [
      { type: CLAUSE_SET_BONUS, ...tens, threshold: 3, is_mult: true, value: 2 },
      { type: CLAUSE_TRICK_PARITY, threshold: 0, is_mult: false, value: 4 },
      { type: CLAUSE_LAST_TRICK, is_mult: false, value: 3 },
    ],
  });
}

function makeDesigner3p() {
  const tens = rankMaskParts([8]);
  return baseRule({
    id: 'designer_3p',
    title: '3-Player Designer Sprint',
    tagline: '3 players, 5 cards, Seven-High! 2+ Tens = 2×, odd tricks +3, last trick −2.',
    trick_val: 1,
    reward_scale: 16,
    card_power: sevenHighPower(),
    trump_suit: 3,
    num_players: 3,
    hand_size: 5,
    pass_count: 2,
    pass_direction: 1,
    clauses: [
      { type: CLAUSE_SET_BONUS, ...tens, threshold: 2, is_mult: true, value: 2 },
      { type: CLAUSE_TRICK_PARITY, threshold: 1, is_mult: false, value: 3 },
      { type: CLAUSE_LAST_TRICK, is_mult: false, value: -2 },
    ],
  });
}

function makePartnerExact() {
  return baseRule({
    id: 'partner_exact',
    title: 'Partner Exact Contract',
    tagline: '2v2 9-trick game: pass 2 cards across to your partner, then bid an exact team contract.',
    reward_scale: 28,
    trump_suit: 3,
    trump_indicator_card: -2,
    num_players: 4,
    hand_size: 9,
    team_mode: true,
    pass_count: 2,
    pass_direction: 2,
    clauses: [
      { type: CLAUSE_CONTRACT_EXACT, value: 10, per_trick: 2, penalty_per_off: 2 },
    ],
  });
}

export const PRESET_GAMES = [
  makeHearts(false),
  makeHearts(true),
  makeSpadesNil(),
  makeOhHell(7, 4),
  baseRule({
    id: 'whist',
    title: 'Whist (2v2)',
    tagline: 'Classic 2v2 partnership play. Spades trump, +1 point per trick won.',
    trick_val: 1, reward_scale: 13, trump_suit: 2, team_mode: true,
  }),
  baseRule({
    id: 'spades_play',
    title: 'Spades (Play-Only)',
    tagline: '2v2 Spades trump where Spades cannot be led until broken.',
    trick_val: 1, reward_scale: 13, trump_suit: 2, broken_suit: 2, team_mode: true,
  }),
  baseRule({
    id: 'reverse',
    title: 'Reverse Whist (Misère)',
    tagline: 'No trump — every trick you win costs −1 point. Dodge everything!',
    trick_val: -1, reward_scale: 13,
  }),
  makeOhHell(10, 2),
  makeSevenHigh(),
  makeComboParity(),
  makeDesigner3p(),
  makePartnerExact(),
];

export function getPresetById(id) {
  const found = PRESET_GAMES.find((g) => g.id === id);
  return found ? structuredClone(found) : structuredClone(PRESET_GAMES[0]);
}

/* ---- Procedural "Random Wild Game" Generator (valid TrickRulesV4 across all families!) ---- */

export function generateRandomWildRule() {
  const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
  const ri = (lo, hi) => lo + Math.floor(Math.random() * (hi - lo + 1));
  const fam = ri(0, 5);

  const np = fam === 1 ? 4 : pick([2, 3, 4, 4, 4]);
  const maxH = Math.min(13, Math.floor(51 / np));
  const hs = fam === 1 ? pick([9, 10, 13]) : ri(Math.min(5, maxH), maxH);
  const team = np === 4 && (fam === 1 || Math.random() < 0.35);
  const powerChoice = pick(['std', 'std', 'std', '7high', 'rev']);
  const cp = powerChoice === '7high' ? sevenHighPower() : (powerChoice === 'rev' ? reversedPower() : standardPower());
  const useInd = np * hs < 52 && Math.random() < 0.45;
  const trump = useInd ? 0 : pick([-1, 0, 1, 2, 3]);
  const mustTr = trump >= 0 && Math.random() < 0.35;
  const mustOv = mustTr && Math.random() < 0.5;
  const passCount = Math.random() < 0.55 ? Math.min(hs - 1, ri(1, 3)) : 0;
  const passDir = passCount > 0 ? (np === 4 ? pick([1, 2, 3]) : pick([1, 3])) : 0;

  const cv = new Array(52).fill(0);
  let trickVal = 0;
  let moon = false;
  let screw = false;
  const clauses = [];
  let label = 'Wild Procedural';

  if (fam === 0) {
    // Avoidance + Moon
    const badSuit = ri(0, 3);
    for (let r = 0; r < 13; r++) cv[badSuit * 13 + r] = -1;
    const bombCard = ((badSuit + 1) % 4) * 13 + pick([10, 11, 12]);
    cv[bombCard] = -pick([8, 10, 13]);
    if (Math.random() < 0.5) {
      const heroCard = ((badSuit + 2) % 4) * 13 + pick([8, 9, 10]);
      cv[heroCard] = +pick([5, 8, 10]);
    }
    moon = !team;
    label = `Wild ${SUIT_NAMES[badSuit]} Avoidance`;
  } else if (fam === 1 || fam === 2) {
    // Exact or Min Contract Bidding
    if (Math.random() < 0.5) {
      screw = !team;
      clauses.push({ type: CLAUSE_CONTRACT_EXACT, value: 10, per_trick: 2, penalty_per_off: 2 });
      label = team ? 'Wild Team Exact Bid' : 'Wild Exact Contract';
    } else {
      clauses.push({
        type: CLAUSE_CONTRACT_MIN, value: 0, per_trick: 10, penalty_per_off: 10,
        bag_or_nil: Math.random() < 0.7 ? 50 : 0, bag_penalty: 1,
      });
      label = team ? 'Wild Team Bid & NIL' : 'Wild Solo Bid & NIL';
    }
  } else if (fam === 3) {
    // Combo Set Multiplier + Parity + Last Trick
    trickVal = pick([1, 2]);
    const targetRank = pick([5, 8, 9, 10, 12]);
    const m = rankMaskParts([targetRank]);
    clauses.push({ type: CLAUSE_SET_BONUS, ...m, threshold: pick([2, 3]), is_mult: true, value: 2 });
    clauses.push({ type: CLAUSE_TRICK_PARITY, threshold: pick([0, 1]), is_mult: false, value: pick([3, 4, 5]) });
    clauses.push({ type: CLAUSE_LAST_TRICK, is_mult: false, value: pick([-3, 3, 4]) });
    label = `Wild ${RANKS[targetRank]}s Combo`;
  } else if (fam === 4) {
    // Misere + Last Trick trap
    trickVal = -1;
    clauses.push({ type: CLAUSE_LAST_TRICK, is_mult: false, value: pick([-4, +5]) });
    if (Math.random() < 0.5) {
      const m = rankMaskParts([12]); // Aces
      clauses.push({ type: CLAUSE_SET_BONUS, ...m, threshold: 2, is_mult: false, value: -5 });
    }
    label = 'Wild Misère Trap';
  } else {
    // Card-Hunter + Bonus
    trickVal = 1;
    const bonusRank = pick([5, 8, 10, 12]);
    for (let su = 0; su < 4; su++) cv[su * 13 + bonusRank] = pick([2, 3, 4]);
    clauses.push({ type: CLAUSE_TRICK_PARITY, threshold: pick([0, 1]), is_mult: false, value: 3 });
    label = `Wild ${RANKS[bonusRank]}-Hunter`;
  }

  return baseRule({
    id: 'random_wild',
    title: label,
    tagline: 'Procedurally generated game — R16 has to adapt zero-shot!',
    card_val: cv,
    trick_val: trickVal,
    card_power: cp,
    trump_suit: trump,
    trump_indicator_card: useInd ? -2 : -1,
    num_players: np,
    hand_size: hs,
    must_trump_if_void: mustTr,
    must_overtrump: mustOv,
    team_mode: team,
    moon_mode: moon,
    pass_count: passCount,
    pass_direction: passDir,
    screw_dealer: screw,
    clauses,
  });
}

/* ---- Plain-English Rule Description ---- */

export function detectPowerMode(cp) {
  const std = standardPower();
  const rev = reversedPower();
  const s7 = sevenHighPower();
  if (cp.every((v, i) => v === std[i])) return 'standard';
  if (cp.every((v, i) => v === rev[i])) return 'reversed';
  if (cp.every((v, i) => v === s7[i])) return 'seven_high';
  return 'custom';
}

function isClausePenalty(cl) {
  if (!cl) return false;
  return cl.is_mult ? Number(cl.value || 1) < 1 : Number(cl.value || 0) < 0;
}

function fmtClausePts(v) {
  const n = Number(v || 0);
  const abs = Math.abs(n);
  const s = Math.abs(abs - Math.round(abs)) < 1e-6 ? String(Math.round(abs)) : abs.toFixed(1);
  return n > 0 ? `+${s} pts` : (n < 0 ? `−${s} pts` : '0 pts');
}

export function describeClause(cl) {
  if (!cl || cl.type === CLAUSE_NONE) return null;
  const neg = isClausePenalty(cl);
  if (cl.type === CLAUSE_SET_BONUS) {
    const cards = maskToCards(cl.mask_lo, cl.mask_hi);
    const shortList = cards.length <= 4
      ? cards.map(cardLabel).join(', ')
      : `${cards.length} target cards`;
    const eff = cl.is_mult ? `${cl.value}× total score` : fmtClausePts(cl.value);
    return `${neg ? 'Set Penalty' : 'Set Bonus'}: capture ≥${cl.threshold} of [${shortList}] → ${eff}`;
  }
  if (cl.type === CLAUSE_TRICK_PARITY) {
    const p = (cl.threshold & 1) ? 'Odd' : 'Even';
    const eff = cl.is_mult ? `${cl.value}× score` : fmtClausePts(cl.value);
    return `${p} Tricks ${neg ? 'Penalty' : 'Bonus'}: finish with ${p.toLowerCase()} trick count → ${eff}`;
  }
  if (cl.type === CLAUSE_LAST_TRICK) {
    const eff = cl.is_mult ? `${cl.value}× score` : fmtClausePts(cl.value);
    return `Last Trick: win final trick → ${eff}`;
  }
  if (cl.type === CLAUSE_CONTRACT_EXACT) {
    return `Exact Bid: hit exact tricks → +${cl.value} + ${cl.per_trick}/bid; miss → −${cl.penalty_per_off}/off`;
  }
  if (cl.type === CLAUSE_CONTRACT_MIN) {
    const nilTxt = cl.bag_or_nil > 0 ? `, NIL ±${cl.bag_or_nil}` : '';
    const bagTxt = cl.bag_penalty > 0 ? `, bags −${cl.bag_penalty}` : '';
    return `Min Contract: make ≥bid → +${cl.per_trick}/bid${bagTxt}; set → −${cl.penalty_per_off}/bid${nilTxt}`;
  }
  return null;
}

export function isPenaltyScoring(r) {
  if (!r) return false;
  const activeClauses = (r.clauses || []).filter((c) => c && c.type !== CLAUSE_NONE);
  for (const cl of activeClauses) {
    if (cl.type === CLAUSE_CONTRACT_EXACT || cl.type === CLAUSE_CONTRACT_MIN) return false;
    if (cl.is_mult || Number(cl.value || 0) > 0) return false;
  }
  if (Number(r.trick_val || 0) > 0) return false;
  const cv = r.card_val || [];
  if (cv.some((v) => v > 0)) return false;
  const hasNeg = cv.some((v) => v < 0) || Number(r.trick_val || 0) < 0;
  return hasNeg;
}

export function displayScoreValue(rawVal, r) {
  const n = Number(rawVal || 0);
  const v = isPenaltyScoring(r) ? -n : n;
  return Object.is(v, -0) || Math.abs(v) < 1e-9 ? 0 : v;
}

export function formatScore(rawVal, r, { showPlus = false } = {}) {
  const v = displayScoreValue(rawVal, r);
  const abs = Math.abs(v);
  const numStr = Math.abs(abs - Math.round(abs)) < 1e-6 ? String(Math.round(abs)) : abs.toFixed(1);
  if (v < 0) return `−${numStr}`;
  if (v > 0 && showPlus && !isPenaltyScoring(r)) return `+${numStr}`;
  return numStr;
}

export function defaultMatchConfig(r) {
  if (!r) return { kind: 'hands', target: 5 };
  if (r.id === 'hearts') return { kind: 'target', target: 100 };
  if (r.id === 'spades_nil') return { kind: 'target', target: 300 };
  return { kind: 'hands', target: 5 };
}

export function getMatchOptions(r) {
  const opts = [];
  if (isPenaltyScoring(r) && r.id === 'hearts') {
    opts.push({ value: 'target:100', kind: 'target', target: 100, label: 'To 100 pts' });
    opts.push({ value: 'target:50', kind: 'target', target: 50, label: 'To 50 pts' });
  } else if (r.id === 'spades_nil') {
    opts.push({ value: 'target:300', kind: 'target', target: 300, label: 'To 300 pts' });
    opts.push({ value: 'target:150', kind: 'target', target: 150, label: 'To 150 pts' });
  }
  opts.push(
    { value: 'hands:3', kind: 'hands', target: 3, label: '3 Hands' },
    { value: 'hands:5', kind: 'hands', target: 5, label: '5 Hands' },
    { value: 'hands:10', kind: 'hands', target: 10, label: '10 Hands' },
    { value: 'endless:0', kind: 'endless', target: 0, label: 'Endless' },
  );
  return opts;
}

export function describeMatchEnd(matchCfg, r) {
  const pen = isPenaltyScoring(r);
  const dir = pen ? 'lowest score wins' : 'highest score wins';
  if (!matchCfg || matchCfg.kind === 'endless') return `Endless session (${dir})`;
  if (matchCfg.kind === 'target') {
    if (pen) return `Ends when anyone hits ${matchCfg.target} pts (${dir})`;
    return r.team_mode
      ? `First team to ${matchCfg.target} pts wins`
      : `First player to ${matchCfg.target} pts wins`;
  }
  return `${matchCfg.target}-hand match (${dir})`;
}

export function describeRules(r, liveState = null) {
  const pen = isPenaltyScoring(r);
  const pills = [];
  pills.push(`${r.num_players}P ${r.team_mode ? '2v2 Teams' : 'Solo'}`);
  pills.push(`${r.hand_size} Tricks`);

  const liveTrump = liveState ? liveState.trump_suit : r.trump_suit;
  const liveInd = liveState ? liveState.trump_indicator : r.trump_indicator_card;
  if (liveInd >= 0) {
    pills.push(`Trump ${SUIT_SYMBOLS[liveTrump]} (Ind ${cardLabel(liveInd)})`);
  } else if (r.trump_indicator_card === -2) {
    pills.push('Trump: Random Card');
  } else if (liveTrump >= 0) {
    pills.push(`Trump: ${SUIT_SYMBOLS[liveTrump]} ${SUIT_NAMES[liveTrump]}`);
  } else {
    pills.push('No Trump');
  }

  const pm = detectPowerMode(r.card_power);
  if (pm === 'seven_high') pills.push('7-High Ranks');
  else if (pm === 'reversed') pills.push('2-High (Reversed)');

  if (r.pass_count > 0 && r.pass_direction > 0) {
    pills.push(`${PASS_DIR_NAMES[r.pass_direction]} (${r.pass_count})`);
  }

  // Summarize non-zero card values compactly (natural sign for pure-penalty games!)
  const cardNotes = [];
  for (let su = 0; su < 4; su++) {
    const vals = r.card_val.slice(su * 13, (su + 1) * 13);
    const first = vals[0];
    if (first !== 0 && vals.every((v) => v === first)) {
      const disp = pen ? `${Math.abs(first)} pt` : `${first > 0 ? '+' : ''}${first}`;
      cardNotes.push(`All ${SUIT_SYMBOLS[su]}: ${disp}`);
    } else {
      for (let rk = 0; rk < 13; rk++) {
        if (vals[rk] !== 0) {
          const disp = pen ? `${Math.abs(vals[rk])} pts` : `${vals[rk] > 0 ? '+' : ''}${vals[rk]}`;
          cardNotes.push(`${RANKS[rk]}${SUIT_SYMBOLS[su]}: ${disp}`);
        }
      }
    }
  }
  const clauseNotes = (r.clauses || []).map(describeClause).filter(Boolean);
  return { pills, cardNotes, clauseNotes };
}

function fmtSigned(v) {
  const n = Number(v || 0);
  const s = Number.isInteger(n) ? String(Math.abs(n)) : Math.abs(n).toFixed(1);
  return n > 0 ? `+${s}` : (n < 0 ? `−${s}` : '0');
}

export function describeRulesDetailed(r, liveState = null, matchCfg = null) {
  const np = r.num_players;
  const hs = r.hand_size;
  const pen = isPenaltyScoring(r);
  const activeClauses = (r.clauses || []).filter((c) => c && c.type !== CLAUSE_NONE);
  const exactCl = activeClauses.find((c) => c.type === CLAUSE_CONTRACT_EXACT);
  const minCl = activeClauses.find((c) => c.type === CLAUSE_CONTRACT_MIN);
  const hasContract = Boolean(exactCl || minCl);
  const negMass = (r.card_val || []).reduce((acc, v) => acc + (v < 0 ? Math.abs(v) : 0), 0);
  const liveTrump = liveState ? liveState.trump_suit : r.trump_suit;
  const liveInd = liveState ? liveState.trump_indicator : r.trump_indicator_card;
  const pm = detectPowerMode(r.card_power);

  // 1. Victory & Goal summary (natural direction: Lowest Wins for pure-penalty games!)
  let goalText = '';
  if (pen) {
    if (negMass > 0 && r.moon_mode && !r.team_mode) {
      goalText = `Avoid penalty cards — or capture all ${negMass} penalty pts to Shoot the Moon.`;
    } else if (negMass > 0) {
      goalText = `Avoid taking penalty cards${r.trick_val < 0 ? ' and tricks' : ''}.`;
    } else {
      goalText = `Avoid winning tricks (${Math.abs(r.trick_val)} penalty pt${Math.abs(r.trick_val) === 1 ? '' : 's'} per trick).`;
    }
  } else if (exactCl) {
    goalText = r.team_mode
      ? `Predict your team's combined trick count and hit it exactly.`
      : `Predict how many tricks you will win and hit your bid exactly.`;
  } else if (minCl) {
    goalText = r.team_mode
      ? `Make at least your team's combined bid (or bid NIL = 0 tricks individually).`
      : `Win at least your bid (or bid NIL = 0 tricks).`;
  } else if (r.team_mode) {
    goalText = `Work with your across-the-table partner to score the most points.`;
  } else {
    goalText = `Score the most points across ${hs} tricks.`;
  }

  const endCondition = describeMatchEnd(matchCfg || defaultMatchConfig(r), r);
  const victorySummary = {
    headline: pen ? 'Lowest Score Wins' : 'Highest Score Wins',
    isPenalty: pen,
    endCondition,
    modeLabel: `${np} Players · ${r.team_mode ? '2v2 Teams (Partners sit across)' : 'Every player for themselves'} · ${hs} Tricks per hand`,
    goalText,
  };

  // 2. Turn & Bidding Flow
  const turnFlow = [];
  if (r.pass_count > 0 && r.pass_direction > 0) {
    const dirWord = ['', 'to the player on your left', 'across to your partner', 'to the player on your right'][r.pass_direction];
    turnFlow.push(`Passing: Before play starts, everyone simultaneously selects ${r.pass_count} card${r.pass_count > 1 ? 's' : ''} to pass ${dirWord}.`);
  }
  if (hasContract) {
    turnFlow.push(`Bidding order: Rotates clockwise each hand (the 1st bidder also leads Trick 1; the last bidder is the Dealer).`);
    if (r.screw_dealer) {
      turnFlow.push(`Screw the Dealer: The last player to bid (Dealer) CANNOT pick a bid that makes total bids equal ${hs} — someone is guaranteed to miss!`);
    }
  }
  if (r.forced_opening_card >= 0) {
    turnFlow.push(`Opening lead: Whoever holds ${cardLabel(r.forced_opening_card)} must lead it on Trick 1.`);
  } else {
    turnFlow.push(`Opening lead: Rotates clockwise each hand. After each trick, the trick winner leads the next trick.`);
  }

  // 3. Card Ranks, Trump & Legal Play Restrictions
  const playRules = [];
  if (pm === 'standard') {
    playRules.push('Card ranking: Standard Ace-high (A > K > Q > J > 10 > … > 2).');
  } else if (pm === 'seven_high') {
    playRules.push('Card ranking (Seven-High!): 7 is the HIGHEST card in every suit (7 > A > K > Q > J > 10 > 9 > 8 > 6 > 5 > 4 > 3 > 2).');
  } else if (pm === 'reversed') {
    playRules.push('Card ranking (Reversed!): 2 is the HIGHEST card in every suit (2 > 3 > 4 > … > K > A).');
  } else {
    playRules.push('Card ranking: Custom rank power ordering.');
  }

  if (liveInd >= 0) {
    playRules.push(`Trump suit: ${SUIT_SYMBOLS[liveTrump]} ${SUIT_NAMES[liveTrump]} (revealed by face-up indicator card ${cardLabel(liveInd)} from the undealt stub). Any trump beats non-trump cards.`);
  } else if (r.trump_indicator_card === -2) {
    playRules.push('Trump suit: Determined each hand by flipping a face-up indicator card from the undealt deck.');
  } else if (liveTrump >= 0) {
    playRules.push(`Trump suit: ${SUIT_SYMBOLS[liveTrump]} ${SUIT_NAMES[liveTrump]}. Any trump beats cards of the led suit.`);
  } else {
    playRules.push('No Trump: Only cards matching the led suit can win the trick.');
  }

  playRules.push('Follow suit: If you hold any card of the led suit, you must play one.');
  if (r.must_trump_if_void && liveTrump >= 0) {
    playRules.push(r.must_overtrump
      ? `Mandatory Overtrump: If void in the led suit, you must play ${SUIT_SYMBOLS[liveTrump]} trump — and if a trump is already on the table, you must beat it if you can.`
      : `Mandatory Trump: If void in the led suit and you hold ${SUIT_SYMBOLS[liveTrump]} trump, you must play a trump.`);
  }
  if (r.broken_suit >= 0) {
    const sn = `${SUIT_SYMBOLS[r.broken_suit]} ${SUIT_NAMES[r.broken_suit]}`;
    playRules.push(`Locked suit: ${sn} cannot be led until a ${SUIT_SYMBOLS[r.broken_suit]} card has been played on an earlier trick (unless you only hold ${SUIT_SYMBOLS[r.broken_suit]}).`);
  }
  if (r.first_trick_no_penalty) {
    playRules.push('Safe Trick 1: Penalty cards cannot be played on the very first trick unless you have no other legal cards.');
  }

  // 4. Exact Scoring & Clauses (with concrete examples!)
  const scoringRules = [];
  if (r.trick_val !== 0) {
    const tvTxt = pen
      ? `${Math.abs(r.trick_val)} penalty pt${Math.abs(r.trick_val) === 1 ? '' : 's'} per trick won`
      : `${fmtSigned(r.trick_val)} pt${Math.abs(r.trick_val) === 1 ? '' : 's'} per trick won`;
    scoringRules.push(`Tricks: ${tvTxt}.`);
  }

  const info = describeRules(r, liveState);
  if (info.cardNotes.length) {
    scoringRules.push(`${pen ? 'Penalty cards' : 'Card points'}: ${info.cardNotes.join(' · ')}.`);
  }

  if (r.moon_mode && !r.team_mode) {
    if (pen && negMass > 0) {
      scoringRules.push(`Shoot the Moon: Take all ${negMass} penalty pts → you score 0 and every opponent takes +${negMass}.`);
    } else if (pen && r.trick_val < 0) {
      const mTot = hs * Math.abs(r.trick_val);
      scoringRules.push(`Shoot the Moon: Win all ${hs} tricks → you score 0 and every opponent takes +${mTot}.`);
    } else {
      scoringRules.push(`Shoot the Moon: Capture every penalty card in the hand to score 0 penalties yourself while every opponent suffers −${negMass || hs}.`);
    }
  }

  for (const cl of activeClauses) {
    if (cl.type === CLAUSE_CONTRACT_EXACT) {
      const exBid = Math.min(4, hs);
      const exHit = cl.value + cl.per_trick * exBid;
      const scope = r.team_mode ? 'your team hits its combined bid' : 'you win your exact bid';
      scoringRules.push(
        `Exact Contract: If ${scope} (b tricks), score +${cl.value} + ${cl.per_trick}×b (e.g., bid ${exBid} & win ${exBid} → +${exHit} pts). Miss by k tricks (over OR under) → −${cl.penalty_per_off}×k pts.`
      );
    } else if (cl.type === CLAUSE_CONTRACT_MIN) {
      const bagTxt = cl.bag_penalty > 0 ? ` Overtricks (bags) cost −${cl.bag_penalty} pt each.` : '';
      const nilTxt = cl.bag_or_nil > 0
        ? ` Individual NIL (bid 0): win 0 tricks → +${cl.bag_or_nil} pts; win ≥1 trick → −${cl.bag_or_nil} pts.`
        : '';
      const scope = r.team_mode ? 'Combined team tricks ≥ combined team bid' : 'Tricks won ≥ bid';
      scoringRules.push(
        `Minimum Contract: ${scope} → +${cl.per_trick}×bid pts${cl.value ? ` + ${cl.value}` : ''}.${bagTxt} Fall short (set) → −${cl.penalty_per_off}×bid pts.${nilTxt}`
      );
    } else if (cl.type === CLAUSE_SET_BONUS) {
      const neg = isClausePenalty(cl);
      const cards = maskToCards(cl.mask_lo, cl.mask_hi);
      const list = cards.length <= 4 ? cards.map(cardLabel).join(', ') : `${cards.length} starred ★ cards`;
      const eff = cl.is_mult
        ? `multiplies your total hand score by ${cl.value}×`
        : `${neg ? 'costs' : 'awards'} ${fmtSigned(cl.value)} pts`;
      scoringRules.push(`${neg ? 'Set Penalty' : 'Set Bonus'} (★): Capture at least ${cl.threshold} of [${list}] → ${eff}.`);
    } else if (cl.type === CLAUSE_TRICK_PARITY) {
      const neg = isClausePenalty(cl);
      const par = (cl.threshold & 1) ? 'odd' : 'even';
      const eff = cl.is_mult
        ? `multiplies your hand score by ${cl.value}×`
        : `${neg ? 'costs' : 'awards'} ${fmtSigned(cl.value)} pts`;
      scoringRules.push(`Trick Parity: Finish with an ${par} number of tricks → ${eff}.`);
    } else if (cl.type === CLAUSE_LAST_TRICK) {
      const neg = isClausePenalty(cl);
      const eff = cl.is_mult
        ? `multiplies your hand score by ${cl.value}×`
        : `${neg ? 'costs' : 'awards'} ${fmtSigned(cl.value)} pts`;
      scoringRules.push(`Last Trick: Winning the final trick (Trick ${hs}) → ${eff}.`);
    }
  }

  if (!scoringRules.length) {
    scoringRules.push('Standard trick-taking play.');
  }

  // 5. Tight zero-repetition cheat-sheet rows for the sidebar
  const quickRows = [];
  if (info.cardNotes.length) {
    quickRows.push({ label: pen ? 'Penalties' : 'Cards', text: info.cardNotes.join(' · ') });
  }
  if (r.trick_val !== 0) {
    quickRows.push({
      label: 'Tricks',
      text: pen ? `${Math.abs(r.trick_val)} pt each (avoid)` : `${fmtSigned(r.trick_val)} pt each`,
    });
  }
  if (exactCl) {
    quickRows.push({
      label: 'Contract',
      text: `Exact bid → +${exactCl.value} + ${exactCl.per_trick}/bid · Miss → −${exactCl.penalty_per_off}/off`,
    });
  } else if (minCl) {
    const nilShort = minCl.bag_or_nil > 0 ? ` · NIL ±${minCl.bag_or_nil}` : '';
    const bagShort = minCl.bag_penalty > 0 ? ` · Bag −${minCl.bag_penalty}` : '';
    quickRows.push({
      label: 'Contract',
      text: `Make ≥bid → +${minCl.per_trick}/bid · Set −${minCl.penalty_per_off}/bid${bagShort}${nilShort}`,
    });
  }
  for (const cl of activeClauses) {
    if (cl.type === CLAUSE_SET_BONUS || cl.type === CLAUSE_TRICK_PARITY || cl.type === CLAUSE_LAST_TRICK) {
      const lbl = isClausePenalty(cl) ? 'Penalty' : (cl.is_mult ? 'Mult' : 'Bonus');
      quickRows.push({ label: lbl, text: describeClause(cl) });
    }
  }
  if (r.moon_mode && !r.team_mode) {
    const mass = negMass || (r.trick_val < 0 ? hs * Math.abs(r.trick_val) : 26);
    quickRows.push({
      label: 'Moon',
      text: pen ? `Take all ${mass} → you 0, others +${mass}` : `Take all penalties → you 0, others −${mass}`,
    });
  }
  const restBits = [];
  if (r.forced_opening_card >= 0) restBits.push(`${cardLabel(r.forced_opening_card)} leads Trick 1`);
  if (r.screw_dealer) restBits.push(`Dealer can't make bids sum to ${hs}`);
  if (r.broken_suit >= 0) restBits.push(`Break ${SUIT_SYMBOLS[r.broken_suit]} first`);
  if (r.first_trick_no_penalty) restBits.push('Trick 1 safe');
  if (r.must_trump_if_void && liveTrump >= 0) restBits.push(r.must_overtrump ? 'Must overtrump' : 'Must trump');
  if (pm === 'seven_high') restBits.push('7 is highest card');
  else if (pm === 'reversed') restBits.push('2 is highest card');
  if (restBits.length) {
    quickRows.push({ label: 'Play', text: restBits.join(' · ') });
  }

  return { victorySummary, turnFlow, playRules, scoringRules, quickRows };
}

/**
 * Explain in one crisp plain-English phrase WHY some cards in the player's hand are dimmed/locked
 * on their play turn — eliminates "is this a bug or a rule?" ambiguity.
 */
export function explainPlayConstraint(state, rules) {
  if (!state || state.phase !== 0 || state.done) return '';
  const hand = state.human_hand || [];
  const legal = state.legal_actions || [];
  if (!hand.length || legal.length === 0 || legal.length >= hand.length) return '';

  const trick = state.current_trick || [];
  const legalSuits = new Set(legal.map(cardSuit));

  // Leading a trick
  if (trick.length === 0) {
    if (state.trick_index === 0 && rules.forced_opening_card >= 0 && legal.length === 1 && legal[0] === rules.forced_opening_card) {
      return `Must lead ${cardLabel(rules.forced_opening_card)} on Trick 1`;
    }
    if (state.trick_index === 0 && rules.first_trick_no_penalty && legal.every((c) => (rules.card_val[c] || 0) >= 0)) {
      return 'Trick 1 is safe — penalty cards cannot be led';
    }
    if (rules.broken_suit >= 0 && !state.suit_broken && !legalSuits.has(rules.broken_suit)) {
      return `${SUIT_SYMBOLS[rules.broken_suit]} ${SUIT_NAMES[rules.broken_suit]} cannot be led until broken`;
    }
    return '';
  }

  // Following to an existing trick
  const ledSuit = cardSuit(trick[0].card);
  const hasLedSuit = hand.some((c) => cardSuit(c) === ledSuit);
  if (hasLedSuit && legalSuits.size === 1 && legalSuits.has(ledSuit)) {
    return `Follow suit (${SUIT_SYMBOLS[ledSuit]} ${SUIT_NAMES[ledSuit]})`;
  }

  const tr = state.trump_suit;
  if (!hasLedSuit && tr >= 0 && rules.must_trump_if_void && legalSuits.size === 1 && legalSuits.has(tr)) {
    const trumpsOnTable = trick.filter((pl) => cardSuit(pl.card) === tr);
    const myTrumps = hand.filter((c) => cardSuit(c) === tr);
    if (rules.must_overtrump && trumpsOnTable.length > 0 && legal.length < myTrumps.length) {
      return `Void in ${SUIT_SYMBOLS[ledSuit]} — must overtrump in ${SUIT_SYMBOLS[tr]}`;
    }
    return `Void in ${SUIT_SYMBOLS[ledSuit]} — must trump with ${SUIT_SYMBOLS[tr]}`;
  }

  if (state.trick_index === 0 && rules.first_trick_no_penalty && legal.every((c) => (rules.card_val[c] || 0) >= 0)) {
    return 'Trick 1 is safe — penalty cards cannot be played';
  }

  return '';
}

/* ---- Shareable URL Hash Codec (#rule=...) ---- */

export function encodeRuleToHash(r) {
  // Compact sparse representation so custom game links stay short and clean
  const sparseCards = [];
  for (let c = 0; c < 52; c++) {
    if (r.card_val[c] !== 0) sparseCards.push([c, r.card_val[c]]);
  }
  const pm = detectPowerMode(r.card_power);
  const compact = {
    v: 1,
    t: r.title,
    np: r.num_players,
    hs: r.hand_size,
    tm: r.team_mode ? 1 : 0,
    mm: r.moon_mode ? 1 : 0,
    tr: r.trump_suit,
    ti: r.trump_indicator_card,
    br: r.broken_suit,
    fo: r.forced_opening_card,
    mt: r.must_trump_if_void ? 1 : 0,
    mo: r.must_overtrump ? 1 : 0,
    f1: r.first_trick_no_penalty ? 1 : 0,
    pc: r.pass_count,
    pd: r.pass_direction,
    sd: r.screw_dealer ? 1 : 0,
    tv: r.trick_val,
    rs: r.reward_scale,
    pm: pm === 'custom' ? r.card_power : pm,
    cv: sparseCards,
    cl: (r.clauses || []).filter((c) => c.type !== CLAUSE_NONE),
  };
  const json = JSON.stringify(compact);
  const bytes = new TextEncoder().encode(json);
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  return '#rule=' + btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function decodeRuleFromHash(hash) {
  if (!hash || !hash.startsWith('#rule=')) return null;
  try {
    let b64 = hash.slice(6).replace(/-/g, '+').replace(/_/g, '/');
    while (b64.length % 4) b64 += '=';
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const obj = JSON.parse(new TextDecoder().decode(bytes));
    if (!obj || obj.v !== 1) return null;
    const cv = new Array(52).fill(0);
    for (const [c, val] of (obj.cv || [])) {
      if (c >= 0 && c < 52) cv[c] = Number(val);
    }
    const cp = Array.isArray(obj.pm) && obj.pm.length === 52
      ? obj.pm
      : (obj.pm === 'seven_high' ? sevenHighPower() : (obj.pm === 'reversed' ? reversedPower() : standardPower()));
    return baseRule({
      id: 'shared_custom',
      title: String(obj.t || 'Shared Custom Game').slice(0, 48),
      tagline: 'Loaded from shareable rule link',
      card_val: cv,
      trick_val: Number(obj.tv || 0),
      reward_scale: Number(obj.rs || 0),
      card_power: cp,
      trump_suit: Number(obj.tr ?? -1),
      trump_indicator_card: Number(obj.ti ?? -1),
      broken_suit: Number(obj.br ?? -1),
      forced_opening_card: Number(obj.fo ?? -1),
      num_players: Math.max(2, Math.min(4, Number(obj.np || 4))),
      hand_size: Math.max(4, Math.min(13, Number(obj.hs || 13))),
      must_trump_if_void: Boolean(obj.mt),
      must_overtrump: Boolean(obj.mo),
      first_trick_no_penalty: Boolean(obj.f1),
      team_mode: Boolean(obj.tm),
      moon_mode: Boolean(obj.mm),
      pass_count: Math.max(0, Math.min(4, Number(obj.pc || 0))),
      pass_direction: Math.max(0, Math.min(3, Number(obj.pd || 0))),
      screw_dealer: Boolean(obj.sd),
      clauses: obj.cl || [],
    });
  } catch (_) {
    return null;
  }
}
