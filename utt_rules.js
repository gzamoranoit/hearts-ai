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

export function describeClause(cl) {
  if (!cl || cl.type === CLAUSE_NONE) return null;
  if (cl.type === CLAUSE_SET_BONUS) {
    const cards = maskToCards(cl.mask_lo, cl.mask_hi);
    const shortList = cards.length <= 4
      ? cards.map(cardLabel).join(', ')
      : `${cards.length} target cards`;
    const eff = cl.is_mult ? `${cl.value}× total score` : `${cl.value >= 0 ? '+' : ''}${cl.value} pts`;
    return `Set Bonus: capture ≥${cl.threshold} of [${shortList}] → ${eff}`;
  }
  if (cl.type === CLAUSE_TRICK_PARITY) {
    const p = (cl.threshold & 1) ? 'Odd' : 'Even';
    const eff = cl.is_mult ? `${cl.value}× score` : `${cl.value >= 0 ? '+' : ''}${cl.value} pts`;
    return `${p} Tricks Bonus: finish with ${p.toLowerCase()} trick count → ${eff}`;
  }
  if (cl.type === CLAUSE_LAST_TRICK) {
    const eff = cl.is_mult ? `${cl.value}× score` : `${cl.value >= 0 ? '+' : ''}${cl.value} pts`;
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

export function describeRules(r, liveState = null) {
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
  if (r.must_trump_if_void) pills.push(r.must_overtrump ? 'Must Overtrump' : 'Must Trump');
  if (r.broken_suit >= 0) pills.push(`Break ${SUIT_SYMBOLS[r.broken_suit]}`);
  if (r.moon_mode && !r.team_mode) pills.push('Shoot the Moon');
  if (r.trick_val !== 0) pills.push(`Trick: ${r.trick_val > 0 ? '+' : ''}${r.trick_val}`);

  // Summarize non-zero card values compactly
  const cardNotes = [];
  for (let su = 0; su < 4; su++) {
    const vals = r.card_val.slice(su * 13, (su + 1) * 13);
    const first = vals[0];
    if (first !== 0 && vals.every((v) => v === first)) {
      cardNotes.push(`All ${SUIT_SYMBOLS[su]}: ${first > 0 ? '+' : ''}${first}`);
    } else {
      for (let rk = 0; rk < 13; rk++) {
        if (vals[rk] !== 0) cardNotes.push(`${RANKS[rk]}${SUIT_SYMBOLS[su]}: ${vals[rk] > 0 ? '+' : ''}${vals[rk]}`);
      }
    }
  }
  const clauseNotes = (r.clauses || []).map(describeClause).filter(Boolean);
  return { pills, cardNotes, clauseNotes };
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
