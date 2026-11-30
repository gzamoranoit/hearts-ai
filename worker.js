import initHeartsWasm from './hearts_wasm.js';

const BOT_KEY_TO_ID = {
  random: 0,
  dumb: 1,
  smart_v2: 2,
  mc: 3,
  mc_dumb: 4,
  ismcts_2k: 5,
  l3_gm_boss: 6,
  nnue_4k: 7,
  v2c_solo: 8,
  v2c_fast: 9,
  v2c_eq8k: 10,
  v2c_boss: 11,
  v3_solo: 12,
  v3_fast: 13,
  v3_eq8k: 14,
  v3_boss: 15,
};

let wasm = null;
let readyPromise = null;

function randomSeedPair() {
  const arr = new Uint32Array(2);
  crypto.getRandomValues(arr);
  return [arr[0] >>> 0, arr[1] >>> 0];
}

function allocAndCopyBytes(u8View) {
  const bytes = u8View.byteLength;
  const ptr = wasm._malloc(bytes);
  // Read wasm.HEAPU8 fresh after _malloc in case ALLOW_MEMORY_GROWTH detached the buffer
  const dst = new Uint8Array(wasm.HEAPU8.buffer, ptr, bytes);
  dst.set(u8View);
  return ptr;
}

async function ensureReady() {
  if (readyPromise) return readyPromise;
  readyPromise = (async () => {
    const [mod, resp] = await Promise.all([
      initHeartsWasm(),
      fetch(new URL('./weights.bin', import.meta.url)),
    ]);
    if (!resp.ok) {
      throw new Error(`Failed to load weights.bin (${resp.status})`);
    }
    wasm = mod;
    const buf = await resp.arrayBuffer();
    const header = new Uint32Array(buf, 0, 8);
    const [nNnue, nV2v, nV2p, nV2pass, nV3vBytes, nV3pBytes, nV3pass] = header;
    let byteOff = 32;

    const readF32Slice = (count) => {
      if (count === 0) return 0;
      const byteLen = count * 4;
      const view = new Uint8Array(buf, byteOff, byteLen);
      byteOff += byteLen;
      return allocAndCopyBytes(view);
    };

    const readU8Slice = (byteLen) => {
      if (byteLen === 0) return 0;
      const view = new Uint8Array(buf, byteOff, byteLen);
      byteOff += byteLen;
      return allocAndCopyBytes(view);
    };

    const ptrNnue = readF32Slice(nNnue);
    const ptrV2v = readF32Slice(nV2v);
    const ptrV2p = readF32Slice(nV2p);
    const ptrV2pass = readF32Slice(nV2pass);
    const ptrV3v = readU8Slice(nV3vBytes);
    const ptrV3p = readU8Slice(nV3pBytes);
    const ptrV3pass = readF32Slice(nV3pass);
    wasm._wasm_init_weights(ptrNnue, ptrV2v, ptrV2p, ptrV2pass, ptrV3v, ptrV3p, ptrV3pass);

    const [lo, hi] = randomSeedPair();
    // Default to L6 Boss v3 (id=15)
    wasm._wasm_new_hand(15, 1, lo, hi);
  })();
  return readyPromise;
}

function readJsonPtr(ptr) {
  return JSON.parse(wasm.UTF8ToString(ptr));
}

self.onmessage = async (event) => {
  const { id, path, body } = event.data;
  try {
    await ensureReady();
    let ptr = 0;
    if (path === '/api/state') {
      ptr = wasm._wasm_get_state();
    } else if (path === '/api/state_for') {
      const seat = (body?.seat ?? 0) | 0;
      const trickFinished = body?.trick_just_finished ? 1 : 0;
      ptr = wasm._wasm_get_state_for(seat, trickFinished);
    } else if (path === '/api/set_seats') {
      const seats = body?.seats || [];
      const h = [0, 1, 2, 3].map((i) => (seats[i]?.is_human ? 1 : 0));
      const b = [0, 1, 2, 3].map((i) => BOT_KEY_TO_ID[seats[i]?.bot_key] ?? 15);
      wasm._wasm_set_seats(h[0], b[0], h[1], b[1], h[2], b[2], h[3], b[3]);
      ptr = wasm._wasm_get_state_for(0, 0);
    } else if (path === '/api/new') {
      const botId = body?.keep_seat_bots ? -1 : (BOT_KEY_TO_ID[body?.opponent] ?? 15);
      const reset = body?.reset_match ? 1 : 0;
      const [lo, hi] = randomSeedPair();
      ptr = wasm._wasm_new_hand(botId, reset, lo, hi);
    } else if (path === '/api/pass') {
      const cards = body?.cards || [];
      if (cards.length !== 3) throw new Error('Must select exactly 3 cards to pass.');
      ptr = wasm._wasm_submit_pass(cards[0] | 0, cards[1] | 0, cards[2] | 0);
    } else if (path === '/api/pass_for') {
      const seat = (body?.seat ?? 0) | 0;
      const cards = body?.cards || [];
      if (cards.length !== 3) throw new Error('Must select exactly 3 cards to pass.');
      ptr = wasm._wasm_submit_pass_for(seat, cards[0] | 0, cards[1] | 0, cards[2] | 0);
    } else if (path === '/api/play') {
      ptr = wasm._wasm_play_card((body?.card ?? -1) | 0);
    } else if (path === '/api/play_for') {
      const seat = (body?.seat ?? 0) | 0;
      ptr = wasm._wasm_play_card_for(seat, (body?.card ?? -1) | 0);
    } else if (path === '/api/bot_step') {
      ptr = wasm._wasm_bot_step();
    } else {
      throw new Error(`Unknown endpoint: ${path}`);
    }
    self.postMessage({ id, ok: true, data: readJsonPtr(ptr) });
  } catch (err) {
    self.postMessage({ id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
