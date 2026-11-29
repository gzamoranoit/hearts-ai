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
};

let wasm = null;
let readyPromise = null;

function randomSeedPair() {
  const arr = new Uint32Array(2);
  crypto.getRandomValues(arr);
  return [arr[0] >>> 0, arr[1] >>> 0];
}

function allocAndCopyF32(f32Array) {
  const bytes = f32Array.byteLength;
  const ptr = wasm._malloc(bytes);
  // Read wasm.HEAPU8 fresh after _malloc in case ALLOW_MEMORY_GROWTH detached the buffer
  const dst = new Uint8Array(wasm.HEAPU8.buffer, ptr, bytes);
  dst.set(new Uint8Array(f32Array.buffer, f32Array.byteOffset, bytes));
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
    const header = new Uint32Array(buf, 0, 4);
    const [nNnue, nV, nP, nPass] = header;
    let byteOff = 16;

    const readSlice = (count) => {
      if (count === 0) return 0;
      const view = new Float32Array(buf, byteOff, count);
      byteOff += count * 4;
      return allocAndCopyF32(view);
    };

    const ptrNnue = readSlice(nNnue);
    const ptrV = readSlice(nV);
    const ptrP = readSlice(nP);
    const ptrPass = readSlice(nPass);
    wasm._wasm_init_weights(ptrNnue, ptrV, ptrP, ptrPass);

    const [lo, hi] = randomSeedPair();
    // Default to L6 Boss v2c (id=11)
    wasm._wasm_new_hand(11, 1, lo, hi);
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
      const b = [0, 1, 2, 3].map((i) => BOT_KEY_TO_ID[seats[i]?.bot_key] ?? 11);
      wasm._wasm_set_seats(h[0], b[0], h[1], b[1], h[2], b[2], h[3], b[3]);
      ptr = wasm._wasm_get_state_for(0, 0);
    } else if (path === '/api/new') {
      const botId = body?.keep_seat_bots ? -1 : (BOT_KEY_TO_ID[body?.opponent] ?? 11);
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
