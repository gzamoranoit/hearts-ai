/**
 * utt_worker.js — ES6 Module Web Worker driving utt_wasm.wasm (UTT v6 R16 + Max^n(4)) off the main thread.
 */
import createUTTWasm from './utt_wasm.js';

let M = null;
let ready = false;

function allocTyped(arr) {
  const ptr = M._malloc(arr.byteLength);
  M.HEAPU8.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), ptr);
  return ptr;
}

function callJson(ptr) {
  return JSON.parse(M.UTF8ToString(ptr));
}

async function fetchWeightsWithProgress(url) {
  const cacheName = 'utt-r16-weights-v1';
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(cacheName);
      const cached = await cache.match(url);
      if (cached) {
        self.postMessage({ type: 'load_progress', pct: 95, label: 'Loaded R16 from browser cache...' });
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch (_) { /* ignore cache errors in private mode */ }
  }

  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url} (${resp.status})`);
  const total = Number(resp.headers.get('content-length') || 10220000);
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const pct = Math.min(94, Math.round((loaded / total) * 94));
    self.postMessage({
      type: 'load_progress',
      pct,
      label: `Downloading R16 AI (${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB)...`,
    });
  }

  const out = new Uint8Array(loaded);
  let off = 0;
  for (const ch of chunks) {
    out.set(ch, off);
    off += ch.byteLength;
  }

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(cacheName);
      await cache.put(url, new Response(out.buffer.slice(0), {
        headers: { 'Content-Type': 'application/octet-stream' },
      }));
    } catch (_) { /* ignore */ }
  }
  return out;
}

function applyRules(r) {
  const cv = new Float32Array(52);
  for (let c = 0; c < 52; c++) cv[c] = Number(r.card_val?.[c] || 0);

  const cp = new Uint8Array(52);
  for (let c = 0; c < 52; c++) cp[c] = Number(r.card_power?.[c] ?? (c % 13));

  const ip = new Int32Array([
    r.trump_suit ?? -1,
    r.broken_suit ?? -1,
    r.forced_opening_card ?? -1,
    r.trump_indicator_card ?? -1,
    r.num_players ?? 4,
    r.hand_size ?? 13,
    r.must_trump_if_void ? 1 : 0,
    r.must_overtrump ? 1 : 0,
    r.first_trick_no_penalty ? 1 : 0,
    r.team_mode ? 1 : 0,
    r.moon_mode ? 1 : 0,
    r.pass_count ?? 0,
    r.pass_direction ?? 0,
    r.screw_dealer ? 1 : 0,
  ]);
  const fp = new Float32Array([
    Number(r.trick_val || 0),
    Number(r.reward_scale || 0),
  ]);

  const clo = new Uint32Array(4);
  const chi = new Uint32Array(4);
  const ci = new Int32Array(12);
  const cf = new Float32Array(20);
  const clauses = r.clauses || [];
  for (let k = 0; k < Math.min(4, clauses.length); k++) {
    const cl = clauses[k] || {};
    clo[k] = (cl.mask_lo ?? 0) >>> 0;
    chi[k] = (cl.mask_hi ?? 0) >>> 0;
    ci[k * 3 + 0] = cl.type ?? 0;
    ci[k * 3 + 1] = cl.threshold ?? 0;
    ci[k * 3 + 2] = cl.is_mult ? 1 : 0;
    cf[k * 5 + 0] = Number(cl.value || 0);
    cf[k * 5 + 1] = Number(cl.per_trick || 0);
    cf[k * 5 + 2] = Number(cl.penalty_per_off || 0);
    cf[k * 5 + 3] = Number(cl.bag_or_nil || 0);
    cf[k * 5 + 4] = Number(cl.bag_penalty || 0);
  }

  const ptrs = [cv, cp, ip, fp, clo, chi, ci, cf].map(allocTyped);
  const ok = M._utt_set_rules(...ptrs);
  for (const p of ptrs) M._free(p);
  if (!ok) throw new Error('utt_set_rules failed');
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      self.postMessage({ type: 'load_progress', pct: 5, label: 'Initializing WebAssembly engine...' });
      M = await createUTTWasm();
      const weights = await fetchWeightsWithProgress(msg.weightsUrl || './utt_r16_weights.bin');
      self.postMessage({ type: 'load_progress', pct: 98, label: 'Loading R16 weights into Wasm...' });
      const wPtr = M._malloc(weights.byteLength);
      M.HEAPU8.set(weights, wPtr);
      const ok = M._utt_init_weights(wPtr, weights.byteLength);
      M._free(wPtr);
      if (!ok) throw new Error('utt_init_weights rejected weights file');
      ready = true;
      self.postMessage({ type: 'ready', bytes: weights.byteLength });
      return;
    }

    if (!ready) throw new Error('Worker not initialized');

    if (msg.type === 'set_seats') {
      const ih = new Int32Array([0, 1, 2, 3].map((i) => (msg.isHuman?.[i] ? 1 : 0)));
      const bs = new Int32Array([0, 1, 2, 3].map((i) => (msg.botSolver?.[i] ? 1 : 0)));
      const p1 = allocTyped(ih), p2 = allocTyped(bs);
      M._utt_set_seats(p1, p2);
      M._free(p1); M._free(p2);
      const state = callJson(M._utt_get_state_for(msg.viewerSeat ?? 0));
      self.postMessage({ type: 'state', id: msg.id, state });
      return;
    }

    if (msg.type === 'state_for') {
      const state = callJson(M._utt_get_state_for(msg.seat ?? 0));
      self.postMessage({ type: 'state', id: msg.id, state });
      return;
    }

    if (msg.type === 'new_hand') {
      applyRules(msg.rules);
      const seedLo = (msg.seedLo ?? (Math.random() * 0xffffffff)) >>> 0;
      const seedHi = (msg.seedHi ?? (Math.random() * 0xffffffff)) >>> 0;
      const starter = msg.starter ?? 0;
      const viewerSeat = msg.viewerSeat ?? msg.humanSeat ?? 0;
      const useEndgame = msg.useEndgame === undefined ? -1 : (msg.useEndgame ? 1 : 0);
      const state = callJson(M._utt_new_hand(seedLo, seedHi, starter, viewerSeat, useEndgame));
      self.postMessage({ type: 'state', id: msg.id, state });
      return;
    }

    if (msg.type === 'submit_pass') {
      const seat = msg.seat ?? 0;
      const cards = new Int32Array(msg.cards);
      const p = allocTyped(cards);
      const t0 = performance.now();
      const state = callJson(M._utt_submit_pass_for(seat, p, cards.length));
      M._free(p);
      self.postMessage({ type: 'state', id: msg.id, state, ms: Math.round(performance.now() - t0) });
      return;
    }

    if (msg.type === 'submit_bid') {
      const seat = msg.seat ?? 0;
      const state = callJson(M._utt_submit_bid_for(seat, msg.bid | 0));
      self.postMessage({ type: 'state', id: msg.id, state });
      return;
    }

    if (msg.type === 'submit_play') {
      const seat = msg.seat ?? 0;
      const state = callJson(M._utt_submit_play_for(seat, msg.card | 0));
      self.postMessage({ type: 'state', id: msg.id, state });
      return;
    }

    if (msg.type === 'step_bot') {
      const rLo = (msg.rngLo ?? (Math.random() * 0xffffffff)) >>> 0;
      const rHi = (msg.rngHi ?? (Math.random() * 0xffffffff)) >>> 0;
      const t0 = performance.now();
      const state = callJson(M._utt_step_bot(rLo, rHi));
      self.postMessage({ type: 'state', id: msg.id, state, ms: Math.round(performance.now() - t0) });
      return;
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: msg.id, error: String(err?.message || err) });
  }
};
