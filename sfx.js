/* =====================================================================
   Trick-Taking Arena — sound effects
   Recorded clips: cards from Kenney's CC0 "Casino Audio" pack, and two for the moon
   (see sfx/LICENSE.txt), played through the Web Audio API.
   Shared by index.html and universal.html.

   window.ArenaSFX.play(name, { delay })   play a named sound
   window.ArenaSFX.muted                    current mute state (persisted)
   window.ArenaSFX.setMuted(bool)

   A <button id="sfx-toggle"> anywhere on the page is wired up as the
   mute switch automatically.
   ===================================================================== */
(() => {
  "use strict";

  const STORAGE_KEY = "trick_arena_sfx_muted_v1";
  const BASE = new URL("./sfx/", document.currentScript?.src || location.href);
  const MASTER = 0.9;

  // Three sounds of cards, and two for shooting the moon (moments.js): everything else the pages ask for stays silent.
  const CLIPS = { place: ["card-place"], deal: ["card-deal"], shuffle: ["shuffle"], gunshot: ["gunshot"], moonbreak: ["moon-break"] };

  let ctx = null;
  let master = null;
  const raw = new Map();      // clip name -> Promise<ArrayBuffer>
  const buffers = new Map();  // clip name -> AudioBuffer
  let muted = false;
  try { muted = localStorage.getItem(STORAGE_KEY) === "1"; } catch { /* private mode */ }

  /* ---------- loading ---------- */

  function fetchAll() {
    for (const names of Object.values(CLIPS)) {
      for (const n of names) {
        if (raw.has(n)) continue;
        raw.set(n, fetch(new URL(`${n}.mp3`, BASE)).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null));
      }
    }
  }

  function decodeAll() {
    for (const [n, p] of raw) {
      if (buffers.has(n)) continue;
      p.then((ab) => {
        if (!ab || buffers.has(n)) return;
        // decodeAudioData detaches its input, so hand it a copy
        ctx.decodeAudioData(ab.slice(0)).then((buf) => buffers.set(n, buf)).catch(() => {});
      });
    }
  }

  // ~70 KB of clips: prefetch quietly once the page has settled.
  const idle = window.requestIdleCallback || ((fn) => setTimeout(fn, 1200));
  if (document.readyState === "complete") idle(fetchAll);
  else window.addEventListener("load", () => idle(fetchAll), { once: true });

  /* Browsers only allow audio after a user gesture: create lazily. */
  function audio() {
    if (ctx) {
      if (ctx.state === "suspended") ctx.resume();
      return ctx;
    }
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    ctx = new AC();
    master = ctx.createGain();
    master.gain.value = MASTER;
    master.connect(ctx.destination);
    fetchAll();
    decodeAll();
    return ctx;
  }

  for (const ev of ["pointerdown", "keydown", "touchstart"]) {
    window.addEventListener(ev, () => { if (!muted) audio(); }, { capture: true, passive: true });
  }

  /* ---------- playback ---------- */

  const lastVariant = new Map();

  // Pick a variant of a clip group, never the same one twice in a row.
  function pick(group) {
    const names = CLIPS[group];
    if (names.length === 1) return names[0];
    let i;
    do { i = Math.floor(Math.random() * names.length); } while (names.length > 1 && i === lastVariant.get(group));
    lastVariant.set(group, i);
    return names[i];
  }

  // Schedule one clip, exactly as auditioned in the Sound Lab.
  function clip(t, group, { gain = 1, at = 0 } = {}) {
    const buf = buffers.get(pick(group));
    if (!buf) return;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const g = ctx.createGain();
    g.gain.value = gain;
    src.connect(g).connect(master);
    src.start(t + at);
  }

  const SOUNDS = {
    // a card lands on the table
    card: (t) => clip(t, "place"),
    // a new hand is dealt: five quick cards
    deal: (t) => { for (let i = 0; i < 5; i++) clip(t, "deal", { at: i * 0.085 }); },
    // "roll random rules" in the builder
    shuffle: (t) => clip(t, "shuffle"),
    // somebody shoots the moon, and hits it
    gunshot: (t) => clip(t, "gunshot"),
    moonbreak: (t) => clip(t, "moonbreak"),
  };

  /* Throttle identical sounds so bursts (e.g. re-renders) don't stack. */
  const lastPlayed = new Map();

  function play(name, { delay = 0 } = {}) {
    if (muted) return;
    const fn = SOUNDS[name];
    if (!fn) return;
    const c = audio();
    if (!c || c.state === "closed") return;
    const now = performance.now();
    if (now - (lastPlayed.get(name) || 0) < 45) return;
    lastPlayed.set(name, now);
    try { fn(c.currentTime + 0.005 + delay); } catch { /* never let audio break the game */ }
  }

  /* ---------- mute switch ---------- */

  const ICON_ON = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z" fill="currentColor" stroke="none"/><path d="M15.5 9a4 4 0 0 1 0 6"/><path d="M18 6.5a7.5 7.5 0 0 1 0 11"/></svg>';
  const ICON_OFF = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z" fill="currentColor" stroke="none"/><path d="M16 9.5l5 5M21 9.5l-5 5"/></svg>';

  function paintToggle() {
    const btn = document.getElementById("sfx-toggle");
    if (!btn) return;
    btn.innerHTML = muted ? ICON_OFF : ICON_ON;
    btn.setAttribute("aria-pressed", muted ? "false" : "true");
    btn.setAttribute("aria-label", muted ? "Sound off" : "Sound on");
    btn.title = muted ? "Sound off — click to turn on" : "Sound on — click to mute";
    btn.classList.toggle("is-muted", muted);
  }

  function setMuted(v) {
    muted = Boolean(v);
    try { localStorage.setItem(STORAGE_KEY, muted ? "1" : "0"); } catch { /* ignore */ }
    paintToggle();
    if (!muted) audio();
  }

  function wire() {
    const btn = document.getElementById("sfx-toggle");
    if (!btn || btn._sfxWired) return;
    btn._sfxWired = true;
    btn.addEventListener("click", () => setMuted(!muted));
    paintToggle();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wire);
  else wire();

  window.ArenaSFX = {
    play,
    setMuted,
    get muted() { return muted; },
    get loaded() { return buffers.size; },
    sounds: Object.keys(SOUNDS),
  };
})();
