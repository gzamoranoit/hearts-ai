/* =====================================================================
   Trick-Taking Arena: signature moments
   Like the screen over a bowling lane: it never guesses, it only celebrates
   what has just happened. Hearts only. The rules for what counts are in
   Moments.of; the pictures belong to "Hands on the Table".

     gift   the queen of spades lands on somebody else
     own    somebody wins the trick with their own queen in it
     moon   one player has taken all 26 points
   ===================================================================== */
(() => {
  "use strict";

  const QUEEN = 36, ALL = 26, NEAR = 9;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const RADS = Math.PI / 180, turn = (r) => [Math.cos(r * RADS), Math.sin(r * RADS)];

  /* ---------- what happened ---------- */

  // Taking the queen is only certainly bad once somebody else has points too: until then it may be the start of a moon.
  function of(snap) {
    const trick = snap?.last_completed_trick, to = snap?.last_trick_winner;
    if (!snap?.trick_just_finished || !trick || to === null) return null;
    const worth = trick.reduce((n, { card: c }) => n + (c.suit === 3 ? 1 : c.id === QUEEN ? 13 : 0), 0);
    if (!worth) return null;
    if (snap.scores[to] === ALL) return { kind: "moon", from: to, to };
    const queen = trick.find((e) => e.card.id === QUEEN), others = snap.scores.map((s, p) => (p === to ? 0 : s));
    if (!queen || !others.some(Boolean)) return null;
    // One player had nearly everything, and this trick stopped them. Taking the queen was no accident.
    if (snap.scores[to] === worth && others.filter(Boolean).length === 1 && Math.max(...others) >= NEAR) return null;
    return { kind: queen.player === to ? "own" : "gift", from: queen.player, to };
  }

  /* ---------- the cast ---------- */

  const INK = "#15111d", CREAM = "#f4e6cb", HOT = "#e23a2c", WINE = "#8f1626", AMBER = "#f2a33a";
  // Each seat's backdrop is the colour its own arm stands out on; then the colour of words on it.
  const FIELD = [[CREAM, INK], [AMBER, INK], [HOT, CREAM], ["#0d4650", CREAM]];
  const SIDE = [[0, 1], [-1, 0], [0, -1], [1, 0]], AIM = [0, 0, 90, 180];

  const BOW = `<svg class="mo-svg" viewBox="-64 -89.6 128 179.2"><path d="M-6-14C-26-52-66-46-62-18C-59 4-26 6-6-6Z" fill="${HOT}"/><path d="M-6-10C-24-26-44-28-46-18C-46-8-24-4-6-6Z" fill="${WINE}"/><path d="M6-14C26-52 66-46 62-18C59 4 26 6 6-6Z" fill="${HOT}"/><path d="M6-10C24-26 44-28 46-18C46-8 24-4 6-6Z" fill="${WINE}"/><path d="M-6-4L-34 44L-20 40L-14 54L4 0Z" fill="${WINE}"/><path d="M6-4L34 44L20 40L14 54L-4 0Z" fill="${HOT}"/><rect x="-12" y="-21" width="24" height="24" rx="6" fill="#ff6a55"/><path d="M-4-20V2M4-20V2" stroke="${WINE}" stroke-width="2.500"/></svg>`;
  const BAND = `<svg class="mo-svg" viewBox="-64 -89.6 128 179.2"><path d="M-9-89.600H9V89.600H-9ZM-64-18H64V0H-64Z" fill="${HOT}"/><path d="M3-89.600H9V89.600H3ZM-64-5H64V0H-64Z" fill="${WINE}"/></svg>`;
  const star = (n, a, b) => `M${[...Array(n * 2)].map((_, i) => { const r = i % 2 ? b : a * (1 - (i % 3) * 0.09), [x, y] = turn((i * 180) / n - 90); return `${(x * r).toFixed(1)} ${(y * r).toFixed(1)}`; }).join("L")}Z`;
  const burst = (fill) => `<svg class="mo-svg" viewBox="-100 -100 200 200"><path d="${star(13, 100, 66)}" fill="${fill}"/></svg>`;
  const HEART = "M0 38C-14 22-44 6-44-16C-44-32-32-42-20-42C-10-42-3-36 0-28C3-36 10-42 20-42C32-42 44-32 44-16C44 6 14 22 0 38Z";
  const MOON = `<svg class="mo-svg" viewBox="-100 -100 200 200"><circle r="100" fill="#fff1cf"/><path d="M22-97.500A100 100 0 1 1-78 62.600A112 112 0 0 0 22-97.500Z" fill="#e2c48e"/><g fill="#d3ae74"><circle cx="-42" cy="-34" r="17"/><circle cx="-8" cy="14" r="9"/><circle cx="-58" cy="16" r="8"/><circle cx="2" cy="-62" r="8"/></g><g fill="#c1945a"><circle cx="38" cy="44" r="21"/><circle cx="62" cy="-8" r="11"/><circle cx="-4" cy="72" r="10"/></g><g fill="#fff7e2"><path d="M-42-17A17 17 0 0 1-59-34A20 20 0 0 0-42-17ZM-8 23A9 9 0 0 1-17 14A11 11 0 0 0-8 23Z"/></g></svg>`;

  /* ---------- the stage ---------- */

  let on = null, last = {};

  function pickLine(kind, lines) {      // never the same line twice running
    let i = Math.floor(Math.random() * lines.length);
    if (i === last[kind]) i = (i + 1) % lines.length;
    last[kind] = i;
    return window.Lang ? Lang.t(lines[i]) : lines[i];
  }

  const FAINT = 0.0019;      // less than half a step of any colour on the screen

  class Stage {
    constructor(main, S, front) {
      this.w = main.clientWidth; this.h = front ? main.clientHeight : S; this.all = main.clientHeight;
      this.small = this.w < 640;
      this.el = document.createElement("div");
      this.el.className = `mo${front ? " front" : ""}`;
      this.el.setAttribute("aria-hidden", "true");
      this.el.translate = false;
      this.runs = []; this.wraps = [];
      this.C = Math.min(this.w * (this.small ? 0.36 : 0.2), this.h * 0.36);      // the width of the big card
      this.k = this.C / 120;
      this.set = document.createElement("div");
      this.set.className = "mo-w";
      this.el.append(this.set);
      this.main = main;
      if (front) {      // over the table, not on it: the table itself is what the camera moves
        for (const [name, cls] of [["low", "mo"], ["light", "mo over"]]) {      // on the table; and the light that falls on all of it
          const e = this[name] = document.createElement("div");
          e.className = cls; e.translate = false; e.setAttribute("aria-hidden", "true");
          main.append(e);
        }
        Object.assign(this.el.style, { inset: "auto", left: `${main.offsetLeft}px`, top: `${main.offsetTop}px`, width: `${this.w}px`, height: `${this.all}px` });
        document.body.append(this.el);
      } else main.append(this.el);
    }

    // A piece of the picture: placed by its middle, moved by its own animations, and carried off by its wrapper.
    add(html, { x = 0, y = 0, w = 0, h = w, cls = "", off = [0, 0] } = {}) {
      const wrap = document.createElement("div"), el = document.createElement("div");
      wrap.className = "mo-w"; el.className = `mo-p ${cls}`; el.innerHTML = html;
      Object.assign(el.style, { left: `${x - w / 2}px`, top: `${y - h / 2}px`, width: `${w}px`, height: `${h}px` });
      wrap.append(el);
      if (this.host) this.host.append(wrap); else { this.set.append(wrap); this.wraps.push([wrap, off]); }
      return el;
    }
    go(el, frames, at, ms, easing = "cubic-bezier(0.2, 0.9, 0.3, 1)") {
      const a = el.animate(frames, { delay: at, duration: ms, easing, fill: "both" });
      a.pause();
      a.persist?.();      // browsers drop a finished move once a later one covers it, even one that only adds to it
      this.runs.push(a);
      return a;
    }

    // One curve from beginning to end: f says where it is after so many ms.
    track(el, at, ms, f, late = ms) {      // after `late` it only drifts, and needs few steps
      const when = [];
      for (let t = 0; t < ms; t += t < late ? 12 : 60) when.push(t);
      const frames = [...when, ms].map((t) => { const v = f(t); return { ...(typeof v === "string" ? { transform: v } : { ...v, opacity: Math.max(FAINT, v.opacity) }), offset: t / ms }; });
      return this.go(el, frames, at, ms, "linear");
    }

    // seen only between one moment and another; for the moon it is drawn all along, too faint to see, so that nobody waits for it
    during(el, from, to = 1e4) { return this.go(el, [{ opacity: this.low ? FAINT : 0, offset: 0 }, ...(this.low ? [{ opacity: FAINT, offset: from / 1e4 }] : [{ opacity: 0, offset: from / 1e4 }]), { opacity: 1, offset: from / 1e4 }, { opacity: 1, offset: to / 1e4 }, { opacity: 0, offset: to / 1e4 }, { opacity: 0, offset: 1 }], 0, 1e4, "linear"); }
    plus(...a) { const run = this.go(...a); run.effect.composite = "add"; return run; }      // on top of whatever else it is doing

    plate(color, normal, at) {      // half the world, up to a line through the middle; or all of it
      const D = Math.hypot(this.w, this.all) * 1.4, [nx, ny] = normal.n, a = Math.atan2(ny, nx) / RADS;
      const el = this.add("", { off: normal.off });
      Object.assign(el.style, { left: `${normal.x}px`, top: `${normal.y - D}px`, width: `${D}px`, height: `${2 * D}px`, background: color, transformOrigin: "0 50%" });
      this.go(el, [{ transform: `rotate(${a}deg) translateX(${D * 0.85}px)` }, { transform: `rotate(${a}deg) translateX(0)` }], at, 300, "cubic-bezier(0.3, 0.8, 0.3, 1)");
      return el;
    }

    words(text, x, y, wide, size, color, cls = "", tall = this.h * 0.5) {
      const el = this.add(`<b class="${cls}"></b>`, { x, y }), b = el.firstChild;
      b.textContent = text;
      Object.assign(b.style, { color, fontSize: `${size}px`, maxWidth: `${wide}px` });
      const fit = Math.min(1, wide / b.scrollWidth, tall / b.offsetHeight);
      if (fit < 1) b.style.fontSize = `${size * fit}px`;
      return el;
    }

    queen(extra = "") {
      const art = HandsScene.prototype.card({ suit: 2, rank: 10, rank_symbol: "Q", tag: null });
      return `<div class="mo-card tc-face">${art}</div>${extra}`;
    }

    arm(p, pose, off, r = AIM[p]) {      // [behind the card, in front of it]
      return HandsScene.limbs(p, { turn: r, arm: r, size: this.k, pose }).map((g) => () => this.add(`<svg width="1" height="1">${g}</svg>`, { cls: "mo-arm", off }));
    }
    // from the wrist to whatever the fingers hold
    reach(p, r = AIM[p]) { const d = HandsScene.hold(p) * this.k, [a, b] = turn(r); return [a * d, b * d]; }

    // A drawing painted once into a picture, so that however it turns nothing is ever drawn again. rim: a dark line round it.
    print(into, art, [x, y, w, h], { rim = 0, ink = "", fine = 1 } = {}) {
      const z = Math.min(Math.min(2, window.devicePixelRatio || 1) * fine, 3000 / w, 3000 / h), W = Math.ceil(w * z), H = Math.ceil(h * z);
      const make = (cls = "") => { const c = document.createElement("canvas"); c.width = W; c.height = H; c.className = cls; return c; };
      const weave = ["pin", "rib", "hound"].map((n) => document.getElementById(`hands-${n}`)?.outerHTML || "").join("");
      const job = (async () => {
        const img = new Image();
        img.src = `data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="${x} ${y} ${w} ${h}" preserveAspectRatio="none"><defs>${weave}</defs>${art}</svg>`)}`;
        await img.decode();
        await new Promise((go) => setTimeout(go, 0));
        const c = make(), g = c.getContext("2d");
        g.drawImage(img, 0, 0, W, H);
        const dark = make(), d = dark.getContext("2d");
        if (rim || ink) { d.drawImage(c, 0, 0); d.globalCompositeOperation = "source-in"; d.fillStyle = ink || "#0b0710"; d.fillRect(0, 0, W, H); }
        const out = make("mo-print"), o = out.getContext("2d");
        if (rim) for (let i = 0; i < 8; i++) { const [a, b] = turn(i * 45); o.drawImage(dark, a * rim * z, b * rim * z); }
        o.drawImage(ink ? dark : c, 0, 0);
        Object.assign(out.style, { left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px` });
        into.replaceChildren(out);
      })().catch(() => { into.innerHTML = `<svg width="1" height="1">${art}</svg>`; });
      (this.jobs ??= []).push(job);
      return into;
    }

    // Painted, handed over, and the browser back to its even pace: four quiet frames running, or half a second.
    ready() {
      return new Promise((go) => {
        let last = 0, calm = 0;
        const end = performance.now() + (this.jobs ? 500 : 0), look = (now) => {
          calm = last && now - last < 25 ? calm + 1 : 0; last = now;
          if (calm >= (this.jobs ? 4 : 1) || now > end + 40) go(); else requestAnimationFrame(look);
        };
        requestAnimationFrame(look);
      });
    }
    // Everything is built and painted while the trick is still being read; after that pause it only has to move.
    async run(ms, rate, after, started) {
      const wait = new Promise((go) => { this.leave = () => { this.gone = true; go(); }; setTimeout(go, after); });
      this.rate = rate;
      await Promise.race([Promise.all(this.jobs || []), new Promise((go) => setTimeout(go, 1500))]);
      await wait;
      await this.ready();
      if (this.gone) return;
      this.began = performance.now();
      started();
      for (const a of this.runs) { a.playbackRate = rate; a.play(); }
      await new Promise((go) => { this.leave = go; this.timer = setTimeout(go, ms / rate); });
      clearTimeout(this.timer);
    }
    // Moves of the camera are moves of the whole table, about a point on it.
    camera([x, y], ms, f) {
      this.main.style.transformOrigin = `${x}px ${y}px`;
      this.cam = this.track(this.main, 0, ms, f);
    }
    // Your own cards, out of the way and back. The table moves them by transform; this goes on top of that.
    lay(e, ms, f) {
      const n = Math.ceil(ms / 24), a = e.animate([...Array(n + 1)].map((_, i) => ({ translate: `0 ${f((i / n) * ms).toFixed(1)}px` })), { duration: ms, fill: "both" });
      a.pause(); this.runs.push(a); (this.laid ??= []).push([e, a]);
    }
    // Back to how it was, from wherever it is.
    level(ms) {
      for (const [e, a] of this.laid || []) {
        const now = getComputedStyle(e).translate;
        a.cancel();
        if (ms && e.isConnected && now !== "none" && !/^0px( 0px)?$/.test(now)) e.animate([{ translate: now }, { translate: "0 0" }], { duration: ms, easing: "cubic-bezier(0.3, 0, 0.1, 1)" });
      }
      this.laid = null;
      if (!this.cam) return;
      const now = getComputedStyle(this.main).transform, { main } = this;
      this.cam.cancel(); this.cam = null;
      const done = () => { main.style.transformOrigin = ""; };
      if (ms) main.animate([{ transform: now }, { transform: "none" }], { duration: ms, easing: "cubic-bezier(0.3, 0, 0.1, 1)" }).finished.then(done, done); else done();
    }
    async exit() {
      if (!this.began) { this.level(0); this.main.style.transformOrigin = ""; this.low?.remove(); this.light?.remove(); return this.el.remove(); }
      if (this.low) {
        const early = (performance.now() - this.began) * this.rate < this.whip, ms = (early ? 280 : 780) / this.rate;
        this.calm?.();
        this.level(ms);
        const go = (el, to, easing) => el.animate(to, { duration: ms, easing, fill: "forwards" }).finished.catch(() => {});
        await Promise.all([go(this.el, early ? { opacity: [1, 0] } : { transform: ["none", `translate(0, ${-this.all * 1.02}px)`] }, "cubic-bezier(0.3, 0, 0.1, 1)"), go(this.low, { opacity: [1, 0] }, "linear"), go(this.light, early ? { opacity: [1, 0] } : [{ opacity: 1 }, { opacity: 1, offset: 0.36, easing: "cubic-bezier(0.4, 0, 0.5, 1)" }, { opacity: 0 }], "linear")]);
        this.low.remove(); this.light.remove();
        return this.el.remove();
      }
      const ms = 260;
      const D = Math.max(this.w, this.all) * 1.2;
      await Promise.all(this.wraps.map(([el, [x, y]]) => el.animate([{ transform: "none" }, { transform: `translate(${x * D}px, ${y * D}px)` }], { duration: ms / this.rate, easing: "cubic-bezier(0.6, 0, 0.9, 0.5)", fill: "forwards" }).finished.catch(() => {})));
      this.el.remove();
    }
  }

  const at = (x, y, r = 0, s = 1) => ({ transform: `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) rotate(${r}deg) scale(${s})` });
  const unit = ([x, y]) => { const d = Math.hypot(x, y) || 1; return [x / d, y / d]; };

  function shudder(s, t, amp = 9, more = false) {
    s[more ? "plus" : "go"](s.set, [0, 1, -0.8, 0.5, -0.25, 0].map((v) => ({ transform: `translate(${v * amp}px, ${-Math.abs(v) * amp * 0.7}px)` })), t, 260, "ease-out");
  }

  /* ---------- the gift: a parcel with a bow, pushed across the line ---------- */

  function gift(s, { from, to }) {
    const { w, h, C, k } = s, flat = (p) => p % 2 === 1;
    // the middle of each half
    const spot = (p, q) => {
      if (flat(p) === flat(q)) return flat(p) ? [w * (p === 1 ? 0.25 : 0.75), h * 0.52] : [w * 0.5, h * (p === 2 ? 0.26 : 0.76)];
      return flat(p) ? [w * (p === 1 ? 0.27 : 0.73), h * (q === 2 ? 0.72 : 0.3)] : [w * (q === 1 ? 0.7 : 0.3), h * (p === 2 ? 0.3 : 0.72)];
    };
    const G = spot(from, to), T = spot(to, from), mid = { x: w / 2, y: h / 2 };
    const seam = flat(from) && flat(to) ? [h * (s.small ? 0.5 : 0.16), h] : !flat(from) && !flat(to) ? [w, -w * 0.09] : [w * Math.sign(T[1] - G[1]) * -Math.sign(T[0] - G[0]), h];
    let n = unit([seam[1], -seam[0]]);
    if (n[0] * (T[0] - G[0]) + n[1] * (T[1] - G[1]) < 0) n = [-n[0], -n[1]];
    const back = [-n[0], -n[1]], [fA, inkA] = FIELD[from], [fB] = FIELD[to];
    s.plate(fA, { ...mid, n: back, off: back }, 0);
    s.plate(fB, { ...mid, n, off: n }, 50);

    const line = pickLine("gift", [to ? "For you, NAME!" : "All yours!", "No returns!", from ? "With love, NAME" : "With love!"].map((t, i) => t.replace("NAME", s.names[i ? from : to])));
    const boom = s.add(burst(to ? CREAM : HOT), { x: T[0], y: T[1], w: C * (s.small ? 1.95 : 2.3), off: n });
    const tight = s.small && flat(from) && flat(to), spotT = tight ? (from === 1 ? [w * 0.35, h * 0.86] : [w * 0.65, h * 0.15]) : s.small && flat(from) !== flat(to) ? [G[0], G[1] + (G[1] > h / 2 ? 0.08 : -0.06) * h] : G;
    const title = s.words(line, ...spotT, w * (tight ? 0.6 : s.small ? 0.52 : 0.4), s.small ? w * 0.13 : Math.min(w * 0.115, h * 0.19), inkA, "", h * (tight ? 0.24 : 0.5));

    const [dx, dy] = SIDE[from], out = Math.max(w, h) * 0.9, A = [G[0] + (T[0] - G[0]) * 0.12, G[1] + (T[1] - G[1]) * 0.12], P = [G[0] + (T[0] - G[0]) * 0.6, G[1] + (T[1] - G[1]) * 0.6];
    const giver = from ? s.arm(from, "carry", back) : null, taker = to ? s.arm(to, "good", n) : null;
    const place = (parts, frames, t, ms, e) => parts.forEach((el) => s.go(el, frames, t, ms, e));
    const under = [], over = [];
    if (taker) { const a = taker[0](), b = taker[1](); under.push(a, b); }
    if (giver) over.push(giver[0]());
    const tilt = [-7, -10, 8, 10][from], card = s.add(s.queen(`<div class="mo-band">${BAND}</div><div class="mo-bow">${BOW}</div>`), { w: C, h: C * 1.4, off: n });
    if (giver) over.push(giver[1]());

    s.go(card, [{ ...at(A[0] + dx * out, A[1] + dy * out, tilt * 2), offset: 0, easing: "cubic-bezier(0.15, 0.85, 0.3, 1.12)" }, { ...at(...A, tilt), offset: 0.5, easing: "ease-in-out" }, { ...at(A[0] + dx * C * 0.24, A[1] + dy * C * 0.24, tilt * 1.6), offset: 0.74, easing: "cubic-bezier(0.6, 0, 1, 0.7)" }, { ...at(...T, 6, 1.16), offset: 1 }], 160, 620, "linear");
    s.go(card, [{ transform: "translate(0, 0) scale(1)" }, { transform: "translate(0, 0) scale(0.88)" }], 780, 170);
    s.runs.at(-1).effect.composite = "add";
    if (giver) {
      const [rx, ry] = s.reach(from), J = ([x, y]) => [x - rx, y - ry];
      place(over, [{ ...at(...J([A[0] + dx * out, A[1] + dy * out])), offset: 0, easing: "cubic-bezier(0.15, 0.85, 0.3, 1.12)" }, { ...at(...J(A)), offset: 0.365, easing: "ease-in-out" }, { ...at(...J([A[0] + dx * C * 0.24, A[1] + dy * C * 0.24])), offset: 0.54, easing: "cubic-bezier(0.6, 0, 1, 0.8)" }, { ...at(...J(P)), offset: 0.71, easing: "ease-in" }, { ...at(...J([G[0] + dx * out * 1.1, G[1] + dy * out * 1.1])), offset: 1 }], 160, 850, "linear");
    }
    if (taker) {
      const [ux, uy] = SIDE[to], [rx, ry] = s.reach(to), q = 0.47, H = [T[0] - rx * q, T[1] - ry * q], shove = C * 0.2;
      place(under, [at(H[0] + ux * out, H[1] + uy * out), at(...H)], 260, 360, "cubic-bezier(0.2, 0.9, 0.3, 1.1)");
      place(under, [[0, 0], [shove, 5], [shove * 0.35, -4], [shove * 0.6, 2], [shove * 0.45, 0]].map(([v, r]) => at(ux * v, uy * v, r)), 780, 420, "ease-out");
      for (const a of s.runs.slice(-under.length)) a.effect.composite = "add";
    }
    const N = 780, band = card.querySelector(".mo-band"), bow = card.querySelector(".mo-bow");
    s.go(boom, [{ transform: "scale(0) rotate(-20deg)" }, { transform: "scale(1.12) rotate(6deg)", offset: 0.6 }, { transform: "scale(1) rotate(2deg)" }], N - 20, 260);
    s.go(bow, [{ transform: "none", opacity: 1 }, { transform: `translate(${C * 0.2}px, ${-C * 1.3}px) rotate(70deg) scale(1.2)`, opacity: 1, offset: 0.7 }, { transform: `translate(${C * 0.35}px, ${-C * 1.2}px) rotate(120deg) scale(1.1)`, opacity: 0 }], N, 460, "cubic-bezier(0.1, 0.7, 0.4, 1)");
    s.go(band, [{ transform: "none", opacity: 1 }, { transform: "scale(1.5) rotate(18deg)", opacity: 0 }], N, 170, "ease-out");
    for (let i = 0; i < 12; i++) {      // the wrapping goes everywhere
      const [x, y] = turn(i * 30 + 10), d = C * (1.15 + (i % 3) * 0.3), e = s.add("", { x: T[0], y: T[1], w: C * (0.07 + (i % 2) * 0.04), h: C * 0.2, off: n });
      e.style.background = [HOT, "#ff6a55", WINE, AMBER][i % 4];
      s.go(e, [{ transform: "translate(0, 0) scale(0)" }, { transform: `translate(${x * d}px, ${y * d}px) rotate(${i * 80}deg) scale(1)`, offset: 0.4, easing: "ease-in" }, { transform: `translate(${x * d * 1.15}px, ${y * d * 1.15 + C * 0.7}px) rotate(${i * 80 + 160}deg) scale(0)` }], N, 720, "cubic-bezier(0, 0.8, 0.3, 1)");
    }
    s.go(title, [{ transform: "scale(0) rotate(-14deg)" }, { transform: "scale(1.12) rotate(-5deg)", offset: 0.65 }, { transform: "scale(1) rotate(-4deg)" }], N + 90, 260);
    // the price, on the side of the card that has room
    const px = Math.min(w - C * 0.64, T[0] + (T[0] > w / 2 && flat(to) ? -1 : 1) * C * (s.small ? 0.62 : 0.86)), side = s.words("+13", px, T[1] + C * (tight && from === 1 ? -0.56 : 0.52), C * 1.2, C * 0.62, to ? HOT : CREAM, "mo-price");
    s.wraps.at(-1)[1] = n;
    s.wraps.find(([e]) => e.contains(title))[1] = back;
    s.go(side, [{ transform: "scale(0) rotate(20deg)" }, { transform: "scale(1.25) rotate(-8deg)", offset: 0.6 }, { transform: "scale(1) rotate(-5deg)" }], N + 60, 280);
    shudder(s, N);
    return { covered: 380, hits: [[N]], ms: 1560 };
  }

  /* ---------- the own goal: good riddance... and then a shadow ---------- */

  // cracks in the table, running out from under something heavy
  const cracks = (fill) => `<svg class="mo-svg" viewBox="-100 -100 200 200">${[...Array(11)].map((_, i) => {
    const a = i * 32.7 + (i % 3) * 7, L = 74 + ((i * 37) % 26), pts = [[30, 5], [L * 0.52, 3.2 + (i % 2)], [L * 0.7, 2], [L, 0]], z = i % 2 ? 5 : -5;
    const up = pts.map(([d, o], k) => `${d.toFixed(1)} ${(-o + (k === 1 ? z : k === 2 ? -z * 0.7 : 0)).toFixed(1)}`), dn = pts.slice(0, 3).reverse().map(([d, o], k) => `${d.toFixed(1)} ${(o + (k === 1 ? z : k === 0 ? -z * 0.7 : 0)).toFixed(1)}`);
    return `<path d="M${[...up, ...dn].join("L")}Z" transform="rotate(${a})" fill="${fill}"/>`;
  }).join("")}</svg>`;

  function own(s, { from }) {
    const { w, h, C } = s, [fill, ink] = FIELD[from], [dx, dy] = SIDE[from], side = from % 2 === 1, off = [dx, dy], one = { opacity: 1 }, none = { opacity: 0 };
    s.plate(fill, { x: w / 2 - dx * w * 0.8, y: s.all / 2 - dy * s.all * 0.8, n: [dx, dy], off }, 0);
    const G = Math.min((h * (s.small ? 0.7 : 0.9)) / 1.4, w * (s.small ? 0.56 : 0.32));                  // the queen, when she returns
    const H = s.small ? (side ? [w * (from === 1 ? 0.36 : 0.64), h * 0.6] : [w * 0.5, h * (from === 2 ? 0.4 : 0.62)]) : [w * (from === 3 ? 0.68 : 0.32), h * (from === 2 ? 0.47 : 0.52)];
    const AWAY = 330, SHADE = 1000, N = 1520, far = Math.max(w, h);

    const crack = s.add(cracks(ink), { x: H[0], y: H[1], w: G * (s.small ? 2.5 : 2.6), off });
    // the hand lies so that its fingertips will stick out from under
    const q = [0, 168, 186, 150][from] * s.k - G * (side ? 0.5 : 0.7), J = [H[0] + dx * q, H[1] + dy * q];
    const hand = (pose) => s.add(`<svg width="1" height="1">${HandsScene.limbs(from, { turn: AIM[from], arm: AIM[from], size: s.k, pose }).join("")}</svg>`, { cls: "mo-arm", off });
    const calmHand = from ? hand("rest") : null, wide = from ? hand("good") : null, arms = from ? [calmHand, wide] : [];
    const thrown = s.add(s.queen(), { w: C, h: C * 1.4, off });
    const shade = s.add("", { x: H[0], y: H[1], w: G, h: G * 1.4, cls: "mo-shade", off });
    const big = s.add(s.queen(), { x: H[0], y: H[1], w: G, h: G * 1.4, off });

    // tossed over the shoulder
    const X = [H[0] - dx * C * 0.5, H[1] - dy * C * 0.5];
    s.go(thrown, [{ ...at(H[0] + dx * far, H[1] + dy * far, 0), offset: 0, easing: "cubic-bezier(0.2, 0.9, 0.3, 1)" }, { ...at(...X, -8), offset: 0.36, easing: "ease-in-out" }, { ...at(X[0] + dx * C * 0.3, X[1] + dy * C * 0.3, -22), offset: 0.5, easing: "cubic-bezier(0.5, 0, 0.9, 0.6)" }, { ...at(X[0] - dx * far * 1.2, X[1] - dy * far * 1.2, 700), offset: 1 }], 60, 680, "linear");
    for (const el of arms) {
      s.go(el, [at(J[0] + dx * far, J[1] + dy * far), at(...J)], 60, 245, "cubic-bezier(0.2, 0.9, 0.3, 1)");
      s.plus(el, [[0, 0], [0.3, 3], [-0.75, -6], [0, 0]].map(([v, r]) => at(dx * v * C, dy * v * C, r)), AWAY, 380, "ease-in-out");
    }
    if (from) {
      s.go(wide, [one, one, none, none, one, one].map((o, i) => ({ ...o, offset: [0, 0.264, 0.264, 0.468, 0.468, 1][i] })), 0, 2500, "linear");
      s.during(calmHand, 660, SHADE + 170);
      // two little pats: that's that
      s.plus(calmHand, [0, 5, 0, 5, 0].map((r) => at(0, 0, r)), 710, 300, "ease-in-out");
      // it has gone dark. It looks up, and tries to leave
      s.plus(wide, [0, 1, -1, 1, -1, 1, -1, 1, 0].map((v, k) => at(dx * k * C * 0.018 + v * dy * 3, dy * k * C * 0.018 + v * dx * 3, v * 1.6)), SHADE + 170, N - SHADE - 170, "linear");
      s.plus(wide, [[0, 0], [0.1, 4], [0.02, -3], [0.06, 2], [0.04, 0]].map(([v, r]) => at(dx * v * C, dy * v * C, r)), N, 300, "ease-out");
      s.plus(wide, [0, 4, 0, -3, 0].map((r) => at(0, 0, r)), N + 560, 260, "ease-in-out");      // still moving
    }
    s.go(shade, [{ transform: "scale(0.12) rotate(-60deg)", opacity: 0 }, { opacity: 0.42, offset: 0.25 }, { transform: "scale(1.04) rotate(4deg)", opacity: 0.62 }], SHADE, N - SHADE, "cubic-bezier(0.5, 0, 0.8, 0.6)");
    s.go(big, [{ transform: `translate(0, ${-h * 0.5}px) scale(3.6) rotate(-24deg)` }, { transform: "scale(1) rotate(-6deg)" }], N - 130, 130, "cubic-bezier(0.5, 0, 1, 0.8)");
    s.during(big, N - 125);
    s.plus(big, ["scale(0.93)", "scale(1.035)", "scale(1)"].map((transform) => ({ transform })), N, 220, "ease-out");
    s.go(crack, [{ transform: "scale(0.35)" }, { transform: "scale(1)" }], N, 130, "cubic-bezier(0, 0.8, 0.3, 1)");
    s.during(crack, N);
    // dust
    for (let i = 0; i < 9; i++) {
      const [x, y] = turn(i * 40 + 12), r = G * (0.13 + (i % 3) * 0.05), d = s.add("", { x: H[0] + x * G * 0.5, y: H[1] + y * G * 0.68, w: r, cls: "mo-ring", off });
      d.style.background = i % 2 ? CREAM : "#c9ae94";
      s.go(d, [{ transform: "scale(0)", opacity: 1 }, { transform: `translate(${x * G * 0.42}px, ${y * G * 0.42}px) scale(1.2)`, opacity: 1, offset: 0.5 }, { transform: `translate(${x * G * 0.6}px, ${y * G * 0.6}px) scale(0)`, opacity: 1 }], N, 520, "ease-out");
    }

    const line = pickLine("own", ["Own goal!", "It came back!", "Return to sender"]);
    const L = s.small ? [w / 2, h * (from === 2 ? 0.88 : 0.11)] : [w * (from === 3 ? 0.27 : 0.73), h * 0.46];
    const title = s.words(line, ...L, w * (s.small ? 0.88 : 0.42), Math.min(w * 0.13, h * 0.26), ink, "", h * (s.small ? 0.2 : 0.6));
    Object.assign(title.firstChild.style, { webkitTextStroke: `0.16em ${fill}`, paintOrder: "stroke fill" });
    s.wraps.at(-1)[1] = off;
    s.go(title, [{ transform: "scale(0) rotate(12deg)" }, { transform: "scale(1.12) rotate(-6deg)", offset: 0.65 }, { transform: "scale(1) rotate(-4deg)" }], N + 130, 260);
    const price = s.words("+13", H[0] + (from === 3 ? -1 : 1) * G * 0.5, H[1] + G * 0.52, G, G * 0.42, HOT, "mo-price");
    s.wraps.at(-1)[1] = off;
    s.go(price, [{ transform: "scale(0) rotate(20deg)" }, { transform: "scale(1.25) rotate(-8deg)", offset: 0.6 }, { transform: "scale(1) rotate(-5deg)" }], N + 80, 280);
    shudder(s, N, 20);
    return { covered: 340, hits: [[N]], ms: N + 1050 };
  }

  /* ---------- shooting the moon: with a gun, and all 26 points for ammunition ---------- */

  // In the hand's own measures: the wrist at 0,0, the barrel along x. The fist closes over the grip.
  const MUZZLE = [352, -66];
  const GUN = `<path d="M46-44L104-44L98 6L84 104Q58 116 34 100Z" fill="${WINE}"/><path d="M46-44L64-44L56 104Q44 104 34 100Z" fill="#5c0c1c"/><path d="M60 72c-5-6-13-11-13-19 0-10 11-11 13-3 2-8 13-7 13 3 0 8-8 13-13 19Z" fill="${AMBER}"/>
    <path d="M104-34H150Q158 4 128 10Q104 10 100-8" fill="none" stroke="#b9791f" stroke-width="9"/><path d="M122-34Q120-14 130-6" fill="none" stroke="#b9a68c" stroke-width="7" stroke-linecap="round"/>
    <path class="ham" d="M36-52L30-98Q34-112 48-104L64-84L70-52Z" fill="#b9a68c"/><path d="M36-52L40-88Q60-98 96-98H196V-34H70Q44-34 36-52Z" fill="${CREAM}"/><path d="M38-56H196V-34H70Q44-34 38-56Z" fill="#c9ae94"/>
    <path d="M186-90H340V-46H186Z" fill="${CREAM}"/><path d="M186-62H340V-46H186Z" fill="#c9ae94"/><path d="M196-46H300V-34H196Z" fill="#b9791f"/><path d="M330-96H352V-40H330Z" fill="${AMBER}"/><path d="M330-62H352V-40H330Z" fill="#b9791f"/><path d="M318-90L330-106V-90Z" fill="#b9a68c"/>
    <rect x="100" y="-108" width="82" height="80" rx="13" fill="${AMBER}"/><path d="M100-58H182V-41Q182-28 169-28H113Q100-28 100-41Z" fill="#b9791f"/><path d="M110-92H172M110-72H172M110-50H172" stroke="#7c4712" stroke-width="7" stroke-linecap="round"/>`;
  const BULLET = `<svg class="mo-svg" viewBox="-100 -50 200 100"><path d="M-88-38H10V38H-88Z" fill="${AMBER}"/><path d="M-88 6H10V38H-88Z" fill="#b9791f"/><path d="M-96-42H-80V42H-96ZM-6-38H8V38H-6Z" fill="${CREAM}"/><path d="M8-38Q74-34 98 0Q74 34 8 38Z" fill="${HOT}"/><path d="M8 6H97Q74 34 8 38Z" fill="${WINE}"/><path d="M-43 25c-8-10-24-18-24-31 0-16 19-18 24-5 5-13 24-11 24 5 0 13-16 21-24 31Z" fill="${WINE}"/></svg>`;
  const HEARTS = `<svg class="mo-svg" viewBox="-50 -50 100 100"><path d="${HEART}" fill="${HOT}"/><path d="M0 38C-14 22-44 6-44-16C-44-32-32-42-20-42C-34-20-22 14 0 38Z" fill="#ff7a63"/></svg>`;

  // The moon in pieces: jagged slices round a hole that is a little off its middle.
  const SLICE = [0, 44, 97, 139, 190, 236, 281, 322], EDGE = [[9, 38, 66], [-8, 41, 70], [10, 34, 62], [-9, 44, 73], [8, 36, 67], [-10, 40, 64], [9, 45, 72], [-8, 37, 65]];
  const ray = (i) => { const a = SLICE[i % 8], [z, p, r] = EDGE[i % 8]; return [[a + z, p], [a - z * 0.7, r], [a, 150]].map(([b, d]) => turn(b).map((v) => (v * d).toFixed(1)).join(" ")); };
  const slice = (i) => `${MOON.replace(">", `><clipPath id="mo-s${i}"><path d="M0 0L${ray(i).join("L")}L${ray(i + 1).reverse().join("L")}Z"/></clipPath><g clip-path="url(#mo-s${i})">`).replace("</svg>", "</g></svg>")}`;

  /* Every move below is one curve from beginning to end, worked out ahead: nothing starts, stops and starts again. */
  const clamp = (v) => Math.max(0, Math.min(1, v));
  const ease = (t, a, b) => { const u = clamp((t - a) / (b - a)); return u * u * u * (u * (u * 6 - 15) + 10); };      // from rest to rest
  const since = (t, a) => Math.max(0, t - a);
  const settle = (t, a, ms) => 1 - Math.exp(-since(t, a) / ms);                                                         // off at once, and slowly there
  const ring = (t, a, hz, ms) => Math.exp(-since(t, a) / ms) * Math.sin(since(t, a) * hz * 0.0062832);                  // struck, and dying away

  /* Four shots. The tell: moonlight finds one hand, and then the hand is gone. The look up: a gun too close, a moon
     too far, and nothing moves. The chase, behind the bullet. And the hit: everything stops, and then nothing holds. */
  function moon(s, { from }) {
    const { w, small, all: h } = s, G = s.scene?.g, dir = from === 3 ? -1 : 1, X = (v) => (dir > 0 ? v : 1 - v) * w, seat = from || 1, flip = seat === 3 ? -1 : 1, lean = -dir;
    const me = !from, D = me ? 760 : 0, SLAM = me ? 1120 : 1000, LOAD = me ? 330 : 1110, WHIP = 1620 + D, PAN = 2460 + D, AIM = PAN + 60, COCK = 2700 + D, BANG = 3060 + D, CHASE = 3240 + D, HIT = 4040 + D, BURST = 4160 + D, END = 5680 + D, night = "#0e0b1a";
    const k = G ? G.k : s.k * 0.6, S = G ? G.S : h * 0.7;
    s.whip = WHIP;
    s.calm = () => s.scene?.panic?.(null, {});

    // your barrel goes round the table and stops at each of them: 0 is the first, 1 the second, 2 the third
    const ONE = SLAM + 340, TWO = ONE + 400, round = (t) => ease(t, ONE, ONE + 270) + ease(t, TWO, TWO + 270);

    // The camera turns up from the table to the sky, which hang one above the other: one turn, one curve.
    const FAR = h * 1.15, pan = (t) => FAR * ease(t, WHIP - 40, PAN) - h * 0.035 * ease(t, WHIP - 260, WHIP - 40) * (1 - ease(t, WHIP - 40, PAN)), speed = (t) => ease(t, WHIP + 40, WHIP + 360) * (1 - ease(t, WHIP + 420, PAN));

    /* 1. The table */
    const q0 = k * HandsScene.scale(seat) * (small ? 1 : 1.12), home = from && G ? G.seat[from].home : [w / 2, h, -80];
    const lie = me ? [w * 0.46, h, -90] : from === 2 ? [w * 0.37, h * 0.1, 58] : small ? [X(0.07), S * 0.76, dir > 0 ? -24 : 204] : [home[0], home[1] - 20 * k, dir > 0 ? -16 : 196];
    const [tx, ty] = turn(lie[2]), on = (x, y) => [lie[0] + (tx * x - ty * y * flip) * q0, lie[1] + (ty * x + tx * y * flip) * q0], drum = me ? [w * 0.46, h + 90 * k] : on(141, -68), eye = me ? [w / 2, S * 0.5] : drum;      // you gather them in your lap
    const armed = (q, r = 0, cocked = false) => {
      const held = from ? HandsScene.limbs(seat, { turn: r, arm: r, size: q / HandsScene.scale(seat), fist: true }) : ["", ""];
      return `${held[0]}<g transform="rotate(${r})"><g transform="scale(${q} ${q * flip})">${cocked ? GUN.replace('class="ham"', 'transform="rotate(-34 54 -54)"') : GUN}</g></g>${held[1]}`;
    };
    // the picture's edges: from so far up the sleeve to just past the muzzle
    const frame = (q, r, up) => {
      const [a, b] = turn(r), c = [[-up, -190], [-up, 190], [372, -190], [372, 190]].map(([x, y]) => [(a * x - b * y) * q, (b * x + a * y) * q]), xs = c.map((v) => v[0]), ys = c.map((v) => v[1]), x = Math.min(...xs), y = Math.min(...ys);
      return [x, y, Math.max(...xs) - x, Math.max(...ys) - y];
    };

    // Night comes down over the table, and the light that is left drifts to the hand it is about.
    const pool = from ? on(170, -20) : [w * 0.5, S * 0.56], rx = Math.max(w * (me ? 0.46 : 0.36), small ? 250 : 380), W = Math.max(w, h) * 4, soft = (v) => v * v * (3 - 2 * v), N = 384;
    // A soft light is a small picture made large: painted once, however the camera moves.
    const wash = (box, make) => {
      const e = s.add('<canvas class="mo-svg"></canvas>', box), c = e.firstChild, x = c.getContext("2d", { willReadFrequently: true });
      c.width = c.height = N;
      x.fillStyle = make(x);
      x.fillRect(0, 0, N, N);
      return e;
    };
    s.host = s.light;
    const dark = wash({ x: pool[0], y: pool[1], w: W, h: W * 0.86 }, (x) => {
      const g = x.createRadialGradient(N / 2, N / 2, 0, N / 2, N / 2, ((rx * 1.5) / W) * N);
      for (let i = 0; i <= 16; i++) { const v = soft(clamp((i / 16 - 0.13) / 0.87)); g.addColorStop(i / 16, `rgb(${Math.round(150 - 138 * v)} ${Math.round(165 - 155 * v)} ${Math.round(235 - 200 * v)} / ${(0.07 + 0.69 * v).toFixed(3)})`); }
      return g;
    });
    s.track(dark, 0, AIM, (t) => { const u = 1 - ease(t, 0, 860); return { transform: `translate(${((w / 2 - pool[0]) * u * 0.7).toFixed(1)}px, ${((S / 2 - pool[1]) * u * 0.7).toFixed(1)}px) scale(${(1 + 0.45 * u).toFixed(4)})`, opacity: ease(t, 0, 620) }; });
    // The far side of the table goes first and the dark comes down over the rest, before anything moves fast: a sharp
    // picture that jumps by its own fingers' width is seen twice, and the dark is not.
    const far = wash({ x: w / 2, y: h * 0.5, w: w * 1.5, h: h * 3.2 }, (x) => {
      const g = x.createLinearGradient(0, 0, 0, N);
      for (let i = 0; i <= 10; i++) g.addColorStop(0.7 + i * 0.029, `rgb(14 11 26 / ${(1 - soft(i / 10)).toFixed(3)})`);
      return g;
    });
    s.track(far, WHIP - 300, 760, (t) => `translate(0, ${(-h * 2.1 + h * 1.75 * ease(t, -260, 760)).toFixed(1)}px)`);
    s.host = s.low;

    if (!me) {
      const edge = Math.min(tx > 0 ? lie[0] / tx : (lie[0] - w) / tx, ty > 0 ? lie[1] / ty : 1e9), arm0 = s.print(s.add("", { cls: "mo-arm" }), armed(q0, lie[2]), frame(q0, lie[2], Math.max(200, edge / q0 + 260)), { fine: 1.2 });
      s.during(arm0, 0, PAN);      // gone by the time the table is seen again
      s.track(arm0, 0, AIM, (t) => {      // down it comes
        const u = 1 - clamp((t - SLAM + 170) / 170) ** 3, a = -flip * (24 * u + 4 * ring(t, SLAM, 5, 90));
        return `translate(${(lie[0] - tx * 620 * q0 * u).toFixed(1)}px, ${(lie[1] - ty * 620 * q0 * u).toFixed(1)}px) rotate(${a.toFixed(2)}deg)`;
      });
    } else for (const [i, e] of [...s.main.querySelectorAll(".tc.in-hand")].entries()) {      // you put your cards down
      s.lay(e, PAN + 40, (t) => (t > PAN + 14 ? 0 : (h - S + 420 * k) * ease(t, 60 + i * 14, 640 + i * 14)));
    }
    // everything they took goes in, one after another
    const [ox, oy, od] = G ? [G.cx, G.cy, G.cards.cw * G.cards.trickS] : [w / 2, h / 2, w * 0.08];
    for (let i = 0; i < 14; i++) {
      const [x, y] = turn(i * 137.5), d = od * (0.6 + (i % 4) * 0.45), last = i === 13, wide = od * (last ? 0.8 : 0.5), dx = ox + x * d - drum[0], dy = oy + y * d - drum[1], t0 = LOAD + i * (me ? 26 : 17), len = me ? 460 : 330;
      const e = s.add(last ? s.queen() : HEARTS, { x: drum[0], y: drum[1], w: wide, h: last ? wide * 1.4 : wide });
      s.track(e, t0, len, (t) => {
        const u = t / len, near = 1 - u ** 3, lift = -od * 0.5 * Math.sin(Math.PI * Math.min(1, u * 1.15)), z = Math.min(1, u * 4) * (1.15 - 0.95 * u ** 3);
        return { transform: `translate(${(dx * near).toFixed(1)}px, ${(dy * near + lift).toFixed(1)}px) rotate(${(i % 2 ? 50 : -50) * u}deg) scale(${z.toFixed(3)})`, opacity: u < 1 ? 1 : 0 };
      });
    }
    s.host = null;

    // Creeping in while nothing happens; struck once by the gun; and up.
    // Once the sky covers it the table waits behind it, a little low: it stays painted, and is there at once when the sky goes.
    s.camera(eye, PAN + 40, (t) => {
      if (t > PAN + 14) return `translate(0px, ${(h * 0.16).toFixed(2)}px) rotate(0deg) scale(1)`;
      const hit = settle(t, SLAM, me ? 90 : 48) * (me ? 0.5 : 1), look = me ? round(t) - 1 : 0, z = 1 + 0.08 * ease(t, 0, SLAM + 260) + 0.06 * hit + 0.07 * ease(t, SLAM, WHIP + 200), r = (me ? look * 1.6 * ease(t, SLAM - 200, SLAM + 200) : lean * (0.6 * ease(t, 0, SLAM + 200) + 2 * hit + 2.6 * ease(t, SLAM, WHIP + 120))) + dir * 5 * ease(t, WHIP, PAN);
      return `translate(${((me ? -look * w * 0.022 * ease(t, SLAM - 200, SLAM + 200) : 0) - 4 * dir * ring(t, SLAM, 3.2, 130)).toFixed(2)}px, ${(pan(t) + (me ? 7 : 13) * ring(t, SLAM, 3.6, 130)).toFixed(2)}px) rotate(${r.toFixed(3)}deg) scale(${z.toFixed(4)})`;
    });

    /* 2. The look up */
    const c = small ? [X(0.66), h * 0.2] : [X(0.73), h * 0.27], M = Math.min(w * (small ? 0.42 : 0.26), h * 0.36);
    const look = s.add("", { x: w / 2, y: h / 2, w, h }), stars = (n, keep) => [...Array(n)].map((_, i) => {
      const x = ((i * 0.7549 + 0.3) % 1) * 116 - 8, y = ((i * 0.5698 + 0.12) % 1) * 116 - 8, z = (i % 3 + 2) * (small ? 3.2 : 5);
      return Math.hypot((x / 100) * w - keep[0], (y / 100) * h - keep[1]) < keep[2] ? "" : `<svg viewBox="-10 -10 20 20" style="position:absolute;left:${x}%;top:${y}%;width:${z}px"><path d="M0-10L2.500-2.500L10 0L2.500 2.500L0 10L-2.500 2.500L-10 0L-2.500-2.500Z" fill="${i % 4 ? CREAM : AMBER}"/></svg>`;
    }).join("");
    const halo = (d, a) => `<div style="position:absolute;left:${c[0] - d / 2}px;top:${c[1] - d / 2}px;width:${d}px;height:${d}px;border-radius:50%;background:${a}"></div>`;
    look.innerHTML = `<div style="position:absolute;inset:-14% -22% -24%;background:${night}"></div>${halo(M * 4.4, "#17132d")}${halo(M * 3, "#221b45")}${halo(M * 1.8, "#30265f")}${stars(26, [...c, M * 0.72])}<div style="position:absolute;left:${c[0] - M / 2}px;top:${c[1] - M / 2}px;width:${M}px;height:${M}px">${MOON}</div>`;
    look.style.transformOrigin = `${c[0]}px ${c[1]}px`;
    const from2 = WHIP + 60, drift = (t) => ease(t, WHIP, PAN + 200) * 0.02 + 0.1 * ((since(t, PAN - 300) / (CHASE - PAN + 300)) ** 1.6);
    s.track(look, from2, CHASE - from2, (d) => { const t = from2 + d; return `translate(${(3 * Math.sin(t / 420)).toFixed(2)}px, ${(pan(t) - FAR + 3 * Math.cos(t / 530)).toFixed(2)}px) rotate(${(dir * 5 * (1 - ease(t, WHIP, PAN)) + lean * 3 * ease(t, WHIP, PAN + 260)).toFixed(3)}deg) scale(${(1 + drift(t)).toFixed(4)})`; });
    s.during(look, from2, CHASE);
    // what lies between them goes by too fast to be more than lines
    s.host = look;
    const smear = s.add(`<svg class="mo-svg" viewBox="0 0 100 100" preserveAspectRatio="none">${[...Array(11)].map((_, i) => { const x = ((i * 0.618 + 0.1) % 1) * 100, y = (i * 23) % 60, l = 26 + (i % 3) * 12, b = 0.07 + (i % 3) * 0.05; return `<path d="M${x} ${y}L${x + b} ${y + l * 0.5}L${x} ${y + l}L${x - b} ${y + l * 0.5}Z" fill="${["#5a4a9c", CREAM, "#7d6cc4"][i % 3]}"/>`; }).join("")}</svg>`, { x: w / 2, y: h * 0.95, w, h: h * 1.5 });
    s.track(smear, WHIP, PAN - WHIP, (t) => ({ transform: "none", opacity: 0.8 * speed(WHIP + t) }));
    s.host = null;

    // The gun, too near to see all of. It is drawn flat and turned away from you, so the muzzle is far off and the fist is not.
    const q = small ? Math.min(w * 0.004, h * 0.0023) : Math.min(h * 0.0031, me ? Math.max(w * 0.0019, Math.min(w * 0.0027, h * 0.0022)) : w * 0.0019), P = 1050 * q, TH = 47, g = from ? (small ? [X(0.1), h * 0.87] : [X(0.16), h * 0.96]) : (small ? [X(0.33), h + 34 * q] : [X(0.31), h + 40 * q]);
    // how far down it has to be held so that the grip, which nobody is seen to hold, stays below the edge
    const sunk = (deg, th) => { const [a, b] = turn(deg); return 8 + Math.max(...[[34, 100], [58, 116], [84, 104], [99, 12]].map(([x, y]) => { const f = P / (P + x * q * Math.sin(th * RADS)); return -(b * x * Math.cos(th * RADS) + a * y) * f; })); };
    if (me) g[1] = h + Math.max(40, sunk(Math.atan2(c[1] - g[1], c[0] - g[0]) / RADS, TH)) * q;
    const [ex, ey] = [c[0] - g[0], c[1] - g[1]], r = Math.atan2(ey, ex) / RADS + (Math.asin((58 * q * flip) / Math.hypot(ex, ey)) / RADS), [ux, uy] = turn(r);
    const see = (x, y, th = TH) => { const f = P / (P + x * q * Math.sin(th * RADS)), a = x * q * Math.cos(th * RADS) * f, b = y * q * flip * f; return [g[0] + ux * a - uy * b, g[1] + uy * a + ux * b, f]; };
    const white = s.add("", { x: w / 2, y: h / 2, w: w + 80, h: h + 80 }), cut = CHASE - BANG;
    white.style.background = CREAM;
    s.track(white, BANG - 1, cut, (t) => ({ transform: "none", opacity: t < 1 ? 0 : 1 - ease(t, 45, 170) }));
    const [fx, fy, ff] = see(MUZZLE[0] + 20, MUZZLE[1]);
    for (const [ink, size, spin] of [[HOT, 620, 14], [CREAM, 330, -10]]) {
      const f = s.add(burst(ink), { x: fx, y: fy, w: size * q * ff * 0.6 });
      s.track(f, BANG, cut, (t) => `rotate(${(spin * t) / cut}deg) scale(${(1.67 * (0.35 + 0.85 * settle(t, 0, 38))).toFixed(3)})`);
      s.during(f, BANG, CHASE);
    }
    // Yours is in your hand all along: it comes up from your lap, goes round the table, and then up with your eyes.
    // At the table it is placed by its muzzle, which stops just short of each hand.
    const near0 = small ? 1 : 1.35, ways = [-112, -91, -50], stops = small ? [0.3, 0.48, 0.7] : [0.25, 0.44, 0.7];
    const reach = (deg, th) => { const [a, b] = turn(deg), f = P / (P + 341 * q * Math.sin(th * RADS)); return (a * 341 * Math.cos(th * RADS) + b * 68) * f; };
    const start = me ? 0 : WHIP + 300, aim = (t) => {
      const kick = settle(t, BANG, 26) * Math.exp(-since(t, BANG) / 900), cock = ease(t, COCK, COCK + 130), up = me ? ease(t, WHIP - 40, PAN + 60) : 1;
      let come, turnTo = r, at0 = g, lag = 0, z = 1, th = TH;
      if (me) {
        const n = round(t), i = Math.min(1, Math.floor(n)), out = ease(t, SLAM - 300, SLAM + 90);
        come = (520 * (1 - out)) / 760;
        const table = ways[i] + (ways[i + 1] - ways[i]) * (n - i) - 9 * (1 - ease(t, SLAM - 160, SLAM + 200));
        turnTo = table + (r - table) * up; z = near0 + (1 - near0) * up; th = 36 + (TH - 36) * up;
        const base = w * (stops[i] + (stops[i + 1] - stops[i]) * (n - i)) - reach(turnTo, th) * q * z;
        at0 = [base + (g[0] - base) * up, h + sunk(turnTo, th) * q * z + (g[1] - h - sunk(r, TH) * q) * up];
        lag = 34 * Math.sin(Math.PI * ease(t, WHIP - 40, PAN + 60)) + 10 * ring(t, SLAM + 60, 2.6, 170);      // it is heavy: your eyes are quicker
      } else come = Math.exp(-since(t, start) / 125) * (1 + since(t, start) / 125);
      const back = 760 * come + 22 * cock + (small ? 12 : 70) * kick + lag, dr = flip * ((me ? 0 : 20 * come) - 1.2 * cock - (small ? 5 : 15) * kick + 0.5 * Math.sin(t / 310)), [vx, vy] = turn(turnTo);
      return `translate(${(at0[0] - vx * back * q).toFixed(2)}px, ${(at0[1] - vy * back * q + 2.5 * Math.sin(t / 260)).toFixed(2)}px) scale(${z.toFixed(4)}) perspective(${P.toFixed(0)}px) rotate(${(turnTo + dr).toFixed(3)}deg) rotateY(${(th - (me ? 0 : 34 * come) - 4 * (1 - ease(t, PAN, BANG))).toFixed(3)}deg)`;
    };
    const sheet = (o, cocked) => s.print(s.add("", { cls: "mo-arm" }), armed(q, 0, cocked), frame(q, 0, from ? 540 : 0), { ...o, fine: 1.2 });
    const click = COCK + 70, arm = sheet({ rim: 4.5 * q }), back = sheet({ rim: 4.5 * q }, true), black = sheet({ ink: "#0b0710", rim: 4.5 * q });
    for (const [e, a, b] of [[arm, start, CHASE], [back, click, BANG]]) { s.track(e, start, CHASE - start, (t) => aim(start + t)); s.during(e, a, b); }
    // against the flash, only its outline; and the colours come back as the flash goes
    s.track(black, start, CHASE - start, (d) => { const t = start + d; return { transform: aim(t), opacity: t < BANG - 1 ? 0 : 1 - ease(t - BANG, 60, 175) }; });

    /* 3. The chase, and 4. the hit */
    const C = [w / 2, h * (small ? 0.41 : 0.42)], big = small ? Math.max(w * 1.45, h * 0.8) : Math.max(h * 1.35, w * 0.72), rest = Math.min(w * (small ? 0.72 : 0.5), h * 0.6) / big, RUN = HIT - CHASE, LAST = END + 700 - CHASE, size = big * rest;
    const bg = s.add("", { x: w / 2, y: h / 2, w: w * 1.2, h: h * 1.2 });
    bg.style.background = night;
    s.during(bg, CHASE);
    const chase = s.host = s.add("", { x: w / 2, y: h / 2, w, h });
    chase.style.transformOrigin = `${C[0]}px ${C[1]}px`;
    s.track(chase, CHASE, RUN, (t) => `rotate(${(dir * 18 * (1 - ease(t, -RUN * 0.5, RUN))).toFixed(3)}deg)`);
    const sky = s.add(stars(24, [C[0], C[1], 0]), { x: w / 2, y: h / 2, w, h });
    s.during(sky, BURST);
    // Flying straight at it at one speed: it hardly grows, and then it is all there is.
    const near = (t) => { const u = clamp(t / RUN), a = 0.18, fly = a / (1 - (1 - a) * u), b = since(t, BURST - CHASE); return b ? rest + (1 - rest) * Math.exp(-b / 190) - 0.02 * (b / 1500) : fly; };
    const glow = s.add("", { x: C[0], y: C[1], w: (big * 1.7) / 3, cls: "mo-ring" });
    glow.style.background = "radial-gradient(circle closest-side, #30265f 62%, #221b45 62.5% 81%, #17132d 81.500%)";
    s.track(glow, CHASE, LAST, (t) => `scale(${(3 * near(t) * (1 + 0.25 * settle(t, BURST - CHASE, 300))).toFixed(4)})`);
    s.during(glow, CHASE);
    const rush = `<svg class="mo-svg" viewBox="-100 -100 200 200">${[...Array(30)].map((_, i) => { const n = 26 + ((i * 29) % 30), b = 0.25 + (i % 3) * 0.28; return `<path d="M${n} 0L100 ${-b}V${b}Z" transform="rotate(${i * 12 + (i % 4) * 3})" fill="${["#5a4a9c", "#7d6cc4", CREAM][i % 3]}"/>`; }).join("")}</svg>`;
    for (let i = 0; i < 3; i++) {
      const e = s.add(rush, { x: C[0], y: C[1], w: Math.hypot(w, h) * 0.5 }), t0 = CHASE + i * 200, len = Math.min(400, HIT - t0);
      s.track(e, t0, len, (t) => { const u = t / len; return { transform: `rotate(${i * 47}deg) scale(${(2.2 / (1 - 0.74 * u)).toFixed(3)})`, opacity: 0.85 * Math.sin(Math.PI * u) }; });
    }
    const disc = s.add(MOON, { x: C[0], y: C[1], w: big });
    s.track(disc, CHASE, RUN, (t) => `scale(${near(t).toFixed(4)})`);
    s.during(disc, CHASE, BURST);
    // the bullet, with the same trick as the gun: its tail is beside you, its nose is where you are both going
    const B = Math.min(w * (small ? 1.1 : 0.62), h * 0.95), b0 = [w * (0.5 - dir * (small ? 0.3 : 0.27)), h * (small ? 0.9 : 1.02)], br = Math.atan2(C[1] - b0[1], C[0] - b0[0]) / RADS, shot = s.add(BULLET, { w: B, h: B / 2 });
    s.track(shot, CHASE, RUN, (t) => {
      const u = t / RUN, late = Math.exp(-t / 85), gone = u ** 6, v = 0.2 - 0.5 * late + 0.16 * u + 0.64 * gone, z = (0.92 + (small ? 0.4 : 0.7) * late) * (1 - 0.26 * u) * (1 - 0.92 * gone);
      return `translate(${(b0[0] + (C[0] - b0[0]) * v).toFixed(1)}px, ${(b0[1] + (C[1] - b0[1]) * v).toFixed(1)}px) scale(${z.toFixed(4)}) perspective(${(B * (small ? 1.9 : 1.2)).toFixed(0)}px) rotate(${br.toFixed(1)}deg) rotateY(${(42 - 8 * late + 7 * u + 12 * gone).toFixed(2)}deg) rotateX(${(16 * Math.sin(u * 7)).toFixed(2)}deg)`;
    });
    s.during(shot, CHASE, HIT);
    // for one held breath, only the cracks
    const split = s.add(cracks("#2a1a2e"), { x: C[0], y: C[1], w: big * 1.04 }), hole = s.add(burst("#2a1a2e"), { x: C[0], y: C[1], w: big * 0.24 });
    for (const e of [split, hole]) { s.track(e, HIT, BURST - HIT, (t) => `scale(${(0.25 + 0.78 * settle(t, 0, 24)).toFixed(3)})`); s.during(e, HIT, BURST); }
    SLICE.forEach((_, i) => {
      const e = s.add(slice(i), { x: C[0], y: C[1], w: size * 1.1 }), a = (SLICE[i] + (SLICE[(i + 1) % 8] || 360)) / 2, [x, y] = turn(a), d = big * (0.2 + (i % 3) * 0.055), spin = (i % 2 ? 1 : -1) * (13 + (i % 3) * 8);
      s.track(e, BURST, END + 700 - BURST, (t) => { const z = near(BURST - CHASE + t), o = settle(t, 0, 200) + t / 7000; return `translate(${(x * d * o * z).toFixed(1)}px, ${(y * d * o * z).toFixed(1)}px) rotate(${(spin * o).toFixed(2)}deg) scale(${(z / rest / 1.1).toFixed(4)})`; }, 700);
      s.during(e, BURST);
    });
    // three pieces come your way
    [[0, -0.55, -0.35], [3, 0.6, 0.4], [6, 0.1, -0.7]].forEach(([i, x, y], n) => {
      const e = s.add(slice(i), { x: C[0], y: C[1], w: size * 0.8 }), len = 560 + n * 70;
      s.track(e, BURST, len, (t) => { const u = t / len, f = 1 / (1 - 0.8 * u); return `translate(${(x * w * 0.36 * (f - 1)).toFixed(1)}px, ${(y * h * 0.42 * (f - 1)).toFixed(1)}px) rotate(${((n % 2 ? 200 : -170) * u).toFixed(1)}deg) scale(${f.toFixed(3)})`; });
      s.during(e, BURST, BURST + len);
    });
    for (const [ink, z, ms, v] of [[HOT, 0.42, 360, 20], [CREAM, 0.26, 280, -26]]) {
      const e = s.add(burst(ink), { x: C[0], y: C[1], w: big * z });
      s.track(e, BURST, ms, (t) => `rotate(${((v * t) / ms).toFixed(1)}deg) scale(${(3.6 * settle(t, 0, 34) * (1 - ease(t, ms * 0.22, ms))).toFixed(3)})`);
      s.during(e, BURST, BURST + ms);
    }
    for (let i = 0; i < 13; i++) {
      const [x, y] = turn(i * 27.7 + 8), d = size * (0.74 + (i % 4) * 0.17), e = s.add(HEARTS, { x: C[0], y: C[1], w: size * (0.12 + (i % 3) * 0.035) }), v = (i % 2 ? 1 : -1) * (20 + i * 5);
      s.track(e, BURST, END + 700 - BURST, (t) => { const o = settle(t, 0, 170) + t / 9000; return `translate(${(x * d * o).toFixed(1)}px, ${(y * d * o + size * 0.1 * (t / 1500) ** 2).toFixed(1)}px) rotate(${(v * (o + t / 1400)).toFixed(1)}deg) scale(${(settle(t, 0, 60) * (1 + 0.9 * Math.exp(-t / 260))).toFixed(3)})`; }, 700);
      s.during(e, BURST);
    }
    s.host = null;
    const line = window.Lang ? Lang.t(`${s.names[from]} shot the moon!`) : `${s.names[from]} shot the moon!`, SAY = BURST + 420;
    const title = s.words(line, w / 2, h * (small ? 0.84 : 0.875), w * (small ? 0.9 : 0.86), Math.min(w * 0.13, h * 0.17), CREAM, small ? "mo-ink" : "mo-line mo-ink");
    s.track(title, SAY, 700, (t) => ({ transform: `rotate(${(-2 + 7 * Math.exp(-t / 62)).toFixed(2)}deg) scale(${(1 + 1.3 * Math.exp(-t / 62) ).toFixed(4)})`, opacity: clamp(t / 90) }));
    // the whole picture is struck twice, and only twice
    s.track(s.set, BANG, END - BANG, (d) => { const t = BANG + d, a = 9 * ring(t, BANG, 4.5, 80), b = 15 * ring(t, BURST, 3.6, 150); return `translate(${(a * -dir + b * 0.5).toFixed(2)}px, ${(a * 0.6 + b).toFixed(2)}px)`; });
    return { covered: AIM, hits: [[BANG, "gunshot"], [HIT, "moonbreak"]], ms: END, start: () => s.scene?.panic?.(from, { gun: SLAM, rate: s.rate, back: AIM, each: me && [0, SLAM + 40, ONE + 130, TWO + 130] }) };
  }

  /* ---------- on with the show ---------- */

  const SHOW = { gift, own, moon };

  /* -> { covered, done }: the table is out of sight; it is over. null when there is nothing to show.
     quick: only the moon stops a fast game. */
  function play(what, { main, height, names, quick = false, after = 0, onHit = () => {} }) {
    if (!what || calm.matches || document.hidden || !document.body.classList.contains("hands") || (quick && what.kind !== "moon")) return null;
    stop();
    const s = on = new Stage(main, height, what.kind === "moon"), rate = quick ? 1.6 : 1;
    s.names = names; s.rate = rate; s.scene = window.arenaTable?.carrier();
    const plan = SHOW[what.kind](s, what), timers = [];
    let cover;
    const covered = new Promise((go) => { cover = go; });
    const hurry = () => { s.leave?.(); };
    const done = (async () => {
      await s.run(plan.ms, rate, after, () => {
        plan.start?.();
        ["pointerdown", "keydown"].forEach((e) => addEventListener(e, hurry, true));
        timers.push(setTimeout(cover, plan.covered / rate), ...plan.hits.map(([t, sound]) => setTimeout(() => onHit(sound), t / rate)));
      });
      timers.forEach(clearTimeout);
      ["pointerdown", "keydown"].forEach((e) => removeEventListener(e, hurry, true));
      cover();
      if (s.el.isConnected) await s.exit();
      if (on === s) on = null;
    })();
    return { covered, done };
  }
  const leave = () => on?.leave?.();
  function stop() { if (on) { const s = on; on = null; if (s.low) { s.level(0); s.calm?.(); s.low.remove(); s.light.remove(); } s.el.remove(); s.leave?.(); } }

  window.Moments = { of, play, leave, stop };
})();
