/* =====================================================================
   "Hands on the Table": what the hands do when they are not playing a card,
   and what happens when you touch something. Extends HandsScene.

   Everybody owns something, and has habits. West smokes, drinks and drums.
   North wants things straight, and points out that it is your turn. East looks
   at their nails and does their lipstick. Move their things and they put them back;
   touch a hand and it swats you. All of it is decoration: the game never waits
   for it, and a hand that has a card to play drops whatever it was doing.
   ===================================================================== */
(() => {
  "use strict";
  if (!window.HandsScene) return;
  const { Rig, BUILD, NAME, WHO, fit, shift, turn, near, ease, clamp, calm, dark, CS, INK, CREAM, GOLD, RED2 } = HandsScene.kit;
  const RADS = Math.PI / 180, SVG = "http://www.w3.org/2000/svg", rnd = (a, b) => a + Math.random() * (b - a);

  /* ---------- the cigar ----------
     Measured from a photograph of an arm reaching over a table, seen from above: the cigar runs on in the line of
     the arm, comes out from under the curled fingers between index and middle, and shows about nine tenths of a
     palm past the knuckles. The fingers lie over it. Its own units: 0,0 between the two knuckles, +x to the lit end. */
  const TIP = 158, CIGAR = [-12, -22, 180, 44];
  const BODY = "M0-13L128-13.500C130-13.500 131-12 131-9V9C131 12 130 13.500 128 13.500L0 13Z", ASH = "M129-12.500L137-13L143-11.500L150-12.500C155-9 157-4 156 1C157 6 154 10 150 12L144 11.500L137 13L129 12.500Z";
  const ART = `<path d="${BODY}" fill="#8f5029"/><path d="M0-13L128-13.500C130-13.500 131-12 131-9V-4H0Z" fill="#c07b46"/><path d="M0 5H131V9C131 12 130 13.500 128 13.500L0 13Z" fill="#5c2d17"/><path d="M0-9.500H131V-7H0Z" fill="#dba06a" opacity=".55"/>
    <path d="M56-13C62-8 64 4 74 13M92-13C98-7 101 5 110 13M112-13C117-8 120 2 127 9" stroke="#5c2d17" stroke-width="1.500" fill="none" opacity=".65"/>
    <path d="M70-14H88V14H70Z" fill="${RED2}"/><path d="M70 4H88V14H70Z" fill="#8f1626"/><path d="M70-14H73V14H70ZM85-14H88V14H85Z" fill="${GOLD}"/><circle cx="79" cy="-1" r="4.500" fill="${GOLD}"/><circle cx="79" cy="-1" r="2" fill="#8f1626"/>
    <path d="${ASH}" fill="#dcd3c9"/><path d="M129 2L156 2C157 6 154 10 150 12L144 11.500L137 13L129 12.500Z" fill="#8d8288"/><path d="M138-9C140-5 139-1 141 3M147-10C149-6 148-3 150 0M136 6L141 8" stroke="#6b6068" stroke-width="1.800" stroke-linecap="round" fill="none"/>
    <path d="M126-13.400L132-12.700L130.500-7L134-2L131 4L133 9L130.500 12.800L126 13.400L128 6L126 0L128-6Z" fill="#ff8a2b"/><path d="M129-8L131-2L129 4" stroke="#ffd27a" stroke-width="1.600" fill="none"/>
    <path d="${BODY}" fill="none" stroke="#2a120a" stroke-width="2" stroke-linejoin="round"/><path d="${ASH}" fill="none" stroke="#2a120a" stroke-width="1.600" stroke-linejoin="round"/>`;
  const WISP = ["M0 60C-26 40 26 26 2 4C-16-14 18-26 4-52C30-30 0-14 18 4C38 26-8 42 0 60Z", "M0 60C24 42-24 24-2 2C16-16-14-30-2-54C-26-32 0-14-16 4C-38 26 10 42 0 60Z", "M0 60C-14 44 22 34 14 14C6-6-20-14-4-48C-6-18 26-12 30 12C34 38 4 44 0 60Z"];
  const PUFF = "M-46 14C-62 10-60-14-42-16C-44-36-14-44-4-28C8-46 40-36 36-16C58-18 62 10 44 16C40 32 12 34 4 22C-8 36-40 34-46 14Z";

  /* ---------- things ---------- */

  const TRAY = `${dark(`<circle r="46"/>`, 7, 11)}<circle r="46" fill="#4a3d63"/><path d="M-46 0A46 46 0 0 1 32.500-32.500L-32.500 32.500A46 46 0 0 1-46 0Z" fill="#6d5c8c"/><circle r="33" fill="${INK}"/><path d="M-23-23A33 33 0 0 1 33 0A38 38 0 0 0-23-23Z" fill="#2f2540"/>${[20, 140, 260].map((r) => `<path d="M30-6.500H45.500V6.500H30Z" fill="#2f2540" transform="rotate(${r})"/>`).join("")}<g class="ash"></g>`;
  const SIZE = { glass: [54, 84], tray: [54, 66], lipstick: [66, 76], specs: [62, 128], watch: [44, 160] };      // how far a touch counts, and the picture
  const AT = { specs: [38, 0], lipstick: [-3, 0] };                                                               // the middle of the thing, in its own drawing
  const POINT = { f: [[-3, 0, 2, 0], [0, 62, 88, 40], [5, 64, 88, 40], [9, 64, 86, 40]], t: [-16, 36, 34, 0.95] };
  const COCK = { f: [[-3, 50, 74, 30], [2, 26, 40, 16], [8, 30, 44, 18], [15, 34, 46, 18]], t: [-14, 34, 40, 1.05] };
  const SPREAD = { f: [[-17, 0, 2, 0], [-5, 0, 0, 0], [9, 0, 2, 0], [28, 0, 2, 0]], t: [-56, 4, -4, 1.02] };
  const ARROW = `<svg viewBox="0 0 24 24" width="26" height="26"><path d="M3 2V18.500L7.300 14.600L10.200 21L13.300 19.600L10.500 13.400H16.500Z" fill="#111" stroke="#fff" stroke-width="1.500" stroke-linejoin="round"/></svg>`;
  const HIT = `<svg viewBox="-60 -60 120 120">${[...Array(9)].map((_, i) => `<path d="M0-${i % 2 ? 30 : 26}L4-${i % 2 ? 56 : 44}H-4Z" fill="${i % 2 ? CREAM : GOLD}" stroke="${INK}" stroke-width="2.500" stroke-linejoin="round" transform="rotate(${i * 40 + 8})"/>`).join("")}</svg>`;

  const Life = {
    /* ---------- set-up ---------- */

    live() {
      const { main } = this;
      main.insertAdjacentHTML("beforeend", `<div class="scene air" aria-hidden="true"></div>`);
      this.air = main.lastElementChild;
      this.air.insertAdjacentHTML("beforebegin", `<div class="scene raised" aria-hidden="true"></div>`);
      this.raised = this.air.previousElementSibling; this.lowS = main.querySelector(".scene.below"); this.topS = main.querySelector(".scene.above");
      this.things = []; this.pokes = [null, [], [], []]; this.quiet = 0; this.turnAt = performance.now(); this.lastHabit = [];
      const off = new AbortController(), on = (type, fn) => main.addEventListener(type, (e) => {
        if (!this.ground.isConnected) return off.abort();      // another theme has moved in
        const b = main.getBoundingClientRect();
        fn(e, e.clientX - b.left, e.clientY - b.top);
      }, { signal: off.signal });
      on("pointerdown", (e, x, y) => this.touch(e, x, y));
      on("pointermove", (e, x, y) => this.drift(e, x, y));
      main.addEventListener("touchstart", (e) => { if (this.held) e.preventDefault(); }, { passive: false, signal: off.signal });      // carrying something is not scrolling
      for (const t of ["pointerup", "pointercancel"]) on(t, (e) => this.release(e));
      const next = (ms) => setTimeout(() => {
        if (!this.ground.isConnected && this.view) return off.abort();
        next(this.habit() || 500);
      }, ms);
      next(2500);
      const smoke = () => { if (!this.ground.isConnected && this.view) return; this.wisp(); setTimeout(smoke, this.g?.small ? 1500 : 850); };
      setTimeout(smoke, 1500);
    },

    get busyTable() { return calm.matches || document.hidden || !this.g || !this.view || performance.now() < this.quiet || Boolean(document.querySelector(".mo")); },

    // Nothing to play, nothing to fetch: this hand may do as it likes.
    free(p) { const a = this.who[p]; return this.players.includes(p) && !a.rk && a.keys.at(-1).t <= performance.now() && this.view.turn !== p; },

    // A moment is coming: put everything down.
    hush() {
      const now = performance.now();
      this.quiet = now + 1500;
      if (this.g) for (const p of this.players.filter(Boolean)) if (this.who[p].idle > now) { const key = this.act(p); key(0.25, this.g.seat[p].home, 0, "rest"); this.who[p].idle = 0; }
    },

    // Keys in seconds of real time: habits do not hurry with the game.
    act(p) {
      const a = this.who[p], T = this.begin(p, performance.now());
      a.drum = 0;
      const key = (t, spot, lift, pose, e) => { a.keys.push(this.at(p, T + t * 1000, ...spot, lift, pose, e)); a.idle = T + t * 1000; this.wake(); };
      key.T = T;
      return key;
    },

    // Lifted over the cards people hold, instead of reaching in behind them. HandsScene.paint puts it down again.
    raise(p) { const a = this.who[p]; if (!a.up) { a.up = true; this.raised.append(a.low, a.top); } },
    lower(p) { const a = this.who[p]; if (a.up) { a.up = false; this.lowS.append(a.low); this.topS.append(a.top); } },

    away(p, by = 1) {      // off the table, back along the arm
      const { home, elbow } = this.g.seat[p], d = Math.hypot(elbow[0] - home[0], elbow[1] - home[1]) || 1, far = Math.min(this.g.small ? 200 : 470, (d / this.g.k) * 0.7) * by * this.g.k;
      return [home[0] + ((elbow[0] - home[0]) / d) * far, home[1] + ((elbow[1] - home[1]) / d) * far, home[2]];
    },

    /* ---------- habits ---------- */

    habit() {
      if (this.busyTable || (window.arenaTable?.tempo || 1) < 0.7) return 800;
      const now = performance.now(), yours = this.view.turn === 0 || this.view.passing;
      if (this.view.turn !== this.turnWas) { this.turnWas = this.view.turn; this.turnAt = now; }
      if (this.things.some((o) => o.drag)) return 500;
      const lost = this.things.find((o) => o.owner && !o.job && this.strayed(o) && now - o.since > 700 && this.free(o.owner));
      if (lost) { this.putBack(lost); return 1500; }
      if (!yours && this.view.turn != null) return 700;            // somebody is thinking: do not steal the scene
      const long = now - this.turnAt > 11000, all = [];
      for (const p of [1, 2, 3]) if (this.free(p)) for (const [name, odds] of Object.entries(this.habits(p, long))) if (odds && !this.lastHabit.includes(name)) all.push([p, name, odds]);
      if (!all.length) { this.lastHabit = []; return 900; }
      let n = Math.random() * all.reduce((s, q) => s + q[2], 0);
      const [p, name] = all.find((q) => (n -= q[2]) <= 0) || all[0];
      this.lastHabit = [name, ...this.lastHabit].slice(0, 3);
      this[name](p);
      return rnd(2600, 4600);
    },

    habits(p, long) {
      const small = this.g.small, has = (n) => this.things.some((o) => o.name === n && !o.job && !o.drag && !this.strayed(o));
      if (p === 1) return { smokes: 3, ashes: has("tray") ? 3 : 0, drinks: has("glass") ? 2 : 0, drums: long ? 5 : 1 };
      if (p === 2) return { straightens: has("specs") ? 3 : 0, cracks: small ? 0 : 2, beckons: long ? 6 : 0, taps: 1.5 };
      return { nails: 3, lips: has("lipstick") ? 2.5 : 0, ripples: long ? 4 : 1.5 };
    },

    // West
    smokes(p) {
      const key = this.act(p), { home } = this.g.seat[p], out = this.away(p);
      key(0.15, home, 0.2, "rest"); key(0.95, out, 0.7, "rest"); key(2.1, out, 0.7, "rest"); key(3, home, 0, "rest", "out");
      this.later(key.T, 2050, p, () => this.exhale());
    },
    ashes(p) {
      const tray = this.things.find((o) => o.name === "tray"), key = this.act(p), { home } = this.g.seat[p], q = BUILD.west.z * this.g.k;
      const r = home[2] - 34, [ax, ay] = this.root(), [u, v] = turn(r), [c, s] = turn(r + this.lean(Rig.POSES.west.smoke)), L = TIP - 10;
      const spot = (dy = 0) => [tray.x - (u * ax - v * ay + c * L) * q, tray.y - (v * ax + u * ay + s * L) * q + dy * this.g.k, r];      // the lit end over the middle of the tray
      key(0.55, spot(-14), 0.5, "rest");
      for (const t of [0.72, 1.02]) { key(t, spot(5), 0.1, "rest", "in"); key(t + 0.14, spot(-10), 0.4, "rest", "out"); }
      key(1.8, home, 0, "rest");
      for (const t of [720, 1020]) this.later(key.T, t, p, () => this.flick(tray));
    },
    drinks(p) {
      const o = this.things.find((q) => q.name === "glass"), key = this.act(p), out = [-300 * this.g.k, o.hy + 120 * this.g.k];
      this.take(p, o, key, [[1.25, out, 0.6], [2.2, out, 0.6]], 3.2);
      this.later(key.T, 1700, p, () => { this.sips = ((this.sips || 0) + 1) % 5; this.pour(o); });
    },
    drums(p) { this.drum(p, 1700); },

    // North
    straightens(p) {
      const o = this.things.find((q) => q.name === "specs"), key = this.act(p), { home } = this.g.seat[p], near1 = this.over(p, o.x, o.y), far = this.over(p, o.x + 4 * this.g.k, o.y);
      this.raise(p);
      key(0.5, near1, 0.3, "good"); key(0.62, near1, 0, "take"); key(0.8, far, 0, "take"); key(0.98, near1, 0, "take"); key(1.12, near1, 0.2, "good"); key(1.7, home, 0, "rest");
      this.later(key.T, 620, p, () => this.nudge(o, 4, 0, 5)); this.later(key.T, 800, p, () => this.nudge(o, 0, 0, 0));
    },
    cracks(p) {
      const key = this.act(p), { home } = this.g.seat[p], up = (d, r = 0) => [home[0], home[1] + d * this.g.k, home[2] + r];
      key(0.35, up(-14), 0.4, "bad"); key(0.75, up(-14, -5), 0.4, "bad"); key(1.05, up(12, 3), 0.25, SPREAD, "out"); key(1.6, up(12, 3), 0.25, SPREAD); key(2.1, home, 0, "rest");
    },
    beckons(p) {      // it is your turn, you know
      const key = this.act(p), { home } = this.g.seat[p], { small, k } = this.g, on = (d) => [home[0] + 26 * k, home[1] + (d + (small ? 70 : 40)) * k, 84];
      key(0.45, on(0), 0.5, POINT); 
      for (const t of [0.6, 0.95]) { key(t, on(16), 0, POINT, "in"); key(t + 0.16, on(0), 0.4, POINT, "out"); }
      key(1.5, on(0), 0.4, POINT); key(2, home, 0, "rest");
    },
    taps(p) { this.drum(p, 1500); },

    // East
    nails(p) {
      const key = this.act(p), { home } = this.g.seat[p], { small, k } = this.g, at = (r, d = 0) => [home[0] - (small ? 40 : 14) * k, home[1] - (24 + d) * k, home[2] + r];
      key(0.5, at(12), 0.7, SPREAD); key(1.05, at(24, 6), 0.8, SPREAD); key(1.6, at(4), 0.7, SPREAD); key(2.1, at(16, 4), 0.75, SPREAD); key(2.7, home, 0, "rest");
    },
    lips(p) {
      const o = this.things.find((q) => q.name === "lipstick"), key = this.act(p), out = [this.g.w + 300 * this.g.k, o.hy + 130 * this.g.k];
      this.take(p, o, key, [[1.2, out, 0.6], [2.3, out, 0.6]], 3.3);
    },
    ripples(p) { this.drum(p, 1900); },

    drum(p, ms) { this.who[p].drum = performance.now() + ms; this.wake(); },

    // How each of them takes a bad trick.
    sulk(p, key, t) {
      const { home } = this.g.seat[p], { k } = this.g, to = (dx = 0, dy = 0, r = 0) => [home[0] + dx * k, home[1] + dy * k, home[2] + r];
      if (p === 1) {            // the fist, twice
        for (const s of [0, 0.3]) { key(t + s + 0.14, to(-10, -6), 1, "bad", "out"); key(t + s + 0.21, to(), 0, "bad", "in"); }
        key(t + 0.75, home, 0, "bad"); key(t + 1.05, home, 0, "rest");
        const T = this.who[p].keys.at(-1).t - 1050 * this.tempo;
        for (const s of [210, 510]) this.later(T, s * this.tempo, p, () => this.jolt(1.6), true);
      } else if (p === 2) {     // closes up slowly, and draws back
        key(t + 0.35, to(0, -26), 0, "bad"); key(t + 0.8, to(0, -30), 0, "bad"); key(t + 1.15, home, 0, "rest");
      } else {                  // shakes it off
        [9, -9, 7, 0].forEach((r, i) => key(t + 0.14 + i * 0.13, to(6, -10, r), 0.6, "good")); key(t + 0.95, home, 0, "rest");
      }
    },

    // Run fn at T+ms, unless this hand has been called to something else by then.
    later(T, ms, p, fn, always = false) {
      const mark = this.who[p].keys.at(-1), until = T + ms - performance.now();
      setTimeout(() => { if (this.g && this.ground.isConnected && (always || this.who[p].keys.includes(mark))) fn(); }, Math.max(0, until));
    },

    /* ---------- things on the table ---------- */

    setThings(list) {
      const { k } = this.g, ash = this.things.find((o) => o.name === "tray")?.ash || 0;
      for (const o of this.things) o.el.remove();
      this.props.innerHTML = "";
      this.held = null;
      for (const p of [1, 2, 3]) this.who[p].job = null;
      this.things = list.map(([name, art, owner, x, y, r]) => {
        const el = document.createElementNS(SVG, "svg"), R = SIZE[name][1], box = [-R, -R, 2 * R, 2 * R];
        const [mx, my] = AT[name] || [0, 0], [c, s] = turn(r);
        x += (c * mx - s * my) * k; y += (s * mx + c * my) * k;      // placed by its middle, so that it turns in the hand
        el.setAttribute("class", `limb thing ${name}`);
        el.innerHTML = `<g class="in"><g transform="translate(${-mx} ${-my})">${art || TRAY}</g></g>`;
        fit(el, box, k);
        this.props.append(el);
        return { name, owner, el, sh: el.querySelector(".sh"), box, x, y, r, hx: x, hy: y, hr: r, vx: 0, vy: 0, vr: 0, since: 0, took: [], where: "", ash };
      });
      const tray = this.things.find((o) => o.name === "tray"), glass = this.things.find((o) => o.name === "glass");
      if (tray) this.sprinkle(tray);
      if (glass) this.pour(glass);
      const watch = this.things.find((o) => o.name === "watch");
      if (watch) {      // it keeps the time
        const d = new Date(), hands = [...watch.el.querySelectorAll("path")].find((q) => q.getAttribute("d") === "M0 2V-17M0 0L12 8");
        if (hands) hands.outerHTML = `<path d="M0 3V-15" stroke="${INK}" stroke-width="4.500" stroke-linecap="round" transform="rotate(${(d.getHours() % 12) * 30 + d.getMinutes() / 2})"/><path d="M0 3V-22" stroke="${INK}" stroke-width="3" stroke-linecap="round" transform="rotate(${d.getMinutes() * 6})"/>`;
      }
    },

    strayed(o) { return Math.hypot(o.x - o.hx, o.y - o.hy) > 7 * this.g.k || Math.abs(near(o.r, o.hr) - o.hr) > 6; },

    // Where the wrist goes for the fingertips to close on X,Y.
    over(p, X, Y) { return this.reach(p, X, Y, this.face(p, X, Y), this.pinch(p)); },
    pinch(p) { return BUILD[NAME[p]].hold - 30; },

    /* Reach for it, carry it through `by` and home again. The thing goes with the fingers from .on to .off. */
    take(p, o, key, by, end) {
      const a = this.who[p], { home } = this.g.seat[p], lead = clamp(Math.hypot(o.x - o.hx, o.y - o.hy) / (900 * this.g.k), 0, 0.3), at = 0.5 + lead;
      this.raise(p);
      key(at, this.over(p, o.x, o.y), 0.35, "good"); key(at + 0.12, this.over(p, o.x, o.y), 0, "take", "in");
      for (const [t, [x, y], lift] of by) key(t + lead, this.over(p, x, y), lift, "take");
      const put = by.length ? by.at(-1)[0] + lead + 0.75 : at + 0.12 + 0.45 + lead;
      key(put, this.over(p, o.hx, o.hy), 0, "take"); key(put + 0.1, this.over(p, o.hx, o.hy), 0.15, "good", "out"); key(Math.max(end, put + 0.6), home, 0, "rest");
      o.job = a.job = { o, p, on: key.T + (at + 0.12) * 1000, off: key.T + put * 1000, far: by.length > 0 };
      o.vx = o.vy = o.vr = 0;
    },

    putBack(o) { this.take(o.owner, o, this.act(o.owner), [], 0); },

    // HandsScene.begin: the hand is wanted elsewhere from t on.
    letGo(p, t) {
      const a = this.who[p], j = a.job;
      a.idle = 0;
      this.lower(p);
      if (!j) return;
      if (t <= j.on) { j.o.job = null; a.job = null; } else j.off = Math.min(j.off, t);
    },

    nudge(o, x, y, r) { const { k } = this.g; o.tx = o.hx + x * k; o.ty = o.hy + y * k; o.tr = o.hr + r; this.wake(); },

    moveThings(now) {
      const { k, w, S } = this.g, dt = Math.min(0.05, (now - (this.movedAt || now)) / 1000);
      this.movedAt = now;
      let live = false;
      for (const o of this.things) {
        const j = o.job;
        if (j) {
          live = true;
          if (now >= j.on) {
            const h = this.sample(j.p, Math.min(now, j.off)), [gx, gy] = this.grip(j.p, h, this.pinch(j.p));
            if (!j.from) this.raised.prepend(o.el);      // it comes along, over the cards and under the fingers
            j.from ||= { dx: o.x - gx, dy: o.y - gy, r: o.r, h: h.r };
            const u = ease.io(clamp((now - j.on) / (j.off - j.on || 1), 0, 1)), whole = now < j.off;
            o.x = gx + j.from.dx * (1 - u); o.y = gy + j.from.dy * (1 - u);
            o.r = near(j.from.r, o.hr) + (o.hr - near(j.from.r, o.hr)) * u + (whole ? Math.sin(u * Math.PI) * 14 : 0);
            if (!whole) { o.job = null; this.who[j.p].job = null; o.since = now; this.props.append(o.el); if (!this.strayed(o)) { o.x = o.hx; o.y = o.hy; o.r = o.hr; } if (o.name === "glass") this.slosh(o, 1.4); }
          }
        } else if (o.drag) {
          live = true;
          const d = o.drag, e = 1 - Math.exp(-dt * 26), x = o.x + (d.x + d.ox - o.x) * e, y = o.y + (d.y + d.oy - o.y) * e;
          if (dt) { o.vx += ((x - o.x) / dt - o.vx) * 0.35; o.vy += ((y - o.y) / dt - o.vy) * 0.35; }
          o.x = x; o.y = y;
          o.r += clamp((d.ox * o.vy - d.oy * o.vx) * -0.0006 / k, -160, 160) * dt;
        } else if (o.tx !== undefined) {
          const e = 1 - Math.exp(-dt * 14);
          o.x += (o.tx - o.x) * e; o.y += (o.ty - o.y) * e; o.r += (o.tr - o.r) * e;
          if (Math.abs(o.tx - o.x) + Math.abs(o.ty - o.y) + Math.abs(o.tr - o.r) < 0.1) { o.x = o.tx; o.y = o.ty; o.r = o.tr; o.tx = undefined; } else live = true;
        } else if (Math.hypot(o.vx, o.vy) > 4 || Math.abs(o.vr) > 3) {
          live = true;
          const f = Math.exp(-dt * 4.2), R = SIZE[o.name][0] * k;
          o.x += o.vx * dt; o.y += o.vy * dt; o.r += o.vr * dt; o.vx *= f; o.vy *= f; o.vr *= f; o.since = now;
          if ((o.x < R && o.vx < 0) || (o.x > w - R && o.vx > 0)) { o.vx *= -0.4; o.vr *= -0.6; }
          if ((o.y < R && o.vy < 0) || (o.y > S - R && o.vy > 0)) { o.vy *= -0.4; o.vr *= -0.6; }
        }
        const at = `${o.x.toFixed(1)} ${o.y.toFixed(1)} ${o.r.toFixed(1)}`;
        if (at !== o.where) { o.where = at;
          shift(o.el, o.x, o.y, o.name === "glass" ? 0 : o.r, 1, 1, o.box, k);
          if (o.sh && Math.abs(o.r - (o.lit ?? 999)) > 2) {      // however it turns, the light stays where it is
            const [c, s] = turn(-o.r), { x, y } = o.sh.dataset;
            o.lit = o.r;
            o.sh.setAttribute("transform", `translate(${(x * c - y * s).toFixed(1)} ${(x * s + y * c).toFixed(1)})`);
          }
        }
      }
      return live;
    },

    // Something came down hard: everything on the table hops.
    jolt(hard = 1) {
      if (calm.matches) return;
      for (const o of this.things) {
        if (o.name === "glass") this.slosh(o, 0.5 * hard); else if (hard < 1.4) continue;
        o.el.firstElementChild.animate([0, 1, -0.7, 0.4, 0].map((v) => ({ transform: `translate(${v * 4 * hard}px, ${-Math.abs(v) * 4 * hard}px) rotate(${v * hard * 1.5}deg)` })), { duration: 260 + 60 * hard, easing: "ease-out" });
      }
    },

    // The glass narrows, so less of it is a smaller round. After the fourth, somebody fills it up.
    pour(o) { o.el.querySelector(".drink").style.transform = `scale(${1 - (this.sips || 0) * 0.055})`; },
    slosh(o, hard = 1) {
      const ice = o.el.querySelector(".ice"), a = o.ice || 0, b = (o.ice = a + rnd(16, 40) * hard * (Math.random() < 0.5 ? -1 : 1));
      ice.style.transform = `rotate(${b}deg)`;
      ice.animate([a, b + (b - a) * 0.35, b - (b - a) * 0.15, b].map((q) => ({ transform: `rotate(${q}deg)` })), { duration: 1100, easing: "ease-out" });
    },

    /* ---------- smoke ---------- */

    // Where it leaves the hand, and which way it points, for these fingers.
    root() { const w = WHO.west; return [w.kx[1] - 12, (w.ky[0] + w.ky[1]) / 2]; },
    lean(pose) { return pose.t[4] || 0; },

    light(el, q) {
      for (const e of [el.cigar, el.stub]) fit(e, CIGAR, q);
      el.cigar.innerHTML = ART;
      el.stub.innerHTML = `<path d="${BODY}"/><path d="${ASH}"/>`;
    },

    smoker(a, h, pose, m, dx, dy) {
      const [ax, ay] = this.root(), [c, s] = turn(h.r), z = a.q * m, x = (c * ax - s * ay) * z, y = (s * ax + c * ay) * z, r = h.r + this.lean(pose);
      shift(a.el.cigar, h.x + x, h.y + y, r, m, m, CIGAR, a.q);
      shift(a.el.stub, h.x + x + dx * 1.3, h.y + y + dy * 1.3, r, m, m, CIGAR, a.q);
      const [u, v] = turn(r);
      this.tip = [h.x + x + u * TIP * z, h.y + y + v * TIP * z];
    },

    cloud(path, x, y, size, steps, ms, fill = CREAM) {
      if (this.air.childElementCount > 14) return;
      const el = document.createElementNS(SVG, "svg");
      el.setAttribute("class", "limb smoke"); el.setAttribute("viewBox", "-70 -70 140 140");
      Object.assign(el.style, { width: `${size}px`, height: `${size}px`, left: `${x - size / 2}px`, top: `${y - size / 2}px` });
      el.innerHTML = `<path d="${path}" fill="${fill}"/>`;
      this.air.append(el);
      el.animate(steps, { duration: ms, easing: "linear", fill: "both" }).finished.then(() => el.remove(), () => el.remove());
    },

    wisp() {
      if (this.busyTable || !this.tip || !this.players.includes(1)) return;
      const [x, y] = this.tip, { k, S } = this.g;
      if (x < 4 || y < 4 || y > S + 30) return;
      const size = 118 * k, i = Math.floor(Math.random() * 3), lean = rnd(-14, 14), side = rnd(-10, 26) * k;
      this.cloud(WISP[i], x, y - size * 0.4, size, [
        { transform: `translate(0, ${size * 0.34}px) rotate(${lean * 0.3}deg) scale(.22, .3)`, opacity: 0 },
        { transform: `translate(${side * 0.25}px, ${size * 0.12}px) rotate(${lean * 0.5}deg) scale(.42, .62)`, opacity: 0.42, offset: 0.2 },
        { transform: `translate(${side * 0.6}px, ${-size * 0.4}px) rotate(${lean}deg) scale(.8, 1)`, opacity: 0.25, offset: 0.6 },
        { transform: `translate(${side}px, ${-size * 0.95}px) rotate(${lean * 1.6}deg) scale(1.35, 1.3)`, opacity: 0 }], 3000);
    },

    exhale() {      // from somewhere behind the edge of the table: one cloud, made of several
      if (this.busyTable) return;
      const { k, small } = this.g, y = this.g.seat[1].home[1] - 80 * k, box = document.createElement("div");
      box.className = "breath";
      this.air.append(box);
      for (let i = 0; i < 6; i++) {
        const size = rnd(90, 170) * k, far = (small ? 150 : 330) * k * (0.35 + i * 0.13), up = rnd(-60, 34) * k, el = document.createElementNS(SVG, "svg");
        el.setAttribute("class", "limb smoke"); el.setAttribute("viewBox", "-70 -70 140 140"); el.innerHTML = `<path d="${PUFF}" fill="${CREAM}"/>`;
        Object.assign(el.style, { width: `${size}px`, height: `${size}px`, left: `${-size}px`, top: `${y - size / 2}px` });
        box.append(el);
        el.animate([{ transform: "scale(.3)" }, { transform: `translate(${far * 0.7 + size * 0.5}px, ${up * 0.4}px) rotate(${rnd(-10, 10)}deg) scale(.85)`, offset: 0.35, easing: "ease-out" }, { transform: `translate(${far + size * 0.5}px, ${up}px) rotate(${rnd(-30, 30)}deg) scale(1.35)` }], { duration: 2700, delay: i * 50, easing: "ease-out", fill: "both" });
      }
      box.animate([{ opacity: 0 }, { opacity: 0.36, offset: 0.12 }, { opacity: 0.26, offset: 0.5 }, { opacity: 0 }], { duration: 2700, fill: "both" }).finished.then(() => box.remove(), () => box.remove());
    },

    flick(tray) { tray.ash = Math.min(9, tray.ash + 1); this.sprinkle(tray); },
    sprinkle(tray) {
      const bits = [[-4, 2, 7], [8, -7, 5], [-13, -6, 4.5], [5, 11, 6], [-10, 13, 4], [17, 4, 4], [-1, -16, 4.5], [-19, 5, 3.5], [14, 15, 3.5]];
      tray.el.querySelector(".ash").innerHTML = bits.slice(0, tray.ash).map(([x, y, r], i) => `<g transform="translate(${x} ${y}) rotate(${i * 67})"><path d="M${-r * 1.3} ${r * 0.2}L${-r * 0.5} ${-r * 0.8}L${r * 0.6} ${-r * 0.7}L${r * 1.3} 0L${r * 0.5} ${r * 0.8}L${-r * 0.7} ${r * 0.7}Z" fill="#8d8288"/><path d="M${-r * 1.3} ${r * 0.2}L${-r * 0.5} ${-r * 0.8}L${r * 0.6} ${-r * 0.7}L${r * 0.2} ${r * 0.1}Z" fill="#cbc0be"/></g>`).join("");
    },

    /* ---------- you ---------- */

    // Whose hand, or whose cards, are under this point?
    handAt(x, y) {
      const { k, kh, seat } = this.g, inHand = (n, h, q, flip, long) => {
        const [c, s] = turn(h.r), dx = x - h.x, dy = y - h.y, u = (dx * c + dy * s) / q, v = ((-dx * s + dy * c) / q) * flip, w = WHO[n];
        return u > -long && u < 188 * (n === "north" ? 1.16 : n === "east" ? 0.92 : 1) && v > (u > 20 && u < 110 ? -78 : -54) && v < 56 * (w.wrist / 34 + 1) / 1.7;
      };
      for (const p of [1, 2, 3]) {
        if (!this.players.includes(p)) continue;
        const n = NAME[p], b = BUILD[n], a = this.who[p], now = performance.now();
        if (inHand(n, this.sample(p, now), b.z * k, b.flip, 150)) return p;
        if (inHand(n, seat[p].keep, b.z * kh, seat[p].keep.flip, 90)) return p;
        const [fx, fy, axis] = seat[p].fan, d = Math.hypot(x - fx, y - fy) / kh, off = Math.abs(near(Math.atan2(y - fy, x - fx) / RADS, axis) - axis);
        if (a.count > 0 && d > 14 && d < 178 && off < 58) return p;
      }
      return 0;
    },

    thingAt(x, y) { const { k } = this.g; return this.things.findLast((o) => !o.job && Math.hypot(x - o.x, y - o.y) < Math.max(26, SIZE[o.name][0] * k)); },

    // The game always comes first: a card of yours, a button or a scene playing are not the table.
    mine(e, x, y) { return e.target.closest("button, a, select, input, .tc.in-hand") || y > this.g.S + 24 || (window.arenaTable?.handIndexAt(x, y) ?? -1) >= 0 || window.arenaTable?.drag; },

    touch(e, x, y) {
      if (e.button !== 0 || this.held || this.busyTable || this.mine(e, x, y)) return;
      const p = this.handAt(x, y);
      if (p) return this.swat(p, x, y, e.pointerType === "mouse");
      const o = this.thingAt(x, y);
      if (!o) return;
      const now = performance.now();
      o.took = o.took.filter((t) => now - t < 14000);
      if (o.owner && o.took.length >= 2 && this.free(o.owner)) { o.took = []; return this.swat(o.owner, x, y, e.pointerType === "mouse"); }      // that is enough of that
      o.took.push(now);
      o.tx = undefined; o.vr = 0;
      o.drag = { id: e.pointerId, x, y, sx: x, sy: y, ox: o.x - x, oy: o.y - y };
      this.held = o;
      this.main.classList.add("holding");
      try { this.main.setPointerCapture(e.pointerId); } catch { /* already gone */ }
      this.wake();
    },

    drift(e, x, y) {
      const o = this.held;
      if (o && e.pointerId === o.drag.id) {
        const R = SIZE[o.name][0] * this.g.k * 0.7;
        o.drag.x = clamp(x, R - o.drag.ox, this.g.w - R - o.drag.ox); o.drag.y = clamp(y, R - o.drag.oy, this.g.S - R - o.drag.oy);
        return;
      }
      if (e.pointerType !== "mouse") return;
      if (this.cursor) { this.cursor.x = x; this.cursor.y = y; }
      const what = !this.g || calm.matches || this.mine(e, x, y) ? "" : this.handAt(x, y) ? "hand" : this.thingAt(x, y) ? "thing" : "";
      if (what !== this.under) { this.under = what; this.main.classList.toggle("over-hand", what === "hand"); this.main.classList.toggle("over-thing", what === "thing"); }
    },

    release(e) {
      const o = this.held;
      if (!o || e.pointerId !== o.drag.id) return;
      const { k } = this.g, still = Math.hypot(o.drag.x - o.drag.sx, o.drag.y - o.drag.sy) < 5, { ox, oy } = o.drag;
      o.drag = null; this.held = null; o.since = performance.now();
      if (o.name === "glass") this.slosh(o, 1.6);
      this.main.classList.remove("holding");
      if (still) {      // a poke: it skids away from the finger
        const d = Math.hypot(ox, oy) || 1;
        o.vx = (ox / d) * 230 * k; o.vy = (oy / d) * 230 * k; o.vr = (Math.random() < 0.5 ? -1 : 1) * rnd(70, 150);
      } else { const v = Math.hypot(o.vx, o.vy), top = 1500 * k, z = v > top ? top / v : 1; o.vx *= z; o.vy *= z; o.vr = clamp(o.vx * 0.22, -260, 260); }
      this.wake();
    },

    /* Touch a hand and it swats you, each in their own way. Keep at it and they have had enough. */
    swat(p, x, y, mouse) {
      const a = this.who[p], now = performance.now(), { k, seat } = this.g, { home } = seat[p];
      if (a.flight && now < a.flight.land || a.rk || now < (a.sore || 0)) return;
      const list = this.pokes[p] = [...this.pokes[p].filter((t) => now - t < 9000), now];
      this.guard(p);
      if (list.length > 2) { this.pokes[p] = []; return this.enough(p, x, y, mouse); }
      const key = this.act(p), r = this.face(p, x, y), palm = p === 2 ? 200 : 112, on = (dx = 0, dy = 0, q = 0, d = palm) => this.reach(p, x + dx * k, y + dy * k, r + q, d), [u, v] = turn(r);
      this.raise(p);
      const hit = (ms, hard) => this.later(key.T, ms, p, () => this.smack(x, y, u, v, hard, mouse && ms < 400));
      if (p === 1) {            // the whole hand, flat
        key(0.18, on(-105 * u, -105 * v - 30, -24), 1.8, "good", "out"); key(0.26, on(), 0, "play", "in"); key(0.5, on(), 0, "play"); key(0.95, home, 0, "rest"); hit(260, 1.8);
      } else if (p === 2) {     // one long finger, flicked
        key(0.24, on(-34 * u, -34 * v), 0.4, COCK); key(0.36, on(-30 * u, -30 * v), 0.4, COCK); key(0.42, on(8 * u, 8 * v), 0.2, "play", "in"); key(0.62, on(8 * u, 8 * v), 0.2, "play"); key(1.1, home, 0, "rest"); hit(395, 0.8);
      } else {                  // two quick slaps, and a flutter
        key(0.14, on(-80 * u, -80 * v - 26, 26), 1.5, "good", "out"); key(0.22, on(0, 0, -6), 0, "play", "in"); key(0.33, on(-64 * u, -64 * v - 22, 24), 1.3, "good", "out"); key(0.41, on(0, 0, -6), 0, "play", "in");
        key(0.6, on(-50 * u, -50 * v, 8), 0.5, "good", "out"); key(1.05, home, 0, "rest"); hit(220, 1); hit(410, 1);
      }
      a.sore = key.T + 450;
    },

    enough(p, x, y, mouse) {
      const key = this.act(p), a = this.who[p], { home } = this.g.seat[p], { k, small } = this.g, to = (dx = 0, dy = 0, r = 0) => [home[0] + dx * k, home[1] + dy * k, home[2] + r];
      this.raise(p);
      if (p === 1) {            // bangs the table; everything jumps
        const [hx, hy] = small ? [40, 0] : [30, -10];
        for (const [i, t] of [0.2, 0.62].entries()) { key(t, to(hx - 20, hy - 20), 1, "bad", "out"); key(t + 0.1, to(hx, hy), 0, "bad", "in"); this.later(key.T, (t + 0.1) * 1000, p, () => { this.jolt(3 + i); this.quake(1 + i * 0.6); }); }
        key(1.25, to(hx, hy), 0, "bad"); key(1.7, home, 0, "rest");
        if (mouse) this.later(key.T, 300, p, () => this.knock(x, y, 0.6, -1));
      } else if (p === 2) {     // no, no, no
        const on = (r) => to(10, small ? 90 : 46, r);
        key(0.4, on(0), 0.7, POINT); for (let i = 0; i < 5; i++) key(0.55 + i * 0.17, on(i % 2 ? 13 : -13), 0.7, POINT); key(1.6, on(0), 0.7, POINT); key(2.1, home, 0, "rest");
      } else {                  // leaves, and lets you wait
        key(0.2, to(0, -10, 8), 0.6, "good", "out"); key(0.75, this.away(p, 1.15), 0.5, "good", "in"); key(3.1, this.away(p, 1.15), 0, "rest"); key(3.9, home, 0, "rest", "out");
      }
      a.sore = key.T + 1700;
    },

    // The held cards are pulled out of your reach for a moment.
    guard(p) {
      const d = 16 * this.g.kh, [x, y] = { 1: [-d, -d * 0.4], 2: [0, -d], 3: [d, -d * 0.4] }[p];
      this.who[p].fan.animate([{ transform: "none" }, { transform: `translate(${x}px, ${y}px)`, offset: 0.2 }, { transform: `translate(${x}px, ${y}px)`, offset: 0.65 }, { transform: "none" }], { duration: 900, easing: "ease-out" });
    },

    quake(n) {
      for (const el of this.main.querySelectorAll(".scene.room, .scene.held")) el.animate([0, 1, -0.7, 0.4, 0].map((v) => ({ transform: `translate(0, ${v * 4 * n}px)` })), { duration: 240, easing: "ease-out" });
    },

    smack(x, y, u, v, hard, mouse) {
      this.jolt(hard);
      const el = document.createElement("div"), size = 150 * Math.max(0.7, this.g.k) * (0.7 + hard * 0.25);
      el.className = "smack"; el.innerHTML = HIT;
      Object.assign(el.style, { width: `${size}px`, height: `${size}px`, left: `${x - size / 2}px`, top: `${y - size / 2}px` });
      this.air.append(el);
      el.animate([{ transform: "scale(.35)", opacity: 1 }, { transform: "scale(1) rotate(6deg)", opacity: 1, offset: 0.45 }, { transform: "scale(1.18) rotate(9deg)", opacity: 0 }], { duration: 300, easing: "ease-out" }).finished.then(() => el.remove(), () => el.remove());
      if (mouse) this.knock(x, y, u, v);
    },

    // The pointer itself is knocked out of your hand, and comes back.
    knock(x, y, u, v) {
      if (this.cursor) return;
      const el = document.createElement("div"), { main } = this, c = this.cursor = { x, y }, t0 = performance.now(), far = 120 + 50 * this.g.k, s = Math.random() < 0.5 ? -1 : 1;
      el.className = "stray"; el.innerHTML = ARROW;
      this.air.append(el);
      main.classList.add("knocked");
      const go = (now) => {
        const t = Math.min(1, (now - t0) / 720), out = t < 0.3 ? ease.out(t / 0.3) : 1 - ease.io((t - 0.3) / 0.7);
        el.style.transform = `translate(${c.x - 3 + u * far * out}px, ${c.y - 2 + v * far * out}px) rotate(${s * 200 * out}deg)`;
        if (t < 1 && el.isConnected) return requestAnimationFrame(go);
        el.remove(); this.cursor = null; main.classList.remove("knocked");
      };
      go(t0);
    },
  };
  Object.defineProperties(HandsScene.prototype, Object.getOwnPropertyDescriptors(Life));
})();
