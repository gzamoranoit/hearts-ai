/* =====================================================================
   Trick-Taking Arena: the "Turf war" look
   Nobody sits at this table. Each player IS a wall of the room, cropped so
   close that only an eye, a snout or a beak leans in over the table. Walls
   move: do well and yours pushes in, take a beating and it caves. The table
   takes the colour of the suit that was led, then of whoever won the trick.

   Same shape as the other looks (see scene-paper.js, whose card art and
   springs it borrows). Works for 2, 3 or 4 players and for pairs.
   Seats are relative to the viewer: 0 you, 1 west, 2 north, 3 east.
   Styles live in turf.css, on top of classic.css.
   ===================================================================== */
(() => {
  "use strict";

  const { SUIT, FACE, DEEP, COURT, BURST, Spring, eye } = PaperScene.kit;
  const INK = "#2b1158", CREAM = "#fff6e3", FAR = 4000;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const mix = (a, b, t) => a + (b - a) * t;
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)");

  // wall, deep, light, and the table once it is theirs with the ink that reads on it
  const COAT = {
    0: { wall: "#ffd12e", deep: "#ffb300", light: "#fff0b0", floor: "#ffb91f", on: INK },
    1: { wall: "#ff6a3d", deep: "#d8431f", light: "#ffd9c2", floor: "#c4341a", on: CREAM },
    2: { wall: "#6a35c9", deep: "#4a1f96", light: "#b996ff", floor: "#4a1f96", on: CREAM },
    3: { wall: "#0b8f69", deep: "#04694f", light: "#8ff0c0", floor: "#056249", on: CREAM },
  };
  // In pairs there are two colours in the room: yours and theirs.
  const PAIRS = { 0: COAT[0], 2: { ...COAT[0], wall: "#ffc21f" }, 1: COAT[2], 3: { ...COAT[2], wall: "#5f2cba" } };
  const FELT = [["#12b07c", "#078058"], ["#ffa41c", "#f07a0c"], ["#2a3df0", "#1826b8"], ["#e8305a", "#b3123f"]];
  const REST = "#2b1158";

  /* ---------- faces: origin is where the face meets the wall's edge ---------- */

  const mouth = (d, cls, w) => `<path class="mouth ${cls}" d="${d}" fill="none" stroke="${INK}" stroke-width="${w}" stroke-linecap="round"/>`;
  const FACES = {
    // the snout runs off the left of the screen, so it fits a wall of any width
    1: (c, eyeX, jaw) => `
      <path d="M8-60Q46-34 92-8Q104 8 86 22L8 52Z" fill="${INK}" opacity=".24" transform="translate(6 14)"/>
      <path d="M-30-86L4-64Q46-34 92-8Q104 8 86 22L-40 84Z" fill="${c.wall}"/>
      <path d="M${eyeX - 30}-330L${eyeX + 96}-196L${eyeX - 42}-146Z" fill="${c.deep}"/>
      <g class="jaw"><path d="M90 6Q100 14 84 24L-${FAR} ${24 + FAR * jaw}V${FAR * -0.1}L-60-10Q30 6 90 6Z" fill="${CREAM}"/>
      ${mouth("M54 32Q-20 40-92 72", "flat", 9)}${mouth("M50 36Q-30 22-84 88", "frown", 9)}${mouth("M58 26Q-26 88-104 40", "smile", 9)}</g>
      <ellipse cx="86" cy="4" rx="25" ry="21" fill="${INK}"/><ellipse cx="80" cy="-4" rx="7" ry="4.5" fill="#fff" opacity=".85"/>
      <circle cx="${eyeX + 4}" cy="-88" r="47" fill="${INK}" opacity=".18"/>${eye(eyeX, -96, 46, "#ffc93d", c.wall, 1)}`,
    2: (c) => `
      ${[-1, 1].map((s) => `<circle cx="${s * 106 + 5}" cy="-66" r="94" fill="${INK}" opacity=".24"/>`).join("")}
      ${eye(-106, -80, 92, "#ffb31c", c.wall, -1)}${eye(106, -80, 92, "#ffb31c", c.wall, 1)}
      <path d="M-30-56H40L6 40Z" fill="${INK}" opacity=".24"/><path d="M-36-70Q0-84 36-70Q30-10 0 26Q-30-10-36-70Z" fill="#ff6a3d"/><path d="M-36-70Q0-84 36-70Q34-48 28-30Q0-46-28-30Q-34-48-36-70Z" fill="#ff8f4d"/>
      <path class="brow" d="M-${FAR}-${FAR}L-236-206L-62-150L0-92L62-150L236-206L${FAR}-${FAR}Z" fill="${c.deep}"/>`,
    3: (c, eyeX) => `
      <circle cx="${eyeX + 128}" cy="-226" r="74" fill="${c.deep}"/><circle cx="${eyeX + 128}" cy="-226" r="38" fill="${c.light}"/>
      <ellipse cx="30" cy="44" rx="104" ry="96" fill="${INK}" opacity=".2"/>
      <ellipse cx="24" cy="30" rx="104" ry="96" fill="${c.light}"/>
      ${mouth("M-42 60Q10 100 66 66", "flat", 10)}${mouth("M-38 92Q12 44 66 90", "frown", 10)}${mouth("M-50 48Q8 132 78 52", "smile", 10)}
      <ellipse cx="-40" cy="-10" rx="42" ry="32" fill="${INK}"/><ellipse cx="-52" cy="-22" rx="11" ry="6" fill="#fff" opacity=".85"/>
      <circle cx="${eyeX + 4}" cy="-94" r="37" fill="${INK}" opacity=".18"/>${eye(eyeX, -102, 36, "", c.wall, 1)}`,
  };

  // The coat fills the wall behind the face, cut from the same paper a shade deeper.
  const FUR = {
    0: (c, w, h, g) => [[0.1, 0.9], [0.2, 0.62], [0.8, 0.62], [0.9, 0.9]].map(([x, t]) => {
      const X = w * x, b = w * 0.024, y = g.S + (h - g.S) * (1 - t) + 14, lean = (x < 0.5 ? 1 : -1) * w * 0.03;
      return `<path d="M${X - b} ${h + 40}Q${X - b * 0.4 + lean * 0.4} ${(y + h) / 2} ${X + lean} ${y}Q${X + b * 0.9 + lean * 0.4} ${(y + h) / 2} ${X + b} ${h + 40}Z"/>`;
    }).join(""),
    1: (c, w, h, g) => {
      const n = 7, H = g.S + 120;
      return Array.from({ length: n }, (_, i) => {
        const y = (H / n) * i - 30, len = g.W * [0.5, 0.86, 0.62, 0.4, 0.74, 0.92, 0.56][i], t = H / n;
        return `<path d="M-60 ${y}L${len} ${y + t * 0.95}L-60 ${y + t * 0.72}Z"/>`;
      }).join("");
    },
    2: (c, w, h, g) => {
      const u = clamp(w * 0.075, 40, 112), rows = Math.ceil((g.sides ? g.N : g.S) / (u * 0.62)) + 2;
      let d = "";
      for (let r = 0; r < rows; r++) for (let x = -u + (r % 2) * (u / 2); x < w + u; x += u) d += `M${x} ${r * u * 0.62 - u * 0.5}a${u / 2} ${u * 0.52} 0 0 0 ${u} 0h-${u * 0.16}a${u * 0.34} ${u * 0.36} 0 0 1 -${u * 0.68} 0Z`;
      return `<path d="${d}"/>`;
    },
    3: (c, w, h, g) => {
      const x = w + g.W * 0.12, y = g.S * 0.52;
      return [0.72, 1.12, 1.52, 1.92].map((r) => `<circle cx="${x}" cy="${y}" r="${g.W * r}" fill="none" stroke="currentColor" stroke-width="${g.W * 0.13}"/>`).join("");
    },
  };

  class TurfScene {
    constructor({ main, seats, trickArea, hud, plaque = null }) {
      Object.assign(this, { main, seats, trickArea, hud, plaque });
      this.players = [0, 1, 2, 3];
      this.teams = null;
      document.body.classList.add("classic", "turf");
      main.insertAdjacentHTML("afterbegin", `
        <svg class="scene" aria-hidden="true">
          <defs>${[0, 1, 2, 3].map((p) => `<clipPath id="turf-${p}"><path/></clipPath>`).join("")}</defs>
          <rect class="floor" x="-20" y="-20" width="9999" height="9999" fill="${REST}"/>
          <circle class="flood" r="0" fill="${REST}"/>
          <g class="lead"><path/></g>
          <g class="arrow"><path d="M-46 24V-8H-86L0-92L86-8H46V24Q46 62 0 62Q-46 62-46 24Z"/></g>
          ${[1, 3, 2, 0].map((p) => `<g class="wall" data-p="${p}">
            <path class="cast"/><path class="ply"/><path class="coat"/><g clip-path="url(#turf-${p})"><g class="fur"></g></g>
            <g class="head" data-p="${p}" data-mood="idle"></g></g>`).join("")}
        </svg>
        <div class="grain" aria-hidden="true"></div>
        <div class="pop" aria-hidden="true"></div>`);
      document.body.insertAdjacentHTML("beforeend", `<svg width="0" height="0" style="position:absolute" aria-hidden="true">${ClassicScene.DEFS}</svg>`);
      for (const a of document.querySelectorAll(".mode-switch a")) a.search = "?look=turf";
      const q = (s) => main.querySelector(s);
      this.svg = q(".scene"); this.pop = q(".pop"); this.floor = q(".floor"); this.flood = q(".flood");
      this.lead = q(".lead"); this.arrow = q(".arrow");
      this.wall = [0, 1, 2, 3].map((p) => {
        const el = q(`.wall[data-p="${p}"]`);
        return { el, edge: [...el.querySelectorAll(":scope > path"), this.svg.querySelector(`#turf-${p} path`)], coat: el.querySelector(".coat"), fur: el.querySelector(".fur"),
          face: el.querySelector(".head"), mood: "idle", pupils: [],
          push: new Spring(0, 150, 13), sq: new Spring(0, 260, 15), lean: new Spring(0, 190, 17), lx: new Spring(0, 160, 24), ly: new Spring(0.6, 160, 24) };
      });
      this.leadS = new Spring(0, 220, 17);
      this.floodS = new Spring(1, 46, 13);
      this.arrowS = new Spring(0, 200, 17);
      this.floorTone = REST;
      this.standing = [0, 0, 0, 0]; this.shove = [0, 0, 0, 0];
      this.moodUntil = 0; this.pointer = null; this.view = null; this.g = null;
      this.ground(REST, CREAM);

      main.addEventListener("pointermove", (e) => {
        const b = main.getBoundingClientRect();
        this.pointer = { x: e.clientX - b.left, y: e.clientY - b.top };
        this.look();
      });
      main.addEventListener("pointerleave", () => { this.pointer = null; this.look(); });
      this.blink();
    }

    coat(p) { return (this.teams ? PAIRS : COAT)[p]; }

    /* ---------- layout, in real pixels ---------- */

    geometry(twoRows = this.g?.asked) {
      const w = this.main.clientWidth, h = this.main.clientHeight, small = w < 640;
      const two = small && h >= 560 && !!twoRows;
      if (this.g && this.g.w === w && this.g.h === h && this.g.two === two) return this.g.cards;
      const north = this.players.includes(2), sides = this.players.includes(1);
      const cw = Math.round(small ? clamp(two ? Math.min(w * 0.235, h * 0.142) : Math.min(w * 0.205, h * 0.145), 50, 108) : clamp(Math.min(w * 0.086, h * 0.142), 58, 132));
      const ch = cw * 1.4;
      const handW = Math.min(w - (small ? 10 : 24), cw * 8.7), side = (w - handW) / 2;
      const wide = side > 176, row = wide ? 0 : small ? 58 : 66;
      const lift = two ? Math.round(ch * 0.5) : 0;
      const S = Math.round(h - ch - lift - (wide ? 50 : 34) - row);
      const W = Math.round(!sides ? w * (small ? 0.07 : 0.17) : small ? w * 0.215 : clamp(w * 0.262, 150, 470)), E = w - W;
      const N = Math.round(north ? clamp(S * (sides ? 0.335 : 0.4), 84, small ? 150 : 280) : S * 0.3);
      const cx = w / 2;
      const k = {
        1: small ? 0.36 : Math.min(W / 370, S / 560),
        2: Math.min(N / (sides ? 196 : 186), w * (small ? 0.00145 : sides ? 0.00085 : 0.0013)),
      };
      k[3] = k[1];
      const top = north ? N + 24 * k[2] + 10 : S * 0.17, room = S - top - (small ? 10 : 16);
      const gap = small ? 0.96 : 1.24;
      const tw = Math.min(cw * 1.02, sides ? (E - W) / (small ? 3.05 : 4.1) : 999, room / 1.4 / 2.1), th = tw * 1.4;
      const cy = top + room / 2;
      const g = this.g = { w, h, two, asked: twoRows, small, wide, north, sides, S, N, W, E, cx, cy, k, amp: Math.min(w, h) * (small ? 0.05 : 0.09) };
      g.noseY = { 1: mix(N, S, small ? 0.3 : 0.31), 3: mix(N, S, small ? 0.3 : 0.3) };
      const spots = [
        { x: cx, y: cy + th * 0.53, r: -3 }, { x: cx - tw * gap, y: cy, r: -8 },
        { x: cx, y: cy - th * 0.53, r: 3 }, { x: cx + tw * gap, y: cy, r: 8 },
      ];
      if (!north && !small) { spots[1].y -= th * 0.24; spots[3].y -= th * 0.24; }
      // played cards come out of the mouths, and tricks go back in
      const nest = [{ x: wide ? side * 0.45 : 46, y: wide ? h - ch * 0.6 : S + 36 }, { x: W + 20 * k[1], y: g.noseY[1] + 20 }, { x: cx, y: N }, { x: E - 10 * k[3], y: g.noseY[3] + 40 * k[3] }];
      g.cards = { cw, small, lift, spots, nest, trickS: tw / cw, hand: { x: side, y: S + row + (wide ? 26 : 12) - 34, w: handW, cx }, trick: { cx, cy } };

      const px = (v) => `${Math.round(v)}px`, m = this.main;
      const put = (el, css) => Object.assign(el.style, { left: "", right: "", top: "", bottom: "", width: "", height: "", ...css });
      m.dataset.size = wide ? "wide" : small ? "small" : "mid";
      const score = small ? 34 : clamp(Math.min(W * 0.29, S * 0.17), 46, 112), mine = Math.min(score, (h - S) * 0.46);
      for (const [name, v] of [["--cx", cx], ["--cy", cy], ["--table-w", (sides ? E - W : Math.min(w * 0.82, 620)) - (small ? 0 : 50)], ["--score", score], ["--mine", mine], ["--pop", Math.min(tw * 2.1, room * 0.62)]]) m.style.setProperty(name, px(v));
      // on a short table the fox's jaw closes up, to leave the name clear of the white
      g.jaw = clamp(((S - score - (small ? 34 : 64) - 10 - g.noseY[1]) / k[1] - 24) / (84 + (W * 0.72) / k[1]), 0.06, 0.32);
      const under = (p) => px(Math.min(g.noseY[p] + (p === 1 ? (W * 0.55 + 90 * k[1]) * 0.32 + 28 * k[1] : 134 * k[3]) + 10, S - score - (small ? 34 : 64)));
      put(this.seats[1], { left: px(W * 0.47), top: under(1) });
      put(this.seats[3], { left: px(w - W * 0.47), top: under(3) });
      const beside = 206 * k[2] + (small ? 6 : 22);
      put(this.seats[2], { left: px(cx + beside), top: px(small ? 6 : N * 0.14) });
      if (this.plaque) put(this.plaque, north ? { left: px(cx - beside), top: px(small ? 6 : N * 0.14) } : { left: px(cx), top: px(S * 0.05 + (small ? 18 : 34)) });
      m.classList.toggle("no-north", !north);
      put(this.seats[0], wide ? { left: "30px", top: px(h - mine - 46) } : { left: px(small ? 12 : 24), top: px(S + 12) });
      put(this.hud, wide ? { left: px(w / 2 + handW / 2 + 20), top: px(S + (h - S) * 0.42), width: px(side - 34) } : { right: px(small ? 12 : 24), top: px(S + 13), width: px(small ? w - 128 : w * 0.55) });
      put(this.trickArea, { left: px(spots[0].x - tw / 2), top: px(spots[0].y - th / 2), width: px(tw), height: px(th) });
      this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
      this.dress();
      this.look();
      this.paint();
      return g.cards;
    }

    // Cut everyone's coat and face for this screen, and this many players.
    dress() {
      const { g } = this;
      for (let p = 0; p < 4; p++) {
        const a = this.wall[p], c = this.coat(p), here = p === 0 || this.players.includes(p);
        a.el.style.display = here ? "" : "none";
        a.coat.setAttribute("fill", c.wall);
        a.fur.style.color = c.deep;
        a.fur.setAttribute("fill", c.deep);
        a.fur.innerHTML = here ? FUR[p](c, g.w, g.h, g) : "";
        this.seats[p].style.color = c.on;
        if (p === 2 && this.plaque) this.plaque.style.color = g.north ? c.on : CREAM;
        if (!p) {
          a.face.innerHTML = [-1, 1].map((s) => `<g class="ear" data-s="${s}"><path d="M-74 60Q-60-40 ${s * 34}-96Q60-40 74 60Z" fill="${INK}" opacity=".22" transform="translate(6 -4)"/>
            <path d="M-74 60Q-60-40 ${s * 34}-96Q60-40 74 60Z" fill="${c.wall}" stroke="${CREAM}" stroke-width="9" stroke-linejoin="round" paint-order="stroke"/><path d="M-36 44Q-30-20 ${s * 20}-54Q30-14 38 44Z" fill="${c.deep}"/></g>`).join("");
          a.ears = [...a.face.children];
          continue;
        }
        const reach = (g.small ? 0.52 : 0.55) * g.W / g.k[p];      // keep the eye on screen however thin the wall
        a.face.innerHTML = `<g class="breath">${FACES[p](c, (p === 1 ? -1 : 1) * Math.min(reach, p === 1 ? 206 : 150), g.jaw)}</g>`;
        a.pupils = [...a.face.querySelectorAll(".pupil")].map((el) => ({ el, r: Number(el.dataset.r) }));
      }
    }

    /* ---------- what the game says ---------- */

    update(view) {
      const prev = this.view;
      this.view = view;
      const teams = view.teams?.some?.(Boolean) || (view.teams && Object.values(view.teams).some(Boolean)) ? view.teams : null;
      if ((view.players && view.players.join() !== this.players.join()) || Boolean(teams) !== Boolean(this.teams)) {
        this.players = [...(view.players || this.players)];
        this.teams = teams;
        this.g = null;
      }
      if (view.totals) {
        const t = this.players.map((p) => view.totals[p] || 0), mean = t.reduce((a, b) => a + b, 0) / t.length;
        const spread = Math.max(20, ...t.map((v) => Math.abs(v - mean) * 1.3)), sign = view.high ? 1 : -1;
        this.standing = [0, 1, 2, 3].map((p) => (this.players.includes(p) ? clamp((sign * ((view.totals[p] || 0) - mean)) / spread, -0.8, 0.8) : 0));
      }
      this.retarget();

      const first = view.trick[0], suit = first ? first.card.suit : null;
      if (suit !== null && (this.suit !== suit || !prev?.trick.length)) {
        const p = this.lead.firstElementChild;
        p.setAttribute("d", SUIT[suit]);
        p.style.fill = FELT[suit][1];
        this.leadS.x = 0.5;
        this.pour(FELT[suit][0], first.player ?? 0, suit === 1 ? INK : CREAM);
      }
      this.suit = suit;
      this.leadS.t = suit === null ? 0 : 1;
      // a fresh deal clears the table: nobody owns it yet
      const held = this.players.reduce((n, p) => n + (view.handSizes[p] || 0), 0);
      if (suit === null && (view.passing || held > (this.held ?? 0) || held < this.held - this.players.length)) this.pour(REST, 0, CREAM);
      this.held = held;

      this.arrowS.t = view.passing && view.passTo ? 1 : 0;
      if (view.passTo) this.arrowTo = view.passTo;
      for (let p = 0; p < 4; p++) {
        this.seats[p].classList.toggle("turn", view.turn === p);
        this.wall[p].lean.t = view.turn === p ? 1 : 0;
      }
      this.main.classList.toggle("my-turn", view.turn === 0);
      if (performance.now() > this.moodUntil) this.settle();
      this.look();
      this.wake();
    }

    ground(tone, on) {
      this.floorTone = tone;
      this.main.style.setProperty("--on-floor", on);
      this.main.style.setProperty("--floor", tone);
    }

    // The table changes colour from somebody's side of it.
    pour(tone, from, on) {
      if (tone === this.floorTone) return;
      this.floor.setAttribute("fill", this.floorTone);
      this.flood.setAttribute("fill", tone);
      this.ground(tone, on);
      this.from = from;
      this.floodS.x = 0; this.floodS.v = 0; this.floodS.t = 1;
      this.wake();
    }

    settle() {
      const v = this.view;
      if (!v) return;
      for (let p = 1; p < 4; p++) {
        this.mood(p, v.turn === p ? "awake" : "idle");
        this.wall[p].sq.t = 0;
      }
    }

    took(seat, pts = 0, { good = false, text = `+${pts}` } = {}) {
      const c = this.coat(seat), hurt = pts > 0 && !good;
      const mate = (p) => p === seat || (this.teams && p % 2 === seat % 2);
      this.pour(c.floor, seat, c.on);
      this.moodUntil = performance.now() + 1150;
      const hit = pts ? clamp(0.3 + pts / 15, 0, 1) : 0.24;
      for (let p = 0; p < 4; p++) {
        if (p) this.mood(p, mate(p) ? (hurt ? "cross" : "happy") : hurt ? "happy" : good ? "worry" : "idle");
        this.wall[p].sq.t = !pts ? 0 : mate(p) ? (hurt ? -0.2 : 0.1) : hurt ? 0.05 : -0.05;
      }
      this.shove = [0, 1, 2, 3].map((p) => (mate(p) ? (hurt ? -hit : hit) : (hurt ? hit : -hit) * 0.3));
      this.retarget();
      if (pts) {
        this.pop.textContent = text;
        this.pop.classList.toggle("good", good);
        this.pop.classList.remove("go");
        void this.pop.offsetWidth;
        this.pop.classList.add("go");
      }
      clearTimeout(this.calmTimer);
      this.calmTimer = setTimeout(() => { this.shove = [0, 0, 0, 0]; this.retarget(); this.moodUntil = 0; this.settle(); this.wake(); }, pts ? 1150 : 420);
      this.wake();
    }

    retarget() { this.wall.forEach((a, p) => { a.push.t = clamp(this.standing[p] * 0.75 + this.shove[p], -1, p ? 1 : 0.4); }); }

    mood(p, m) {
      const a = this.wall[p];
      if (a.mood !== m) { a.mood = m; a.face.dataset.mood = m; }
    }

    // Eyes go to whoever is playing; on your turn they watch your pointer.
    look() {
      const { g, view: v } = this;
      if (!g || !v) return;
      const eyes = { 1: [g.W * 0.4, g.noseY[1] - 90 * g.k[1]], 2: [g.cx, g.N * 0.6], 3: [g.w - g.W * 0.4, g.noseY[3] - 90 * g.k[3]] };
      let at = [g.cx, g.cy];
      if (v.turn > 0) at = eyes[v.turn];
      else if (this.pointer) at = [this.pointer.x, this.pointer.y];
      else if (v.turn === 0 || v.passing) at = [g.cx, g.S + 60];
      for (let p = 1; p < 4; p++) {
        const to = v.turn === p ? [g.cx, g.cy] : at, dx = to[0] - eyes[p][0], dy = to[1] - eyes[p][1], m = Math.hypot(dx, dy) || 1;
        this.wall[p].lx.t = dx / m; this.wall[p].ly.t = dy / m;
      }
      this.wake();
    }

    blink() {
      clearTimeout(this.blinkTimer);
      this.blinkTimer = setTimeout(() => {
        const { face } = this.wall[1 + Math.floor(Math.random() * 3)];
        if (!calm.matches && !document.hidden) {
          face.classList.add("blinking");
          setTimeout(() => face.classList.remove("blinking"), 110);
        }
        this.blink();
      }, 1300 + Math.random() * 2600);
    }

    /* ---------- motion ---------- */

    wake() {
      const all = [this.leadS, this.floodS, this.arrowS, ...this.wall.flatMap((a) => [a.push, a.sq, a.lean, a.lx, a.ly])];
      if (calm.matches) {
        for (const s of all) { s.x = s.t; s.v = 0; }
        return this.paint();
      }
      if (this.raf) return;
      let last = performance.now();
      const tick = (now) => {
        const dt = Math.min(0.3, (now - last) / 1000), n = Math.max(1, Math.ceil(dt * 120));
        last = now;
        let live = false;
        for (const s of all) {
          let on = false;
          for (let i = 0; i < n; i++) on = s.step(dt / n);
          live = on || live;
        }
        this.paint();
        this.raf = live ? requestAnimationFrame(tick) : 0;
      };
      this.raf = requestAnimationFrame(tick);
    }

    paint() {
      const { g } = this;
      if (!g) return;
      const { w, h, S, N, W, E, cx, small, north, sides } = g;
      const [you, fox, owl, bear] = this.wall.map((a) => (a.push.x + (a.lean.x - 0) * 0.12) * g.amp);
      const L = sides ? fox : owl, R = sides ? bear : owl, d = h - S;
      // the four corners of the table, and where each seam leaves the screen
      const nw = [W * 0.96 + L, (north ? N * 1.05 : N) + (north ? owl : fox * 0.6)], ne = [E + W * 0.05 - R, (north ? N * 0.95 : N * 1.04) + (north ? owl : bear * 0.6)];
      const se = [E - W * 0.09 - R, S - 4 - you], sw = [W * 1.08 + L, S + 7 - you];
      const oy = small ? 5 : g.wide ? d * 0.27 : 8;
      const osw = [0, S + oy + (L - you) * 0.8], ose = [w, S + oy * 0.86 + (R - you) * 0.8];
      const onw = [W * 0.24 + (L - owl) * 1.5, 0], one = [w - W * 0.2 - (R - owl) * 1.5, 0];
      const out = ([ax, ay], [bx, by]) => { const m = Math.hypot(bx - ax, by - ay) || 1; return [ax + ((bx - ax) / m) * FAR, ay + ((by - ay) / m) * FAR]; };
      const nwo = out(nw, onw), neo = out(ne, one), swo = out(sw, osw), seo = out(se, ose), F = FAR * 2;
      const peak = [cx + (fox - bear) / 2, S * 0.05 + (fox + bear) * 0.2];
      const poly = {
        0: [swo, sw, se, seo, [F, F], [-F, F]],
        1: north ? [nwo, nw, sw, swo, [-F, F], [-F, -F]] : [[peak[0], -F], peak, nw, sw, swo, [-F, F], [-F, -F]],
        3: north ? [neo, ne, se, seo, [F, F], [F, -F]] : [[peak[0], -F], peak, ne, se, seo, [F, F], [F, -F]],
        2: sides ? [nwo, nw, ne, neo, [F, -F], [-F, -F]] : [swo, sw, nw, ne, se, seo, [F, F], [F, -F], [-F, -F], [-F, F]],
      };
      this.wall.forEach((a, p) => {
        const path = `M${poly[p].map((q) => `${q[0].toFixed(1)} ${q[1].toFixed(1)}`).join("L")}Z`;
        for (const e of a.edge) e.setAttribute("d", path);
      });

      const on = (a, b, y) => mix(a[0], b[0], clamp((y - a[1]) / (b[1] - a[1] || 1), 0, 1));
      const at = { 1: [on(nw, sw, g.noseY[1]), g.noseY[1]], 2: [cx, (nw[1] + ne[1]) / 2], 3: [on(ne, se, g.noseY[3]), g.noseY[3]] };
      for (const p of [1, 2, 3]) {
        const a = this.wall[p], s = a.sq.x, lean = a.lean.x * (small ? 5 : 16), k = g.k[p];
        const [dx, dy] = { 1: [lean, 0], 2: [0, lean * 0.7], 3: [-lean, 0] }[p];
        const [sx, sy] = p === 2 ? [1 - s * 0.4, 1 + s] : [1 + s, 1 - s * 0.5];
        a.face.setAttribute("transform", `translate(${(at[p][0] + dx).toFixed(2)} ${(at[p][1] + dy).toFixed(2)}) scale(${(k * sx).toFixed(4)} ${(k * sy).toFixed(4)})`);
        for (const e of a.pupils) e.el.setAttribute("transform", `translate(${(a.lx.x * e.r * 0.34).toFixed(2)} ${(a.ly.x * e.r * 0.34).toFixed(2)})`);
      }
      const me = this.wall[0], ek = small ? 0.3 : clamp(S / 900, 0.4, 0.8), up = clamp(1 + me.sq.x * 2.4 + me.lean.x * 0.12, 0.4, 1.4);
      me.ears.forEach((el, i) => {
        const t = i ? 0.93 : 0.07, x = mix(sw[0], se[0], t), y = mix(sw[1], se[1], t);
        el.setAttribute("transform", `translate(${x.toFixed(1)} ${(y - 6 * ek).toFixed(1)}) scale(${ek.toFixed(3)} ${(ek * up).toFixed(3)})`);
      });

      const src = { 0: [cx, h], 1: [0, g.noseY[1]], 2: [cx, 0], 3: [w, g.noseY[3]] }[this.from || 0];
      this.flood.setAttribute("cx", src[0]); this.flood.setAttribute("cy", src[1]);
      this.flood.setAttribute("r", Math.max(0, this.floodS.x * Math.hypot(w, h) * 1.04).toFixed(1));
      const size = Math.min(E - W, S - N) * (small ? 0.0118 : 0.0125), q = Math.max(0, this.leadS.x);
      this.lead.setAttribute("transform", `translate(${cx} ${g.cy}) rotate(${((1 - q) * -30 - 8).toFixed(2)}) scale(${(size * q).toFixed(4)}) translate(-50 -50)`);
      const A = Math.max(0, this.arrowS.x), rot = { 1: -90, 2: 0, 3: 90 }[this.arrowTo] ?? 0;
      this.arrow.setAttribute("transform", `translate(${cx} ${g.cy}) rotate(${rot}) scale(${(size * 0.5 * A).toFixed(4)})`);
    }

    /* ---------- cards and names ---------- */

    static animal(p) { return ["You", "Fox", "Owl", "Bear"][p]; }

    // A page that knows its rules sends card.tag; without one these are Hearts cards.
    card(card) {
      const s = card.suit, [bg, shape, ink] = FACE[s], r = card.rank_symbol, ten = r === "10";
      const tag = "tag" in card ? card.tag : s === 3 ? { text: "1" } : s === 2 && card.rank === 10 ? { text: "13" } : null;
      const court = COURT[card.rank], pip = (x, y, k, fill, turn = 0) => `<path d="${SUIT[s]}" transform="translate(${x} ${y}) rotate(${turn}) scale(${k}) translate(-50 -50)" fill="${fill}"/>`;
      return `<svg viewBox="-68 -95.2 136 190.4" aria-hidden="true"><rect x="-68" y="-96" width="136" height="192" fill="${bg}"/>
        ${court ? `<circle cx="24" cy="38" r="62" fill="#fff" opacity=".16"/><g transform="translate(20 36)">${court(shape, DEEP[s], Boolean(tag && !tag.good))}</g>`
          : pip(30, 46, r === "A" ? 1.75 : 1.5, shape, -12)}
        <text x="${ten ? -62 : -58}" y="-32" font-size="${ten ? 66 : 76}" fill="${ink}">${r}</text>${pip(-41, -7, 0.25, ink)}</svg>
        ${tag ? `<svg class="sting" viewBox="-29 -29 58 58" aria-hidden="true">${tag.good
          ? `<g fill="#ffd12e" stroke="${INK}" stroke-width="2.5" paint-order="stroke">${[0, 1, 2, 3, 4, 5, 6, 7].map((i) => `<circle cx="${(Math.cos(i * Math.PI / 4) * 17).toFixed(1)}" cy="${(Math.sin(i * Math.PI / 4) * 17).toFixed(1)}" r="10"/>`).join("")}</g><circle r="19" fill="#ffd12e"/>`
          : `<path d="${BURST}" fill="#e6126d"/>`}<text y="8" font-size="${tag.text.length > 2 ? 18 : 22}" text-anchor="middle" fill="${tag.good ? INK : "#fff"}">${tag.text}</text></svg>` : ""}`;
    }
  }

  window.TurfScene = TurfScene;
})();
