/* =====================================================================
   Trick-Taking Arena: the "Cut paper" look
   Everyone at the table is an animal holding a side of the screen. The
   better you are doing, the more of it is yours.

   A look is a class with this shape; table.js and the page know nothing
   else about it, so another look can take its place:

     const scene = new PaperScene({ main, seats, trickArea, hud });
     scene.geometry()      where cards go, in px inside <main> (for CardTable)
     scene.update(view)    redraw for a game snapshot
     scene.took(seat, pts) somebody just won a trick worth pts
     scene.card(card)      markup for a card face

   Seats are relative to the viewer: 0 you, 1 west, 2 north, 3 east.
   Styles live in paper.css.
   ===================================================================== */
(() => {
  "use strict";

  const INK = "#2b1158", CREAM = "#fff6e3";
  // accent, main, light: the animals themselves
  const PAL = [
    ["#ffd12e", "#eda400", "#fff0b0"],   // you
    ["#ffb13d", "#ff6a3d", "#ffd9c2"],   // fox
    ["#ffc93d", "#7a45d8", "#c9a8ff"],   // owl
    ["#0b8f69", "#17a67b", "#b6f5d9"],   // bear
  ];
  // the sheets of paper behind each of them, lowest sheet first
  const SHEETS = {
    1: ["#ffa941", "#d8431f", "#8c1d2f"],
    2: ["#a77bf0", "#5b2cb8", "#2b1158"],
    3: ["#5fd1a0", "#0a7757", "#043f36"],
    0: ["#f29a12", "#ffd12e"],
  };
  const EDGE = {
    1: ["#ffcf8a", "#f47b52", "#bd3b43"],
    2: ["#cdb0ff", "#8658e0", "#4b2a8c"],
    3: ["#a6efcc", "#2ba57e", "#116655"],
    0: ["#ffc45e", "#ffe88f"],
  };
  const ANIMAL = ["You", "Fox", "Owl", "Bear"];
  // suits: 0 clubs, 1 diamonds, 2 spades, 3 hearts, each in a 100x100 box
  const SUIT = [
    "M28 27a22 22 0 1 0 44 0a22 22 0 1 0-44 0ZM5 59a22 22 0 1 0 44 0a22 22 0 1 0-44 0ZM51 59a22 22 0 1 0 44 0a22 22 0 1 0-44 0ZM38 50a12 12 0 1 0 24 0a12 12 0 1 0-24 0ZM41 44C44 72 42 88 32 97H68C58 88 56 72 59 44Z",
    "M50 2C60 23 72 38 90 50C72 62 60 77 50 98C40 77 28 62 10 50C28 38 40 23 50 2Z",
    "M50 4C58 23 95 39 95 63C95 77 84 85 73 85C65 85 58 81 54 74C55 85 59 91 66 97L34 97C41 91 45 85 46 74C42 81 35 85 27 85C16 85 5 77 5 63C5 39 42 23 50 4Z",
    "M50 90C20 64 5 47 5 29C5 14 17 5 29 5C39 5 46 11 50 20C54 11 61 5 71 5C83 5 95 14 95 29C95 47 80 64 50 90Z"
  ];
  const TINT = ["#b4ecca", "#ffdf94", "#c3caff", "#ffc4b8"];
  const FACE = [
    ["#07825a", "#b4f05a", CREAM],
    ["#ffb01c", "#ff7418", "#3b1400"],
    ["#141750", "#4a5aff", CREAM],
    ["#f4473a", "#ffb0c4", CREAM],
  ];
  const DEEP = ["#04503a", "#b93608", "#8e9bff", "#8f1030"];
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)");

  /* ---------- drawing ---------- */

  const seg = (r, h) => {
    const x = Math.sqrt(r * r - h * h);
    return `M${-x} ${h}A${r} ${r} 0 ${h > 0 ? 1 : 0} 1 ${x} ${h}Z`;
  };
  // One eye, shared by every creature. The head's data-mood picks the lids.
  const eye = (x, y, r, iris, lid, side) => `
    <g transform="translate(${x} ${y})">
      <circle r="${r}" fill="${CREAM}"/>
      <g class="pupil" data-r="${r}">
        ${iris ? `<circle r="${r * 0.62}" fill="${iris}"/>` : ""}
        <circle class="dot" r="${r * (iris ? 0.38 : 0.52)}" fill="${INK}"/>
        <circle cx="${-r * 0.14}" cy="${-r * 0.17}" r="${r * 0.12}" fill="#fff"/>
      </g>
      <g fill="${lid}">
        <path class="lid idle" d="${seg(r + 1, -r * 0.38)}"/>
        <path class="lid cross" d="${seg(r + 1, -r * 0.3)}" transform="rotate(${side * -20})"/>
        <path class="lid worry" d="${seg(r + 1, -r * 0.45)}" transform="rotate(${side * 20})"/>
        <path class="lid happy" d="${seg(r + 1, -r * 0.38)}" transform="rotate(180)"/>
        <circle class="lid blink" r="${r + 1}"/>
      </g>
    </g>`;
  const line = (d, cls, w = 6) =>
    `<path class="mouth ${cls}" d="${d}" fill="none" stroke="${INK}" stroke-width="${w}" stroke-linecap="round"/>`;

  const HEADS = {
    1: (c) => `
      <path d="M-150-70L-128-188L-46-100Q36-78 164 0Q172 22 148 30L-10 84Q-58 132-140 138L-128 104L-168 98L-150 58L-186 34L-156 4L-178-28Z" fill="${c[1]}"/>
      <path d="M-118-156L-68-98L-126-84Z" fill="${c[2]}"/>
      <path d="M160 6Q168 24 148 30L-10 84Q-58 132-140 138L-128 104L-168 98L-150 58Q-60 58-30 22Q50 34 160 6Z" fill="${CREAM}"/>
      <ellipse cx="160" cy="4" rx="19" ry="16" fill="${INK}"/>
      ${eye(-14, -28, 28, "", c[1], 1)}
      ${line("M122 34Q78 60 40 42", "flat")}${line("M118 38Q82 34 52 60", "frown")}${line("M126 32Q70 84 22 40", "smile")}`,
    2: (c) => `
      <path d="M-160-112Q-104-74 0-78Q104-74 160-112Q178 6 128 62Q74 112 0 112Q-74 112-128 62Q-178 6-160-112Z" fill="${c[1]}"/>
      <path d="M-34-66L0-38L34-66L20-20L0 4L-20-20Z" fill="${c[0]}"/>
      ${eye(-64, 4, 56, "#ff9d1c", c[1], -1)}${eye(64, 4, 56, "#ff9d1c", c[1], 1)}
      <path d="M-20 36Q0 24 20 36Q16 66 0 80Q-16 66-20 36Z" fill="#ff6a3d"/>
      <g fill="none" stroke="${c[2]}" stroke-width="5" stroke-linecap="round" opacity=".7"><path d="M-62 82q9 9 18 0M44 82q9 9 18 0M-92 66q9 9 18 0M74 66q9 9 18 0"/></g>`,
    3: (c) => `
      <circle cx="-84" cy="-84" r="42" fill="${c[1]}"/><circle cx="84" cy="-84" r="42" fill="${c[1]}"/>
      <circle cx="-84" cy="-84" r="21" fill="${c[2]}"/><circle cx="84" cy="-84" r="21" fill="${c[2]}"/>
      <path d="M0-112C80-112 122-58 122 8C122 80 70 116 0 116C-70 116-122 80-122 8C-122-58-80-112 0-112Z" fill="${c[1]}"/>
      <ellipse cx="-32" cy="48" rx="66" ry="50" fill="${c[2]}"/><ellipse cx="-40" cy="24" rx="24" ry="17" fill="${INK}"/>
      ${line("M-40 36V56", "always")}
      ${line("M-64 56Q-40 74-16 56", "flat")}${line("M-64 76Q-40 52-16 76", "frown")}${line("M-72 52Q-40 92-8 52", "smile")}
      ${eye(-76, -22, 24, "", c[1], -1)}${eye(16, -22, 24, "", c[1], 1)}`,
  };

  // Bodies hang below the heads, in the same coordinates.
  const BODIES = {
    1: `
      <path d="M-210 640Q-330 420-262 250Q-226 170-170 150Q-214 250-176 330Q-150 390-150 640Z" fill="#ff6a3d"/>
      <path d="M-262 250Q-226 170-170 150Q-196 214-190 262Q-226 236-262 250Z" fill="#fff6e3"/>
      <path class="cutline" d="M-128 60Q-190 190-190 700V3000H120V700Q136 420 76 250Q40 150-10 70Z" fill="#c23a14" stroke="#e85a2c"/>
      <path d="M-112 90Q-122 140-92 166L-70 140L-46 178L-22 142L6 158Q10 110-10 70Z" fill="#fff6e3"/>`,
    2: [-1, 1].map((s) => `<g transform="scale(${s} 1)">
      <path class="cutline" d="M90-70Q210-120 372-66Q352-30 322-26Q326 6 288 12Q288 42 246 44Q240 72 196 70Q150 92 90 66Z" fill="#4a1f96" stroke="#7a4bd0"/>
      <path d="M110-34Q200-66 300-44Q286-16 254-14Q250 10 214 12Q206 36 168 32Q136 44 104 30Z" fill="#a77bf0"/>
      <path d="M112-10Q170-30 226-16Q206 6 176 4Q150 22 108 16Z" fill="#d9c4ff"/></g>`).join(""),
    3: `
      <path class="cutline" d="M-96 60Q-176 190-172 700V3000H230V200Q180 90 96 60Z" fill="#0a7f5d" stroke="#27a67f"/>
      <path d="M-66 100Q0 140 70 100Q44 152 2 152Q-42 152-66 100Z" fill="#b6f5d9"/>`,
  };

  // Landscape edges. Each walks a line and cuts a shape along it.
  const VARY = [1, 0.72, 1.28, 0.86, 1.12, 0.66, 1.2, 0.94];
  const lobes = (pts, unit, sweep, seed = 0) => {
    const len = [0];
    for (let i = 1; i < pts.length; i++) len.push(len[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    const at = (d) => {
      let i = 1;
      while (i < pts.length - 1 && len[i] < d) i++;
      const t = clamp((d - len[i - 1]) / (len[i] - len[i - 1]), 0, 1);
      return [0, 1].map((a) => pts[i - 1][a] + (pts[i][a] - pts[i - 1][a]) * t);
    };
    const total = len[len.length - 1];
    let d = 0, a = pts[0], out = `${a[0]} ${a[1]}`;
    for (let i = seed; d < total; i++) {
      d = Math.min(total, d + unit * VARY[i % 8]);
      const b = at(d), r = Math.hypot(b[0] - a[0], b[1] - a[1]) * 0.56;
      out += `A${r.toFixed(1)} ${r.toFixed(1)} 0 0 ${sweep} ${b[0].toFixed(1)} ${b[1].toFixed(1)}`;
      a = b;
    }
    return out;
  };
  // The left side of a big pine, bough under bough.
  const pine = (w, reach, top, bottom, tier, seed) => {
    let y = top, x = w - reach * 0.12, out = `${x.toFixed(1)} ${y.toFixed(1)}`;
    for (let i = 0; y < bottom; i++) {
      const h = tier * (0.8 + 0.4 * VARY[(i + seed) % 8] * 0.8);
      const grow = Math.min(1, 0.34 + 0.3 * i), tip = w - reach * grow * (0.93 + 0.1 * VARY[(i + seed + 3) % 8]);
      const inner = w - reach * (grow - 0.27);
      y += h;
      out += `Q${((x + tip) / 2 + reach * 0.06).toFixed(1)} ${(y - h * 0.22).toFixed(1)} ${tip.toFixed(1)} ${y.toFixed(1)}`;
      out += `Q${((tip + inner) / 2).toFixed(1)} ${(y + 5).toFixed(1)} ${inner.toFixed(1)} ${(y - h * 0.1).toFixed(1)}`;
      x = inner; y -= h * 0.1;
    }
    return out;
  };
  const grass = (w, yAt, size) => {
    let out = "", i = 0;
    for (let x = -20; x < w + 20; i++) {
      const b = size * (0.34 + 0.16 * VARY[(i * 3) % 8]), h = size * (0.35 + VARY[(i * 5 + 2) % 8] * 0.62), lean = (VARY[(i * 7) % 8] - 0.95) * size;
      const y0 = yAt(x), y1 = yAt(x + b);
      out += `${i ? "L" : ""}${x.toFixed(1)} ${y0.toFixed(1)}Q${(x + b * 0.2).toFixed(1)} ${(y0 - h * 0.6).toFixed(1)} ${(x + b / 2 + lean).toFixed(1)} ${(y0 - h).toFixed(1)}Q${(x + b * 0.8).toFixed(1)} ${(y1 - h * 0.5).toFixed(1)} ${(x + b).toFixed(1)} ${y1.toFixed(1)}`;
      x += b;
    }
    return out;
  };
  const sheet = (p, i) => `<g class="sheet" data-p="${p}" data-i="${i}">
    <path class="cast far"/><path class="cast near"/><path class="cutline" fill="${SHEETS[p][i]}" stroke="${EDGE[p][i]}"/></g>`;
  const fan = (p) => `<g class="fan" data-p="${p}"><g class="fan-cards"></g></g>`;

  // Jacks, queens and kings, centred on the neck.
  const COURT = {
    9: (s, d) => `<path d="M-56 64Q-50 22 0 20Q50 22 56 64Z" fill="${s}"/><path d="M-20 21L0 46L20 21Z" fill="${CREAM}"/>
      <path d="M-29-8Q-32 22-22 26H22Q32 22 29-8Z" fill="${d}"/><circle cy="-2" r="24" fill="${CREAM}"/>
      <path d="M-33-12Q-30-42 6-42Q36-40 33-12Q0-24-33-12Z" fill="${d}"/><path d="M20-32Q26-66 54-68Q56-40 28-26Z" fill="${s}" stroke="${CREAM}" stroke-width="2.5"/>
      <path d="M-13-2v3M11-2v3" stroke="${INK}" stroke-width="5" stroke-linecap="round"/><path d="M-7 10Q1 16 9 9" fill="none" stroke="${INK}" stroke-width="3" stroke-linecap="round"/>`,
    10: (s, d, bad) => `<path d="M-31-6Q-36-40 0-40Q36-40 31-6Q34 24 46 44H-46Q-34 24-31-6Z" fill="${d}"/><path d="M-50 64Q-42 26 0 24Q42 26 50 64Z" fill="${s}"/><path d="M-13 14H13L18 28Q0 44-18 28Z" fill="${CREAM}"/>
      <ellipse cy="-3" rx="22" ry="25" fill="${CREAM}"/><path d="M-23-10Q-18-30 0-28Q18-30 23-10Q10-18 0-26Q-10-18-23-10Z" fill="${d}"/>
      <path d="M-22-32L-27-56L-11-45L0-62L11-45L27-56L22-32Q0-40-22-32Z" fill="${s}" stroke="${CREAM}" stroke-width="2.5" stroke-linejoin="round"/>
      ${bad
    ? `<path d="M-17-7L-4-1Q-7 5-12 3Q-16 1-17-7ZM17-7L4-1Q7 5 12 3Q16 1 17-7Z" fill="${INK}"/><path d="M-18-13L-4-7M18-13L4-7" stroke="${INK}" stroke-width="3" stroke-linecap="round"/><path d="M-8 12Q2 17 11 7Q8 19-1 18Q-6 17-8 12Z" fill="#e6126d"/><circle cx="13" cy="8" r="1.6" fill="${INK}"/>`
    : `<path d="M-15-2Q-10 3-5-2M5-2Q10 3 15-2" fill="none" stroke="${INK}" stroke-width="3" stroke-linecap="round"/><path d="M-6 11Q0 7 6 11Q0 17-6 11Z" fill="#e6126d"/>`}`,
    11: (s, d) => `<path d="M-58 64Q-54 20 0 18Q54 20 58 64Z" fill="${s}"/><path d="M-25-12H25V6H-25Z" fill="${CREAM}"/>
      <path d="M-27-4Q-34 34-16 44Q-8 40 0 52Q8 40 16 44Q34 34 27-4Q18 6 0 5Q-18 6-27-4Z" fill="${d}"/><path d="M-12 11Q0 3 12 11Q0 19-12 11Z" fill="${CREAM}"/>
      <path d="M-27-13L-33-50L-15-36L0-58L15-36L33-50L27-13Q0-21-27-13Z" fill="${s}" stroke="${CREAM}" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M-12-6v3M12-6v3" stroke="${INK}" stroke-width="5" stroke-linecap="round"/>`,
  };

  const BURST = (() => {
    let d = "";
    for (let i = 0; i < 22; i++) {
      const a = (i / 11) * Math.PI - Math.PI / 2, r = i % 2 ? 19 : 28;
      d += `${i ? "L" : "M"}${(Math.cos(a) * r).toFixed(1)} ${(Math.sin(a) * r).toFixed(1)}`;
    }
    return `${d}Z`;
  })();

  /* ---------- springs ---------- */

  class Spring {
    constructor(x, k = 210, d = 19) { this.x = this.t = x; this.v = 0; this.k = k; this.d = d; }
    step(h) {
      this.v += ((this.t - this.x) * this.k - this.v * this.d) * h;
      this.x += this.v * h;
      if (Math.abs(this.t - this.x) < 0.0015 && Math.abs(this.v) < 0.01) { this.x = this.t; this.v = 0; return false; }
      return true;
    }
  }

  class PaperScene {
    constructor({ main, seats, trickArea, hud }) {
      Object.assign(this, { main, seats, trickArea, hud });
      document.body.classList.add("paper");
      main.insertAdjacentHTML("afterbegin", `
        <svg class="scene" aria-hidden="true">
          <rect class="table-paper" x="-20" y="-20" width="9999" height="9999" fill="${CREAM}"/>
          <g class="lead"><path/></g>
          <g class="arrow"><path d="M-46 24V-8H-86L0-92L86-8H46V24Q46 62 0 62Q-46 62-46 24Z"/></g>
          ${[2, 1, 3].map((p) => `
            ${[0, 1, 2].map((i) => sheet(p, i)).join("")}
            ${p === 2 ? `<g class="sky"></g>` : ""}
            <g class="body" data-p="${p}">${BODIES[p]}</g>
            ${p === 2 ? "" : fan(p)}
            <g class="head" data-p="${p}" data-mood="idle"><g class="breath">${HEADS[p](PAL[p])}</g></g>
            ${p === 2 ? fan(p) : ""}`).join("")}
          ${sheet(0, 0)}
          ${[0, 1].map((i) => `<g class="ear"><path d="M-50 40Q-34-30 ${i ? 22 : -22}-62Q34-30 50 40Z" class="cast near" transform="translate(4 5)"/><path d="M-50 40Q-34-30 ${i ? 22 : -22}-62Q34-30 50 40Z" fill="${PAL[0][0]}" class="cutline" stroke="${EDGE[0][1]}"/><path d="M-22 24Q-16-16 ${i ? 14 : -14}-34Q16-12 22 24Z" fill="#f29a12"/></g>`).join("")}
          ${sheet(0, 1)}
        </svg>
        <div class="grain" aria-hidden="true"></div>
        <div class="pop" aria-hidden="true"></div>`);
      const svg = this.svg = main.querySelector(".scene");
      this.pop = main.querySelector(".pop");
      this.sheets = [...svg.querySelectorAll(".sheet")].map((el) => ({ el, p: Number(el.dataset.p), i: Number(el.dataset.i), paths: [...el.children] }));
      this.sky = svg.querySelector(".sky");
      this.body = {}; this.fans = {};
      svg.querySelectorAll(".body").forEach((el) => { this.body[el.dataset.p] = el; });
      svg.querySelectorAll(".fan").forEach((el) => { this.fans[el.dataset.p] = { el, n: -1 }; });
      this.head = [];
      svg.querySelectorAll(".head").forEach((el) => {
        this.head[el.dataset.p] = {
          el, mood: "idle",
          pupils: [...el.querySelectorAll(".pupil")].map((g) => ({ g, r: Number(g.dataset.r) })),
          sq: new Spring(0, 260, 17), tilt: new Spring(0, 200, 16), lx: new Spring(0, 160, 24), ly: new Spring(0.6, 160, 24),
        };
      });
      this.ears = [...svg.querySelectorAll(".ear")];
      this.earUp = new Spring(1, 260, 15);
      this.lead = svg.querySelector(".lead");
      this.leadS = new Spring(0, 240, 18);
      this.arrow = svg.querySelector(".arrow");
      this.arrowS = new Spring(0, 200, 17);
      this.push = [0, 1, 2, 3].map(() => new Spring(0, 170, 15));   // each side's turf, -1..1
      this.shove = [0, 0, 0, 0];
      this.standing = [0, 0, 0, 0];
      this.moodUntil = 0;
      this.pointer = null;
      this.view = null;
      this.g = null;

      main.addEventListener("pointermove", (e) => {
        const b = main.getBoundingClientRect();
        this.pointer = { x: e.clientX - b.left, y: e.clientY - b.top };
        this.look();
      });
      main.addEventListener("pointerleave", () => { this.pointer = null; this.look(); });
      this.blink();
    }

    /* ---------- layout, in real pixels so it fits any screen ---------- */

    geometry() {
      const w = this.main.clientWidth, h = this.main.clientHeight;
      if (this.g && this.g.w === w && this.g.h === h) return this.g.cards;
      const small = w < 640;
      const cw = Math.round(small ? clamp(Math.min(w * 0.175, h * 0.13), 48, 78) : clamp(Math.min(w * 0.083, h * 0.135), 54, 126));
      const ch = cw * 1.4;
      const handW = Math.min(w - (small ? 10 : 24), cw * 8.6);
      const side = (w - handW) / 2;
      const wide = side > 176;                    // room for text beside the hand
      const row = wide ? 0 : small ? 62 : 72;     // otherwise it gets a row above it
      const S = Math.round(h - ch - (wide ? 46 : 30) - row);
      const N = Math.round(clamp(h * 0.215, 62, 226));
      const W = Math.round(small ? w * 0.2 : clamp(w * 0.18, 104, 330));
      const E = w - W * (small ? 1 : 0.97);
      const owlK = Math.min(N * 0.005, (w * 0.44) / 320);
      const owlBottom = N * 0.64 + owlK * 112;
      const top = owlBottom + 8, room = S - top - 8;
      const tw = Math.min(cw * 0.95, (E - W) / (small ? 3.7 : 4.3), room / 1.4 / 2.16);
      const th = tw * 1.4;
      const cx = (W + E) / 2, cy = top + room / 2;
      const sideK = small ? 0.33 : Math.min(W * 0.0037, (S - N) * 0.0021);
      // heads sit high enough that the name and score below them clear your side
      const headY = (k, f) => Math.min(N + (S - N) * f, S - (small ? 104 : wide ? 150 : 128) - 184 * k);
      const g = this.g = {
        w, h, small, wide, N, S, W, E, cx, cy, tw, th, cw, ch,
        amp: Math.min(w, h) * (small ? 0.05 : 0.085),
        heads: {
          1: { x: small ? W * 0.62 : W * 0.7, y: headY(sideK, small ? 0.2 : 0.33), k: sideK },
          2: { x: cx, y: N * 0.64, k: owlK },
          3: { x: small ? w - W * 0.56 : w - W * 0.68, y: headY(sideK, small ? 0.2 : 0.33), k: sideK * (small ? 1.12 : 1.05) },
        },
      };
      const fk = small ? 0.5 : clamp(W / 230, 0.62, 1.05), H = g.heads;
      g.fans = {
        1: { x: H[1].x + 92 * H[1].k, y: H[1].y + 262 * H[1].k, r: 24, k: fk },
        2: { x: cx - owlK * (small ? 122 : 218), y: H[2].y + owlK * (small ? 104 : 74), r: 196, k: fk * 0.9 },
        3: { x: H[3].x - 128 * H[3].k, y: H[3].y + 250 * H[3].k, r: -24, k: fk },
      };
      this.cutSheets(g);
      const gap = small ? 1.12 : 1.3;
      const spots = [
        { x: cx, y: cy + th * 0.54, r: -3 },
        { x: cx - tw * gap, y: cy, r: -8 },
        { x: cx, y: cy - th * 0.54, r: 3 },
        { x: cx + tw * gap, y: cy, r: 8 },
      ];
      const handY = S + row + (wide ? 22 : 8) - 34;
      const nest = [{ x: wide ? side * 0.45 : 46, y: wide ? h - ch * 0.6 : S + 34 }, ...[1, 2, 3].map((p) => {
        return { x: g.fans[p].x, y: g.fans[p].y };
      })];
      g.cards = {
        cw, small, spots, nest,
        trickS: tw / cw,
        hand: { x: side, y: handY, w: handW, cx: w / 2 },
        trick: { cx, cy },
      };

      // HTML pieces that sit on the scene
      const put = (el, css) => Object.assign(el.style, { left: "", right: "", top: "", bottom: "", width: "", ...css });
      const px = (v) => `${Math.round(v)}px`;
      const hy = (p) => g.heads[p].y + g.heads[p].k * (p === 1 ? 184 : 160) + (small ? 2 : 8);
      put(this.seats[1], { left: px(H[1].x - 44 * H[1].k), top: px(hy(1)) });
      put(this.seats[3], { left: px(Math.min(w - (small ? 34 : 60), H[3].x + 22 * H[3].k)), top: px(hy(1)) });
      put(this.seats[2], { left: px(cx + owlK * (small ? 200 : 400)), top: px(small ? 4 : Math.max(8, N * 0.1)) });
      const line = S + Math.min((h - S) * 0.2, 34) + 12;   // clear of the paper edge
      put(this.seats[0], wide ? { left: "28px", top: px(Math.max(h - ch - 14, line)) } : { left: px(small ? 12 : 24), top: px(S + 20) });
      put(this.hud, wide ? { left: px(w / 2 + handW / 2 + 18), top: px(Math.max(h - ch - 14, line)), width: px(side - 34) } : { right: px(small ? 12 : 24), top: px(S + 20), width: px(w * 0.6) });
      this.main.dataset.size = wide ? "wide" : small ? "small" : "mid";
      this.main.style.setProperty("--cx", px(cx));
      this.main.style.setProperty("--cy", px(cy));
      this.main.style.setProperty("--table-w", px(E - W));
      this.main.style.setProperty("--pop", px(Math.min(tw * 2, room * 0.62)));
      put(this.trickArea, { left: px(spots[0].x - tw / 2), top: px(spots[0].y - th / 2), width: px(tw) });
      this.trickArea.style.height = px(th);

      this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
      this.look();
      this.paint();
      return g.cards;
    }

    // Cut every sheet of the landscape for this screen size.
    cutSheets(g) {
      const { w, h, N, S, W, small } = g, M = 3000, u = small ? 34 : clamp(w * 0.062, 48, 104);
      const D = {};
      [1, 0.74, 0.44].forEach((f, i) => {
        const y = N * f, x = W * f;
        D[`2${i}`] = `M-${M}-${M}L-${M} ${y}L${lobes([[-60, y * 0.72], [w * 0.24, y * 0.9], [w * 0.5, y * 1.02], [w * 0.76, y * 0.9], [w + 60, y * 0.72]], u * (1.25 - i * 0.12), 0, i * 3)}L${M} ${y}L${M}-${M}Z`;
        D[`1${i}`] = `M-${M}-60L${lobes([[-30, N * (0.12 + i * 0.16)], [x * 0.62, N * (0.42 + i * 0.12)], [x * 0.96, N * 1.12 + i * 14], [x, (N + S) / 2], [x * 0.97, S + 90]], u * (1.12 - i * 0.1), 1, i * 2 + 1)}L-${M} ${h + M}Z`;
        D[`3${i}`] = `M${w + M}-${M}L${pine(w, x * 1.22, N * (-0.22 + i * 0.2), S + 90, u * (1.18 - i * 0.12), i * 2)}L${w + M} ${h + M}Z`;
      });
      const drop = g.wide ? Math.min((h - S) * 0.2, 34) : 6;
      const hill = (x) => S + drop * ((2 * x) / w - 1) ** 2;
      D["00"] = `M-${M} ${h + M}L-${M} ${S + drop}L${grass(w, (x) => hill(x) + 10, small ? 20 : u * 0.42)}L${M} ${S + drop}L${M} ${h + M}Z`;
      D["01"] = `M-${M} ${h + M}V${S + drop + 6}H-10Q${w / 2} ${S - drop + 6} ${w + 10} ${S + drop + 6}H${M}V${h + M}Z`;
      for (const s of this.sheets) for (const p of s.paths) p.setAttribute("d", D[`${s.p}${s.i}`]);

      const star = "M0-10Q1.6-1.6 10 0Q1.6 1.6 0 10Q-1.6 1.6-10 0Q-1.6-1.6 0-10Z", r = small ? 13 : clamp(N * 0.19, 18, 36);
      const mx = g.cx - (g.cx - 0) * (small ? 0.78 : 0.66), my = N * (small ? 0.14 : 0.3);
      this.sky.innerHTML = `
        <g transform="translate(${mx} ${my})"><circle cx="3" cy="5" r="${r}" fill="${INK}" opacity=".3"/><circle r="${r}" fill="#ffe9a6"/><circle cx="${-r * 0.3}" cy="${-r * 0.2}" r="${r * 0.2}" fill="#f5cf6b"/><circle cx="${r * 0.32}" cy="${r * 0.3}" r="${r * 0.13}" fill="#f5cf6b"/></g>
        ${[[0.09, 0.12, 0.7], [0.29, 0.13, 1], [0.335, 0.5, 0.6], [0.66, 0.12, 0.8], [0.86, 0.14, 0.7], [0.235, 0.42, 0.8]].map(([a, b, s]) => `<path d="${star}" transform="translate(${w * a} ${N * b}) scale(${s * (small ? 0.6 : 1.05)})" fill="#ffe9a6"/>`).join("")}`;
    }

    // The cards each of them is still holding.
    deal(p, n) {
      const f = this.fans[p];
      if (f.n === n) return;
      f.n = n;
      const step = Math.min(9, 78 / Math.max(1, n));
      f.el.firstElementChild.innerHTML = Array.from({ length: n }, (_, i) =>
        `<g transform="rotate(${((i - (n - 1) / 2) * step).toFixed(1)})"><rect x="-19" y="-78" width="38" height="54" rx="5" fill="${INK}" stroke="${CREAM}" stroke-width="3"/><path d="M-13-51L0-68L13-51L0-34Z" fill="#6a35c9"/></g>`).join("")
        + `<ellipse cy="-24" rx="25" ry="20" fill="${PAL[p][1]}" class="cutline" stroke="${PAL[p][2]}"/><path d="M-8-34v9M4-35v9" stroke="${INK}" stroke-width="3.5" stroke-linecap="round" opacity=".55"/>`;
    }

    /* ---------- what the game says ---------- */

    update(view) {
      const prev = this.view;
      this.view = view;
      const total = view.totals;
      const mean = total.reduce((a, b) => a + b, 0) / 4;
      this.standing = total.map((v) => clamp((mean - v) / 30, -0.85, 0.7));
      this.retarget();

      const suit = view.trick.length ? view.trick[0].card.suit : null;
      if (suit !== null) {
        const p = this.lead.firstElementChild;
        if (this.suit !== suit) {
          p.setAttribute("d", SUIT[suit]);
          p.setAttribute("fill", TINT[suit]);
          this.leadS.x = 0.6;
        }
        this.suit = suit;
      }
      this.leadS.t = suit === null ? 0 : 1;
      if (suit === null && (!prev || !prev.trick.length)) this.suit = null;

      for (let p = 1; p < 4; p++) this.deal(p, view.handSizes[p]);

      this.arrowS.t = view.passing && view.passTo ? 1 : 0;
      if (view.passTo) this.arrowTo = view.passTo;

      for (let p = 0; p < 4; p++) this.seats[p].classList.toggle("turn", view.turn === p);
      this.main.classList.toggle("my-turn", view.turn === 0);
      if (performance.now() > this.moodUntil) this.settle();
      this.look();
      this.wake();
    }

    // Everyday faces: whoever is about to eat points worries, the rest enjoy it.
    settle() {
      const v = this.view;
      if (!v) return;
      let loser = -1;
      if (v.trick.length) {
        const pts = v.trick.reduce((n, e) => n + (e.card.suit === 3 ? 1 : e.card.suit === 2 && e.card.rank === 10 ? 13 : 0), 0);
        const lead = v.trick[0].card.suit;
        if (pts) loser = v.trick.filter((e) => e.card.suit === lead).sort((a, b) => b.card.rank - a.card.rank)[0].player;
      }
      for (let p = 1; p < 4; p++) {
        this.mood(p, p === loser ? "worry" : loser >= 0 ? "smug" : v.turn === p ? "awake" : "idle");
        this.head[p].tilt.t = v.turn === p ? (p === 1 ? 4 : p === 3 ? -4 : 3) : 0;
        this.head[p].sq.t = 0;
      }
      this.earUp.t = loser === 0 ? 0.62 : v.turn === 0 ? 1.16 : 1;
    }

    took(seat, pts, label = `+${pts}`) {
      if (!pts) return;
      this.moodUntil = performance.now() + 1250;
      for (let p = 1; p < 4; p++) {
        this.mood(p, p === seat ? "cross" : "happy");
        this.head[p].sq.t = p === seat ? -0.24 : 0.06;
        this.head[p].tilt.t = p === seat ? (p === 3 ? 8 : -8) : 0;
      }
      this.earUp.t = seat === 0 ? 0.5 : 1.2;
      const hit = clamp(0.25 + pts / 16, 0, 0.95);
      this.shove = [0, 1, 2, 3].map((p) => (p === seat ? -hit : hit * 0.24));
      this.retarget();
      this.pop.textContent = label;
      this.pop.classList.remove("go");
      void this.pop.offsetWidth;
      this.pop.classList.add("go");
      clearTimeout(this.calmTimer);
      this.calmTimer = setTimeout(() => {
        this.shove = [0, 0, 0, 0];
        this.retarget();
        this.settle();
        this.wake();
      }, 1250);
      this.wake();
    }

    retarget() {
      const lim = [[-0.8, 0.4], [-0.9, 0.6], [-0.95, 0.45], [-0.9, 0.6]];
      this.push.forEach((s, p) => { s.t = clamp(this.standing[p] + this.shove[p], ...lim[p]); });
    }

    mood(p, m) {
      const h = this.head[p];
      if (h.mood === m) return;
      h.mood = m;
      h.el.dataset.mood = m;
    }

    // Eyes go to whoever is playing; on your turn they watch your pointer.
    look() {
      const { g, view: v } = this;
      if (!g || !v) return;
      let at = { x: g.cx, y: g.cy };
      if (v.turn > 0) at = g.heads[v.turn];
      else if (this.pointer) at = this.pointer;
      else if (v.turn === 0 || v.passing) at = { x: g.cx, y: g.S + 60 };
      for (let p = 1; p < 4; p++) {
        const h = this.head[p], q = g.heads[p];
        const to = v.turn === p ? { x: g.cx, y: g.cy } : at;
        const dx = to.x - q.x, dy = to.y - q.y, m = Math.hypot(dx, dy) || 1;
        h.lx.t = dx / m; h.ly.t = dy / m;
      }
      this.wake();
    }

    blink() {
      clearTimeout(this.blinkTimer);
      this.blinkTimer = setTimeout(() => {
        const h = this.head[1 + Math.floor(Math.random() * 3)];
        if (!calm.matches && !document.hidden) {
          h.el.classList.add("blinking");
          setTimeout(() => h.el.classList.remove("blinking"), 110);
        }
        this.blink();
      }, 1300 + Math.random() * 2600);
    }

    /* ---------- motion ---------- */

    springs() {
      const out = [...this.push, this.earUp, this.leadS, this.arrowS];
      for (let p = 1; p < 4; p++) { const h = this.head[p]; out.push(h.sq, h.tilt, h.lx, h.ly); }
      return out;
    }

    wake() {
      if (calm.matches) {
        for (const s of this.springs()) { s.x = s.t; s.v = 0; }
        return this.paint();
      }
      if (this.raf) return;
      let last = performance.now();
      const all = this.springs();
      const tick = (now) => {
        const dt = Math.min(0.3, (now - last) / 1000);
        const n = Math.max(1, Math.ceil(dt * 120));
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
      const [you, fox, owl, bear] = this.push.map((s) => s.x * g.amp);
      const yS = g.S - you;
      const go = { 0: [0, -you], 1: [fox, 0], 2: [0, owl], 3: [-bear, 0] };
      for (const s of this.sheets) {
        const f = s.p === 0 ? 1 : [1, 0.8, 0.5][s.i];
        s.el.setAttribute("transform", `translate(${(go[s.p][0] * f).toFixed(2)} ${(go[s.p][1] * f).toFixed(2)})`);
      }
      const shift = { 1: [fox * 0.7, 0], 2: [0, owl * 0.6], 3: [-bear * 0.7, 0] };
      for (let p = 1; p < 4; p++) {
        const h = this.head[p], q = g.heads[p], s = h.sq.x;
        const long = 1 + s * 0.25, short = 1 + s;
        const [sx, sy] = p === 2 ? [2 - long, short] : [short, 2 - long];
        h.el.setAttribute("transform", `translate(${(q.x + shift[p][0]).toFixed(2)} ${(q.y + shift[p][1]).toFixed(2)}) rotate(${h.tilt.x.toFixed(2)}) scale(${(q.k * sx).toFixed(4)} ${(q.k * sy).toFixed(4)})`);
        const bx = q.x + shift[p][0], by = q.y + shift[p][1];
        this.body[p].setAttribute("transform", `translate(${bx.toFixed(2)} ${(by + (p === 2 ? s * 30 * q.k : 0)).toFixed(2)}) scale(${q.k.toFixed(4)})`);
        const fn = g.fans[p];
        this.fans[p].el.setAttribute("transform", `translate(${(fn.x + shift[p][0]).toFixed(2)} ${(fn.y + shift[p][1]).toFixed(2)}) rotate(${(fn.r + h.tilt.x * 1.4).toFixed(2)}) scale(${fn.k.toFixed(3)})`);
        for (const e of h.pupils) e.g.setAttribute("transform", `translate(${(h.lx.x * e.r * 0.33).toFixed(2)} ${(h.ly.x * e.r * 0.33).toFixed(2)})`);
      }

      const ek = g.small ? 0.52 : clamp(g.cw / 100, 0.6, 1);
      this.ears.forEach((el, i) => {
        const up = this.earUp.x, x = g.cx + (i ? 1 : -1) * (g.E - g.W) * 0.4;
        el.setAttribute("transform", `translate(${x.toFixed(1)} ${(yS + 12 * ek).toFixed(1)}) rotate(${((1 - Math.min(up, 1)) * (i ? 34 : -34)).toFixed(2)}) scale(${ek} ${(ek * up).toFixed(4)})`);
      });

      const size = Math.min(g.E - g.W, g.S - g.N) * 0.0094;
      const L = Math.max(0, this.leadS.x);
      this.lead.setAttribute("transform", `translate(${g.cx} ${g.cy}) rotate(${((1 - L) * -24 - 6).toFixed(2)}) scale(${(size * L).toFixed(4)}) translate(-50 -50)`);
      const A = Math.max(0, this.arrowS.x), rot = { 1: -90, 2: 0, 3: 90 }[this.arrowTo] ?? 0;
      this.arrow.setAttribute("transform", `translate(${g.cx} ${g.cy}) rotate(${rot}) scale(${(size * 0.52 * A).toFixed(4)})`);
    }

    /* ---------- cards and names ---------- */

    static animal(p) { return ANIMAL[p]; }

    card(card) {
      const [bg, shape, ink] = FACE[card.suit];
      const r = card.rank_symbol, wide = r === "10";
      const pts = card.suit === 3 ? 1 : card.suit === 2 && card.rank === 10 ? 13 : 0;
      return `<svg viewBox="-68 -95.2 136 190.4" aria-hidden="true">
        <rect x="-68" y="-96" width="136" height="192" fill="${bg}"/>
        ${COURT[card.rank] ? `
          <circle cx="24" cy="38" r="60" fill="${ink === CREAM ? "#fff" : "#fff6e3"}" opacity=".16"/>
          <g transform="translate(20 36)"><g opacity=".22" transform="translate(4 5)">${COURT[card.rank](INK, INK).replace(/(fill|stroke)="#[0-9a-f]+"/g, `$1="${INK}"`)}</g>${COURT[card.rank](shape, DEEP[card.suit], card.suit === 2)}</g>` : `
          <path d="${SUIT[card.suit]}" transform="translate(29 48) rotate(-12) scale(1.3) translate(-50 -50)" fill="${INK}" opacity=".22"/>
          <path d="${SUIT[card.suit]}" transform="translate(24 42) rotate(-12) scale(1.3) translate(-50 -50)" fill="${shape}"/>
          <path d="${SUIT[card.suit]}" transform="translate(${card.suit === 0 ? "24 36" : "24 42"}) rotate(-12) scale(${r === "A" ? 0.72 : 0.5}) translate(-50 -50)" fill="${r === "A" ? CREAM : bg}"/>`}
        <text x="${wide ? -61 : -57}" y="-31" font-size="${wide ? 64 : 74}" fill="${ink}">${r}</text>
        <path d="${SUIT[card.suit]}" transform="translate(-42 -7) scale(.23) translate(-50 -50)" fill="${ink}"/>
      </svg>${pts ? `<svg class="sting" viewBox="-29 -29 58 58" aria-hidden="true"><path d="${BURST}" fill="#e6126d"/><text y="8" font-size="${pts > 9 ? 21 : 23}" text-anchor="middle" fill="#fff">${pts}</text></svg>` : ""}`;
    }
  }

  PaperScene.kit = { SUIT, FACE, DEEP, COURT, BURST, Spring, eye };     // shared with scene-turf.js
  window.PaperScene = PaperScene;
})();
