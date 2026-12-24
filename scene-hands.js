/* =====================================================================
   Trick-Taking Arena: "Hands on the Table"
   The table from straight above, and three people you only know by their
   hands. The cloth takes the colour of the suit led. They hold their cards
   up at the edge, reach in to play one, and whoever wins rakes the trick home. West slams, North slides and sets it
   straight, East lets it glide the last bit.

   The hands really carry the cards: CardTable asks carry(card, now) where a
   card is while somebody has hold of it, and calls rake() when a trick is won.
   Works for 2, 3 or 4 players and pairs. Seats are relative to the viewer:
   0 you, 1 west, 2 north, 3 east. Styles live in hands.css, on classic.css.
   ===================================================================== */
(() => {
  "use strict";

  const { SUIT, Spring } = PaperScene.kit;
  const K = "#15111d", CR = "#f4e6cb", CS = "#c9ae94", R = "#e23a2c", DR = "#8f1626", O = "#f2a33a", DO = "#a3561c", P = "#1f8a86", DP = "#0d4650";
  const INK = "#14101a", CREAM = "#f3e6cc", RED2 = "#d8382b", GOLD = "#e9a23b";
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v)), RADS = Math.PI / 180, f1 = (v) => v.toFixed(1);
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
  const pip = (s, x, y, k, f) => `<path d="${SUIT[s]}" transform="translate(${x} ${y}) scale(${k}) translate(-50 -50)" fill="${f}"/>`;
  const smooth = (p, closed = true) => {
    const n = p.length, g = (i) => (closed ? p[(i + n) % n] : p[clamp(i, 0, n - 1)]);
    let d = `M${f1(p[0][0])} ${f1(p[0][1])}`;
    for (let i = 0; i < (closed ? n : n - 1); i++) {
      const [a, b, c, e] = [g(i - 1), g(i), g(i + 1), g(i + 2)];
      d += `C${f1(b[0] + (c[0] - a[0]) / 6)} ${f1(b[1] + (c[1] - a[1]) / 6)} ${f1(c[0] - (e[0] - b[0]) / 6)} ${f1(c[1] - (e[1] - b[1]) / 6)} ${f1(c[0])} ${f1(c[1])}`;
    }
    return d + (closed ? "Z" : "");
  };

  /* A hand seen from straight above, in millimetres: wrist at 0,0, fingers toward +x, thumb at -y.
     Every finger is three bones that fold in depth, so a bent finger shortens by the cosine of its bend.
     Three anatomies, measured from photographs; nobody shares a hand. */
  const Rig = (() => {
    const R = Math.PI / 180, c = (a) => Math.cos(a * R), s = (a) => Math.sin(a * R), f = (v) => v.toFixed(1);
    const line = (l) => l.map((q) => `${f(q[0])} ${f(q[1])}`).join("L");
    const WHO = {
      // thick, older, square nails, hair, a signet
      west: { wrist: 34, kx: [87, 93, 88, 78], ky: [-37, -13, 11, 34], len: 0.93, w: [24.5, 25, 24, 21], prof: [1, 0.98, 1.03, 0.91, 0.88, 0.76], nail: [0.6, 0.6, 0.2, 0], thumb: [31, 26, 25, 18], tl: 0.98, wedge: 1, tendon: 0.35, hair: 1, creases: 3 },
      // long and bony: wide joints, thin between, tendons
      north: { wrist: 25, kx: [98, 105, 100, 88], ky: [-28, -9.5, 9, 26], len: 1.14, w: [18.5, 19, 18, 15.5], prof: [1.02, 0.84, 1.14, 0.8, 0.96, 0.76], nail: [0.62, 0.78, 0.3, 0], thumb: [23, 18, 19.5, 13.5], tl: 1.12, wedge: 0.9, tendon: 1, creases: 3, suits: 1 },
      // small, tapering, almond nails past the fingertip
      east: { wrist: 21.5, kx: [80, 86, 82, 73], ky: [-24, -8, 8, 22.5], len: 0.94, w: [16.5, 17, 16, 13.5], prof: [1, 0.95, 0.95, 0.83, 0.77, 0.58], nail: [0.8, 1.5, 1.25, 1], thumb: [21, 17, 15.5, 10.5], tl: 0.92, wedge: 0.45, tendon: 0, creases: 1, ring: 2 },
    };
    const BONE = [[42, 25, 20], [46, 30, 21], [42, 28, 21], [32, 20, 18]];
  
    /* poses. f: index to little, [spread, bend at knuckle, middle joint, last joint]; t: thumb [angle, bend, bend, reach] */
    const pose5 = (a, b, d, e, t) => ({ f: [a, b, d, e], t });
    const POSES = {
      west: {
        rake: pose5([-14, 20, 30, 14], [-3, 18, 32, 14], [8, 20, 32, 14], [22, 22, 32, 12], [-46, 16, 12, 1, -40]),
        wrap: pose5([-4, 14, 30, 20], [1, 12, 32, 20], [6, 14, 34, 20], [12, 16, 36, 20], [-24, 18, 14, 1, 0]),
        rest: pose5([-9, 16, 24, 10], [-2, 14, 26, 12], [5, 16, 28, 12], [15, 18, 26, 10], [-38, 14, 8, 1, 0]),
        // curled round a cigar that comes out between index and middle
        smoke: pose5([-12, 24, 48, 22], [2, 36, 60, 30], [9, 36, 56, 28], [18, 32, 48, 22], [-33, 22, 18, 1, 5]),
        hold: pose5([-7, 6, 12, 6], [0, 5, 12, 6], [6, 6, 14, 6], [14, 10, 16, 6], [-28, 18, 14, 1, 0]),
        carry: pose5([-3, 16, 24, 14], [0, 16, 26, 14], [4, 18, 28, 14], [9, 24, 34, 16], [-20, 20, 14, 1.08, -34]),
        play: pose5([-13, 0, 2, 0], [-3, 0, 0, 0], [7, 0, 2, 0], [20, 0, 4, 0], [-48, 10, 4, 1.02, -36]),
        take: pose5([-10, 30, 42, 22], [-2, 28, 44, 24], [6, 30, 44, 24], [16, 32, 42, 20], [-34, 26, 22, 1, -30]),
        bad: pose5([-3, 62, 86, 40], [0, 60, 88, 40], [3, 62, 86, 40], [7, 64, 84, 40], [-20, 42, 34, 0.95, 2]),
        good: pose5([-19, 0, 6, 0], [-5, 0, 4, 0], [11, 0, 6, 0], [30, 2, 8, 0], [-62, 6, -4, 1.04, -8]),
      },
      north: {
        rake: pose5([-11, 18, 30, 14], [-2, 16, 32, 14], [7, 18, 32, 14], [18, 22, 32, 14], [-42, 16, 12, 1]),
        wrap: pose5([-3, 22, 40, 24], [1, 20, 42, 24], [6, 22, 44, 24], [11, 24, 46, 24], [-22, 18, 14, 1]),
        rest: pose5([-6, 14, 20, 8], [-1, 12, 22, 10], [4, 14, 24, 10], [10, 16, 24, 10], [-30, 12, 8, 1]),
        hold: pose5([-5, 4, 10, 4], [0, 4, 8, 4], [5, 5, 10, 4], [11, 8, 12, 6], [-26, 14, 8, 1]),
        carry: pose5([-2, 9, 18, 10], [1, 10, 20, 12], [7, 44, 82, 34], [11, 48, 84, 34], [-18, 20, 12, 1.08]),
        play: pose5([-3, 2, 4, 2], [2, 2, 3, 2], [7, 46, 84, 34], [11, 50, 86, 34], [-18, 24, 14, 0.98]),
        take: pose5([-7, 24, 40, 20], [-1, 22, 42, 22], [5, 24, 44, 22], [12, 28, 42, 20], [-30, 24, 18, 1]),
        bad: pose5([-10, 30, 66, 30], [-3, 28, 68, 32], [5, 30, 68, 32], [14, 34, 66, 30], [-40, 30, 26, 1]),
        good: pose5([-15, 0, 4, 0], [-4, 0, 2, 0], [8, 0, 4, 0], [23, 2, 6, 0], [-58, 4, -6, 1.02]),
      },
      east: {
        rake: pose5([-11, 16, 24, 10], [-1, 16, 26, 10], [9, 16, 24, 10], [23, 10, 18, 8], [-42, 14, 8, 1]),
        wrap: pose5([-4, 12, 26, 14], [1, 12, 28, 14], [6, 12, 28, 14], [14, 8, 22, 10], [-24, 16, 10, 1]),
        rest: pose5([-6, 14, 18, 6], [1, 18, 22, 8], [7, 16, 18, 6], [16, 8, 12, 4], [-32, 14, 6, 1]),
        hold: pose5([-6, 5, 10, 4], [0, 6, 12, 4], [6, 6, 10, 4], [15, 4, 8, 2], [-28, 14, 8, 1]),
        carry: pose5([-2, 26, 36, 14], [2, 32, 44, 18], [12, 14, 20, 8], [25, 4, 10, 4], [-14, 16, 16, 1.02]),
        play: pose5([-8, 4, 6, 0], [0, 10, 14, 4], [10, 10, 14, 4], [25, 2, 8, 2], [-34, 10, 2, 1.02]),
        take: pose5([-7, 26, 36, 16], [0, 26, 38, 18], [7, 24, 34, 16], [18, 14, 22, 8], [-28, 22, 18, 1]),
        bad: pose5([-3, 58, 80, 36], [0, 58, 84, 38], [4, 54, 78, 34], [12, 40, 58, 24], [-18, 38, 28, 0.96]),
        good: pose5([-15, 0, 4, 0], [-3, 2, 6, 0], [9, 2, 6, 0], [28, -2, 4, 0], [-56, 2, -6, 1.02]),
      },
    };
    const mix = (a, b, t) => a + (b - a) * t;
    const blend = (A, B, t) => ({ f: A.f.map((q, i) => q.map((v, j) => mix(v, B.f[i][j], t))), t: A.t.map((v, j) => mix(v, B.t[j], t)) });
  
    function finger(id, x, y, a, bend, L, w, prof, who, col, side, i) {
      const ux = c(a), uy = s(a), at = (d, o) => [x + ux * d - uy * o, y + uy * d + ux * o];
      let sum = 0, d = 0; const st = [[-13, w * prof[0]], [2, w * prof[0]]], joint = []; let end = w * prof[0] / 2, tip = null, F3 = 90, base3 = 0;
      for (let k = 0; k < 3; k++) {
        sum += bend[k]; const q = c(sum), W = [prof[2], prof[4], prof[5]][k] * w, waist = [prof[1], prof[3], (prof[4] + prof[5]) / 2 + 0.03][k] * w, full = [(prof[0] + prof[2]) / 2, (prof[2] + prof[4]) / 2, (prof[4] + prof[5]) / 2][k] * w;
        if (q < 0.1) break;                                    // folded under the hand: the joint above is what shows
        const len = L[k] * q - (k === 2 ? W * 0.34 : 0) * q;
        if (k === 2) { F3 = q; base3 = d; }
        if (len > 7) st.push([d + len * 0.5, mix(full, waist, Math.min(1, q * q * 1.15))]);
        d += len; end = W / 2;
        if (k < 2) { st.push([d, W]); joint.push([d, W, q, k]); } else { st.push([d - 0.5, W]); tip = d; }
      }
      const keep = st.filter((q, k) => !k || q[0] - st[k - 1][0] > 2.5), last = keep[keep.length - 1];
      const cap = [at(last[0] + end * 0.72, -end * 0.62), at(last[0] + end * 1.0, 0), at(last[0] + end * 0.72, end * 0.62)];
      const out = smooth([...keep.map(([p, W]) => at(p, -W / 2)), ...cap, ...keep.slice().reverse().map(([p, W]) => at(p, W / 2))]);
      const shade = `${smooth([...keep.map(([p, W]) => at(p, W * 0.12 * side)), at(last[0] + end * 1.02, end * 0.1 * side)], false)}L${line([at(last[0] + end * 1.3, end * 1.5 * side), ...keep.slice().reverse().map(([p, W]) => at(p, W * 0.9 * side))])}Z`;
      let more = "";
      for (const [p, W, q, k] of joint) {
        const n = k ? Math.min(2, who.creases) : who.creases, open = Math.max(0, (q - 0.35) / 0.65);
        if (open > 0.05) more += `<g fill="none" stroke="${col.deep}" stroke-width="1.250" stroke-linecap="round" opacity="${f(open)}">${[...Array(n)].map((_, m) => { const o = (m - (n - 1) / 2) * 3.2, h = W * (m === (n >> 1) ? 0.3 : 0.2), b = o * 0.7; const [A, B, C] = [at(p + o, -h), at(p + o + b, 0), at(p + o, h)]; return `<path d="M${line([A])}Q${line([B])} ${line([C])}"/>`; }).join("")}</g>`;
        else more += `<path d="M${line([at(p - W * 0.5, -W * 0.2), at(p, -W * 0.3), at(p + W * 0.3, 0), at(p - W * 0.1, W * 0.05)])}Z" fill="${col.high}" opacity=".5"/>`;
      }
      if (who.hair) more += `<g stroke="${col.deep}" stroke-width="1.100" stroke-linecap="round" opacity=".75">${[[17, -4], [21, 1], [25, -5], [28, 3], [32, -2], [22, 6]].map(([p, o]) => { const z = p * c(bend[0]); return `<path d="M${line([at(z, o)])}L${line([at(z + 5, o + 2.4)])}"/>`; }).join("")}</g>`;
      if (who.suits) { const [px, py] = at(L[0] * c(bend[0]) * 0.52, 0); more += `<g transform="translate(${f(px)} ${f(py)}) rotate(${f(a + 90)}) scale(1 ${f(Math.max(0.3, c(bend[0])))})">${pip(i, 0, 0, 0.105, col.deep)}</g>`; }
      if (tip !== null && F3 > 0.2) {                          // the nail, foreshortened with the last bone
        const [nw, nl, over, almond] = who.nail, W = w * prof[5] * 1.06, len = W * nl * F3, e = last[0] + end * (0.66 + over * F3 * 0.62), h = W * nw / 2 * 1.12;
        const pts = almond ? `M${line([at(e - len, -h * 0.82)])}C${line([at(e - len * 1.22, -h * 0.3)])} ${line([at(e - len * 1.22, h * 0.3)])} ${line([at(e - len, h * 0.82)])}C${line([at(e - len * 0.4, h * 1.06)])} ${line([at(e - len * 0.02, h * 0.62)])} ${line([at(e, 0)])}C${line([at(e - len * 0.02, -h * 0.62)])} ${line([at(e - len * 0.4, -h * 1.06)])} ${line([at(e - len, -h * 0.82)])}Z`
          : `M${line([at(e - len, -h * 0.86)])}Q${line([at(e - len * 1.24, 0)])} ${line([at(e - len, h * 0.86)])}L${line([at(e - len * 0.1, h)])}Q${line([at(e + len * 0.14, 0)])} ${line([at(e - len * 0.1, -h)])}Z`;
        more += `<path d="${pts}" fill="${col.nail}"/>${almond ? `<path d="M${line([at(e - len * 0.86, -h * 0.42 * side), at(e - len * 0.34, -h * 0.5 * side)])}" stroke="#fff" stroke-width="1.700" stroke-linecap="round" opacity=".75"/>` : ""}`;
      }
      if (who.ring === i) more += `<g transform="translate(${at(17 * c(bend[0]), 0).map(f)}) rotate(${f(a)})"><rect x="-3" y="${f(-w * 0.53)}" width="6" height="${f(w * 1.06)}" rx="2.500" fill="${col.ring}"/><path d="M-6.500 0L-2.500-6.500H4L8 0L4 6.500H-2.500Z" fill="${col.gem}"/><path d="M-6.500 0L-2.500-6.500H4L0 0Z" fill="#bff0e4"/></g>`;
      if (who.hair && i === 3) more += `<g transform="translate(${at(16 * c(bend[0]), 0).map(f)}) rotate(${f(a)})"><rect x="-4.500" y="${f(-w * 0.54)}" width="9" height="${f(w * 1.08)}" rx="3" fill="${col.ring}"/><rect x="-7.500" y="-7" width="15" height="14" rx="3" fill="${col.ring}"/><path d="M-4.500 0L0-5L4.500 0L0 5Z" fill="${col.gem}"/></g>`;
      return { out, svg: `<clipPath id="${id}"><path d="${out}"/></clipPath><path d="${out}" fill="${col.lit}" stroke="${col.deep}" stroke-width="1.500" stroke-linejoin="round"/><path d="${shade}" fill="${col.dark}" clip-path="url(#${id})"/><g clip-path="url(#${id})">${who.nail[3] ? "" : more}</g>${who.nail[3] ? more : ""}` };
    }
  
    // who: west/north/east; col: skin; side: +1 when the little-finger side is away from the light
    function hand(name, pose, col, side, id) {
      const who = WHO[name], { kx, ky, w, wrist: h } = who;
      const fs = [0, 1, 2, 3].map((i) => finger(`${id}f${i}`, kx[i], ky[i], pose.f[i][0], pose.f[i].slice(1), BONE[i].map((b) => b * who.len), w[i], who.prof, who, col, side, i));
      const cs = pose.f.map((q) => Math.max(0.25, c(q[1])));
      // thumb: turns in the plane of the table, so it is a bent chain
      const [ta, t1, t2, reach] = pose.t, T = who.thumb, tl = who.tl * reach, A = [ta, ta + t1, ta + t1 + t2], j = [[16, -h * 0.72]];
      [44, 33, 26].forEach((l, k) => j.push([j[k][0] + c(A[k]) * l * tl, j[k][1] + s(A[k]) * l * tl]));
      const off = (q, a, o) => [q[0] - s(a) * o, q[1] + c(a) * o], half = (q, r, t = 0.5) => [mix(q[0], r[0], t), mix(q[1], r[1], t)];
      const tt = [[[-14, -h * 0.55], -24, T[0] * 0.5], [j[0], A[0], T[0]], [half(j[0], j[1]), A[0], (T[0] + T[1]) / 2 + 1], [j[1], (A[0] + A[1]) / 2, T[1] * 1.04], [half(j[1], j[2]), A[1], T[1] * 0.9], [j[2], (A[1] + A[2]) / 2, T[2]], [half(j[2], j[3], 0.55), A[2], T[2] * 0.93]];
      const tip = [j[3][0], j[3][1]], thumb = smooth([...tt.map(([q, a, W]) => off(q, a, -W / 2)), off(half(j[2], j[3], 0.93), A[2], -T[3] * 0.4), tip, off(half(j[2], j[3], 0.93), A[2], T[3] * 0.4), ...tt.slice().reverse().map(([q, a, W]) => off(q, a, W / 2))]);
      const tshade = `${smooth([...tt.map(([q, a, W]) => off(q, a, W * 0.1 * side)), tip], false)}L${line([off(tip, A[2], T[3] * 1.4 * side), ...tt.slice().reverse().map(([q, a, W]) => off(q, a, W * 0.9 * side))])}Z`;
      const na = A[2], nb = half(j[2], j[3], 0.66), almond = who.nail[3], nl = T[3] * (almond ? 1.15 : 0.62), nh = T[3] * 0.36, npt = (d, o) => off([nb[0] + c(na) * d, nb[1] + s(na) * d], na, o - T[3] * 0.1);
      const tnail = almond ? `M${line([npt(-nl * 0.35, -nh)])}Q${line([npt(-nl * 0.6, 0)])} ${line([npt(-nl * 0.35, nh)])}Q${line([npt(nl * 0.6, nh * 0.9)])} ${line([npt(nl * 0.85, 0)])}Q${line([npt(nl * 0.6, -nh * 0.9)])} ${line([npt(-nl * 0.35, -nh)])}Z` : `M${line([npt(-nl * 0.5, -nh)])}Q${line([npt(-nl * 0.75, 0)])} ${line([npt(-nl * 0.5, nh)])}L${line([npt(nl * 0.5, nh)])}Q${line([npt(nl * 0.72, 0)])} ${line([npt(nl * 0.5, -nh)])}Z`;
      // the back of the hand, out to the webs between the fingers
      const front = []; for (let i = 0; i < 4; i++) { front.push([kx[i] + 13 * cs[i], ky[i]]); if (i < 3) front.push([(kx[i] + kx[i + 1]) / 2 + 19 * (cs[i] + cs[i + 1]) / 2, (ky[i] + ky[i + 1]) / 2 + (s(pose.f[i][0]) + s(pose.f[i + 1][0])) * 9]); }
      const palm = smooth([[-46, -h * 0.7], [-20, -h * 0.9], [0, -h], [26, -h * 1.03 - 1], [kx[0] * 0.62, ky[0] * 0.94 - w[0] * 0.2], [kx[0] - 12, ky[0] - w[0] * 0.47], [kx[0] + 9 * cs[0], ky[0] - w[0] * 0.47], ...front, [kx[3] + 8 * cs[3], ky[3] + w[3] * 0.46], [kx[3] - 14, ky[3] + w[3] * 0.56], [kx[3] * 0.5, mix(h, ky[3] + w[3] * 0.5, 0.62)], [18, h * 1.02], [0, h], [-20, h * 0.9], [-46, h * 0.7]]);
      const m = kx[1] / 97, v = Math.abs(ky[0]) / 31, pt = (l) => line(l.map(([x, y]) => [x * m, y * v]));
      const dark = side > 0 ? `M${pt([[-60, 6], [24, 11], [66, 0], [80, -12], [94, -7], [101, 2], [116, 14], [150, 80], [-60, 80]])}Z` : `M${pt([[-60, -5], [20, -6], [56, -21], [80, -19], [94, -30], [118, -80], [-60, -80]])}Z`;
      const web = `M${line([[-12, -h * 0.55]])}L${line([[8, -h * 1.02], off(half(j[0], j[1], 0.55), A[0], -T[0] * 0.1), off(j[1], A[0], T[1] * 0.42)])}Q${line([[mix(j[1][0], kx[0], 0.42), mix(j[1][1], ky[0] - w[0] * 0.5, 0.62)]])} ${line([[kx[0] - 6, ky[0] - w[0] * 0.44]])}L${line([[kx[0] - 16, ky[0] + 8], [30, 0]])}Z`;
      const q = side > 0 ? 1 : -1, deco = [];
      if (who.tendon) deco.push(`<g fill="${col.dark}" opacity="${f(who.tendon * 0.9)}">${[0, 1, 2, 3].map((i) => { const X = kx[i] - 13, Y = ky[i], e = [who.tendon < 0.5 ? 46 : 22, Y * 0.42]; return `<path d="M${line([[X, Y - 1.2 * q], [mix(X, e[0], 0.4), mix(Y, e[1], 0.4) + 2.6 * q], e, [mix(X, e[0], 0.4), mix(Y, e[1], 0.4) - 0.4 * q]])}Z"/>`; }).join("")}</g>`);
      if (who.suits) deco.push(`<path d="M8 6C22 2 28 10 40 6S58 14 74 11M40 6C48 0 56 2 66-2" fill="none" stroke="${col.deep}" stroke-width="1.600" stroke-linecap="round" opacity=".5"/>`);
      if (who.hair) deco.push(`<g stroke="${col.deep}" stroke-width="1.200" stroke-linecap="round" opacity=".7">${[[4, 20], [12, 24], [16, 17], [24, 23], [30, 28], [34, 20], [42, 27], [46, 33], [8, 12], [22, 11], [54, 30], [36, 13]].map(([x, y]) => `<path d="M${x} ${y}l7 2.500"/>`).join("")}</g>`);
      deco.push(`<g fill="${col.deep}" opacity="${f(0.8 * who.wedge)}">${[0, 1, 2, 3].map((i) => { const z = w[i] / 22 * (0.7 + 0.5 * who.wedge), X = kx[i], Y = ky[i]; return `<path d="M${line([[X - 13 * z, Y - 4 * q * z], [X, Y - 7.5 * q * z], [X + 8 * z, Y + q * z], [X - 3 * z, Y - q * z]])}Z"/>`; }).join("")}</g>`);
      const cp = `${id}p`;
      return {
        shape: [palm, thumb, web, ...fs.map((d) => d.out)],
        under: `<clipPath id="${id}t"><path d="${thumb}"/></clipPath><path d="${thumb}" fill="${col.lit}" stroke="${col.deep}" stroke-width="1.500"/><path d="${tshade}" fill="${col.dark}" clip-path="url(#${id}t)"/><path d="${tnail}" fill="${col.nail}"/><path d="M${line([off(j[2], (A[1] + A[2]) / 2, -T[2] * 0.24)])}Q${line([[j[2][0] + c(A[2]) * 3, j[2][1] + s(A[2]) * 3]])} ${line([off(j[2], (A[1] + A[2]) / 2, T[2] * 0.24)])}" fill="none" stroke="${col.deep}" stroke-width="1.300" stroke-linecap="round"/>`,
        over: `<path d="${web}" fill="${side > 0 ? col.lit : col.dark}"/><path d="${palm}" fill="none" stroke="${col.deep}" stroke-width="3" stroke-linejoin="round"/>${(side > 0 ? [3, 2, 1, 0] : [0, 1, 2, 3]).map((i) => fs[i].svg).join("")}<path d="${web}" fill="${side > 0 ? col.lit : col.dark}"/><clipPath id="${cp}"><path d="${palm}"/></clipPath><path d="${palm}" fill="${col.lit}"/><g clip-path="url(#${cp})"><path d="${dark}" fill="${col.dark}"/>${deco.join("")}</g>`,
      };
    }
  
    const SLEEVES = {
      west: { half: 62, cuff: [40, CR, CS], button: O }, north: { half: 46, cuff: [31, DP, "#082c36"], stripe: P }, east: { half: 44, cuff: [27, P, DP], bangle: O },
    };
    // the forearm points from the wrist back to an elbow outside the picture
    function sleeve(name, coat, weave, s0) {
      const z = SLEEVES[name], a = z.half, k = z.cuff[0];
      const d = `M-3000 ${-a - 26}L-160 ${-a}L-128 ${-a + 6}L-62 ${-k - 3}V${k + 3}L-116 ${a - 4}L-160 ${a - 2}L-3000 ${a + 30}Z`;
      return { shape: d, svg: `<path d="${d}" fill="${coat}"/><path d="${d}" fill="url(#hands-${weave})"/><path d="M-3000 ${8 * s0}L-160 ${4 * s0}L-132 ${12 * s0}L-62 ${3 * s0}V${(k + 3) * s0}L-116 ${(a - 4) * s0}L-160 ${(a - 2) * s0}L-3000 ${(a + 30) * s0}ZM-110 ${-(a - 12) * s0}L-94 ${-k * 0.4 * s0}L-96 ${-(k + 6) * s0}Z" fill="${K}" opacity=".5"/>`,
        cuff: `<path d="M-68 ${-k}L-17 ${-k * 0.88}V${k * 0.88}L-68 ${k}Z" fill="${z.cuff[1]}"/><path d="M-68 ${6 * s0}L-17 ${4 * s0}V${k * 0.88 * s0}L-68 ${k * s0}Z" fill="${z.cuff[2]}"/>${z.button ? `<circle cx="-42" cy="${-18 * s0}" r="6" fill="${z.button}"/><circle cx="-42" cy="${-18 * s0}" r="2.500" fill="${K}"/>` : ""}${z.stripe ? `<path d="M-30 ${-k * 0.9}V${k * 0.9}" stroke="${z.stripe}" stroke-width="3"/>` : ""}${z.bangle ? `<path d="M-9 ${-k * 0.94}Q-2 0-9 ${k * 0.94}M-2 ${-k * 0.9}Q5 0-2 ${k * 0.9}" fill="none" stroke="${z.bangle}" stroke-width="4.500" stroke-linecap="round"/><path d="M-9 ${-k * 0.94}Q-6-10-5.500 0" fill="none" stroke="#ffe0a0" stroke-width="2"/>` : ""}` };
    }
    return { POSES, blend, hand, sleeve, WHO };
  })();

  /* ---------- who sits where ---------- */

  const NAME = [null, "west", "north", "east"];
  const SKIN = {
    west: { lit: "#f2664a", dark: DR, deep: "#5c0c1c", nail: "#f9a58c", ring: O, gem: K, high: "#ff9478" },
    north: { lit: P, dark: DP, deep: "#082c36", nail: "#7fc4ba", high: "#5fb5a8" },
    east: { lit: O, dark: DO, deep: "#6d3410", nail: R, ring: CR, gem: P, high: "#ffd08a" },
  };
  const COAT = { west: [DR, "pin"], north: [DP, "rib"], east: [O, "hound"] };
  const PAIRS = { ...COAT, east: [R, "hound"] };           // in pairs the other two wear the same red
  const BUILD = { west: { z: 1.2, flip: 1, side: 1, hold: 182 }, north: { z: 1.14, flip: 1, side: -1, hold: 224 }, east: { z: 1.2, flip: -1, side: 1, hold: 164 } };

  // The table, from its dark edge to the light in the middle, then the big mark: bare, and for each suit led.
  // The fourth is the suit's own colour, and hands.css paints its cards in exactly that.
  const BARE = ["#12241f", "#152f27", "#1b4538", "#235a49", "#2a6c57"];
  const CLOTH = [
    ["#0f2412", "#153619", "#1a4f24", "#1f6b2f", "#2c7d3c", "#3f9150"], ["#2c1204", "#4c2008", "#83390a", "#bf5610", "#cc6a22", "#dc8340"],
    ["#11112c", "#191a48", "#24276d", "#2f3396", "#3d41a8", "#5358bf"], ["#2a060e", "#480a18", "#7a1024", "#b01c33", "#bd2f45", "#cf4a5d"]];

  // One arm, in two halves: a held card goes between the thumb and the fingers.
  function draw(id, name, coat, { x, y, r, k, flip = 1, side = 1, lift = 0, arm = r, pose }) {
    const h = Rig.hand(name, pose, SKIN[name], side, id), v = Rig.sleeve(name, ...coat, side), q = BUILD[name].z * k * (1 + lift * 0.05), hx = `rotate(${f1(r)}) scale(${q.toFixed(4)} ${(flip * q).toFixed(4)})`, ax = `rotate(${f1(arm)}) scale(${q.toFixed(4)} ${(flip * q).toFixed(4)})`, at = `translate(${f1(x)} ${f1(y)})`;
    return [`<g transform="translate(${f1(x + (10 + lift * 26) * k)} ${f1(y + (15 + lift * 46) * k)})" fill="#0b0810" opacity="${(0.42 - lift * 0.1).toFixed(2)}"><path transform="${ax}" d="${v.shape}"/><g transform="${hx}">${h.shape.map((d) => `<path d="${d}"/>`).join("")}</g></g><g transform="${at}"><g transform="${hx}">${h.under}</g></g>`,
      `<g transform="${at}"><g transform="${ax}">${v.svg}</g><g transform="${hx}">${h.over}</g><g transform="${ax}">${v.cuff}</g></g>`];
  }

  /* Moving pictures. Every part of an arm is its own small picture; the browser slides it about, and the
     drawing is only made again when the fingers change. Boxes are in rig units: x, y, width, height. */
  const BOX = { hand: [-62, -165, 350, 330], cuff: [-76, -48, 90, 96], fan: [-190, -190, 380, 380], pack: [-80, -100, 175, 215] };
  const pic = (cls) => `<svg class="limb ${cls}"></svg>`, print = (cls) => `<canvas class="limb ${cls}" hidden></canvas>`;
  const fit = (el, [x, y, w, h], q) => { el.setAttribute("viewBox", `${f1(x)} ${f1(y)} ${f1(w)} ${f1(h)}`); el.style.width = `${f1(w * q)}px`; el.style.height = `${f1(h * q)}px`; };
  const shift = (el, x, y, rot, sx, sy, [bx, by], q) => { el.style.transform = `translate3d(${x.toFixed(2)}px,${y.toFixed(2)}px,0) rotate(${rot.toFixed(2)}deg) scale(${sx.toFixed(4)},${sy.toFixed(4)}) translate(${(bx * q).toFixed(2)}px,${(by * q).toFixed(2)}px)`; };
  const gapOf = (A, B) => { let d = 0; for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) d = Math.max(d, Math.abs(A.f[i][j] - B.f[i][j])); for (let j = 0; j < 4; j++) d = Math.max(d, Math.abs(A.t[j] - B.t[j]) * (j === 3 ? 60 : 1)); return d; };

  /* On a phone, painting is the slow part. So there the fingers are not drawn while they move: every pose the
     hands use is painted once, in spare moments, and a moving hand shows whichever is nearest. Until the set
     is ready (and always on larger screens) the hands are drawn live. */
  const Poses = {
    box: { palm: [-62, -140, 330, 280], under: [-30, -145, 200, 150], over: [-62, -140, 330, 280] },
    ways: [["rest", "carry"], ["carry", "play"], ["play", "rest"], ["rest", "good"], ["good", "rake"], ["rest", "bad"]],
    sets: new Map(),
    // -> { q, list: [{ pose, palm, under, over }] }, painted for hands of this size
    get(name, side, q) {
      const key = `${name} ${side} ${q.toFixed(3)}`;
      if (!this.sets.has(key)) {
        for (const k of this.sets.keys()) if (k.startsWith(`${name} `)) this.sets.delete(k);      // the screen changed size
        this.sets.set(key, this.make(name, side, q));
      }
      return this.sets.get(key);
    },
    async make(name, side, q) {
      const P = { ...Rig.POSES[name], ...(name === "west" && { rest: Rig.POSES.west.smoke }) }, poses = ["rest", "carry", "play", "good", "rake", "bad"].map((n) => P[n]);
      for (const [a, b] of this.ways) poses.push(Rig.blend(P[a], P[b], 0.35), Rig.blend(P[a], P[b], 0.7));
      const fine = Math.min(2, window.devicePixelRatio || 1), list = [];
      const spare = () => new Promise((go) => (window.requestIdleCallback ? requestIdleCallback(go, { timeout: 400 }) : setTimeout(go, 40)));
      const print = async (inner, [x, y, w, h], z) => {
        const W = Math.ceil(w * q * z), H = Math.ceil(h * q * z), img = new Image();
        img.src = `data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="${x} ${y} ${w} ${h}" preserveAspectRatio="none">${inner}</svg>`)}`;
        await img.decode();
        await spare();
        const c = document.createElement("canvas");
        c.width = W; c.height = H;
        c.getContext("2d").drawImage(img, 0, 0, W, H);
        return c;
      };
      for (const [i, pose] of poses.entries()) {
        await spare();
        const d = Rig.hand(name, pose, SKIN[name], side, `sp${i}`);
        list.push({ pose,
          palm: await print(`<g fill="#0b0810">${d.shape.map((t) => `<path d="${t}"/>`).join("")}</g>`, this.box.palm, 1),
          under: await print(d.under, this.box.under, fine), over: await print(d.over, this.box.over, fine) });
      }
      return { list };
    },
  };

  /* ---------- things ---------- */

  const dark = (inner, x = 12, y = 20) => `<g class="sh" data-x="${x}" data-y="${y}" transform="translate(${x} ${y})" fill="${K}" opacity=".42">${inner}</g>`;
  /* A tumbler from straight above, measured from a photograph: a thick clear wall you see the cloth through, the drink
     well inside it, five blunt lumps of ice packed round a dark middle, and amber light thrown into the shadow. */
  const LUMPS = [[-19, -7, 29, 25, -14, 0], [8, -25, 21, 20, 18, 0], [25, -7, 19, 21, 34, 0], [-12, 20, 19, 18, 30, 0], [11, 12, 30, 27, -24, 1]];
  const lump = ([x, y, w, h, r, lit]) => { const a = w / 2, b = h / 2, d = `M${-a * 0.72} ${-b}Q0 ${-b * 1.12} ${a * 0.7} ${-b * 0.96}Q${a} ${-b * 0.9} ${a * 0.98} ${-b * 0.6}Q${a * 1.08} 0 ${a * 0.94} ${b * 0.66}Q${a * 0.9} ${b} ${a * 0.55} ${b * 0.98}Q0 ${b * 1.1} ${-a * 0.66} ${b * 0.95}Q${-a} ${b * 0.9} ${-a * 0.97} ${b * 0.5}Q${-a * 1.08} 0 ${-a * 0.96} ${-b * 0.6}Q${-a * 0.94} ${-b} ${-a * 0.72} ${-b}Z`;
    return `<g transform="translate(${x} ${y}) rotate(${r})"><path d="${d}" transform="translate(1.500 2.500)" fill="#5e2a0c" opacity=".6"/><path d="${d}" fill="${lit ? "#ffd98f" : "#e9ab5c"}"/><path d="${d}" transform="translate(${-a * 0.1} ${-b * 0.12}) scale(.74)" fill="${lit ? "#fff3d2" : "#f7cf8e"}"/><path d="M${-a * 0.55} ${b * 0.3}L${-a * 0.5} ${-b * 0.5}Q${-a * 0.45} ${-b * 0.66} ${-a * 0.2} ${-b * 0.66}H${a * 0.25}" fill="none" stroke="#fffaf0" stroke-width="2" stroke-linecap="round" opacity="${lit ? 1 : 0.75}"/></g>`; };
  const GLASS = `<circle cx="10" cy="15" r="50" fill="${K}" opacity=".42"/><path d="M47.300 19.100A51 51 0 0 1 1.800 51Q46.500 66.600 47.300 19.100Z" fill="#c9822f" opacity=".75"/><path d="M41.800 29.300A51 51 0 0 1 15.800 48.500Q37.200 54.400 41.800 29.300Z" fill="#ffc766" opacity=".9"/>
    <circle r="50" fill="#dff0e4" opacity=".26"/><circle r="48.500" fill="none" stroke="#f7f1df" stroke-width="3"/><circle r="41" fill="none" stroke="#f7f1df" stroke-width="1.500" opacity=".5"/>
    <g stroke="#f7f1df" stroke-width="2" stroke-linecap="round" opacity=".55">${[...Array(20)].map((_, i) => `<path d="M42.500 0H46" transform="rotate(${i * 18})"/>`).join("")}</g>
    <path d="M-39.400 22.800A45.500 45.500 0 0 1-41.200-19.200" fill="none" stroke="${K}" stroke-width="5" opacity=".28"/>
    <g class="drink"><circle r="39.500" fill="#6b300f"/><circle r="38" fill="#b4621b"/><path d="M38 0A38 38 0 0 1-22 31C-4 34 24 24 27-27A38 38 0 0 1 38 0Z" fill="#f2a33a"/><g class="ice">${LUMPS.map(lump).join("")}</g><path d="M33 11A35 35 0 0 1 8 34" fill="none" stroke="#ffe2a0" stroke-width="2.500" stroke-linecap="round"/></g>
    <path d="M-39-24A46 46 0 0 1-15-43.500" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round"/><path d="M-8-45.300A46 46 0 0 1-3-45.900" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round"/><path d="M43.500 15A46 46 0 0 1 25 38.600" fill="none" stroke="#ffc766" stroke-width="4" stroke-linecap="round"/>`;
  const WATCH = `${dark(`<circle r="37"/>`, 6, 9)}<path d="M-2 38C-8 74-52 66-74 92C-92 114-128 108-150 128" fill="none" stroke="#b97a26" stroke-width="7" stroke-dasharray="9 5"/><circle r="37" fill="#b97a26"/><path d="M-37 0A37 37 0 0 1 26-26L-26 26A37 37 0 0 1-37 0Z" fill="${GOLD}"/><circle r="29" fill="${CREAM}"/>${[...Array(12)].map((_, i) => `<path d="M0-26V-21" stroke="${INK}" stroke-width="${i % 3 ? 1.500 : 4}" transform="rotate(${i * 30})"/>`).join("")}<path d="M0 2V-17M0 0L12 8" stroke="${INK}" stroke-width="4" stroke-linecap="round"/><circle r="3.500" fill="${RED2}"/>`;
  const SPECS = `${dark(`<ellipse rx="30" ry="25"/><ellipse cx="76" rx="30" ry="25"/>`, 6, 9)}<path d="M-30-4L-46 34M106-4L120 34" stroke="${CREAM}" stroke-width="5" stroke-linecap="round"/><path d="M28-6Q38-14 48-6" fill="none" stroke="${CREAM}" stroke-width="6"/>${[0, 76].map((x) => `<g transform="translate(${x})"><ellipse rx="30" ry="25" fill="#0d3a40" stroke="${CREAM}" stroke-width="5.500"/><path d="M-20-10L-6-20L-18 12L-24 4Z" fill="#79c0b4"/></g>`).join("")}`;
  const LIPSTICK = `${dark(`<rect x="-62" y="-13" width="118" height="26" rx="5"/>`, 5, 9)}<rect x="2" y="-13" width="54" height="26" rx="4" fill="${INK}"/><rect x="2" y="-13" width="54" height="9" rx="4" fill="#4a3d63"/><rect x="-22" y="-11" width="26" height="22" fill="${GOLD}"/><rect x="-22" y="-11" width="26" height="7" fill="#ffd38a"/><path d="M-22-9H-46C-58-9-62 4-52 9H-22Z" fill="${RED2}"/><path d="M-22-9H-46C-54-9-58-3-57 1H-22Z" fill="#ff7a63"/>`;
  /* The court. Like everyone here, they are known by their hands: the Jack grips a blade, the Queen
     holds a flower, the King lifts his crown. Four houses, one per suit: a skin that stands out
     on the suit's colour, and their own blade, bloom and crown. Drawn in card units, the middle of the card at 0,0. */
  let ids = 0;
  const HOUSE = [
    { lit: "#d99a66", dark: "#8f4f2c", deep: "#3a1a0c", high: "#f0bf90", nail: "#f7dcc0", coat: "#0e2b1a", trim: "#d9efb0", bloom: "#f3e6cc", bloom2: "#bcd79a" },
    { lit: "#96532f", dark: "#5a2814", deep: "#260c05", high: "#c9855a", nail: "#ffd9a6", coat: "#2c0f08", trim: "#ffdf94", bloom: "#fff0cf", bloom2: "#f2a33a" },
    { lit: "#c9c3ff", dark: "#7a70cc", deep: "#17143d", high: "#e6e3ff", nail: "#f3e6cc", coat: "#121030", trim: "#f3e6cc", bloom: "#a99cf5", bloom2: "#6152c0" },
    { lit: "#ffdccb", dark: "#d48a7c", deep: "#4d0815", high: "#fff1e8", nail: "#8f1626", coat: "#3d0610", trim: "#f4e6cb", bloom: "#ffb09e", bloom2: "#e36a5c" },
  ];
  const STEEL = CREAM, STEEL2 = "#b9a68c", GOLD2 = "#b96a1f";
  const BLADE = [          // edge up; [light side, dark side]
    ["M-9 0C-15-28-12-54 3-82C10-54 12-26 9 0Z", "M1 0C-3-28-3-56 3-82C10-54 12-26 9 0Z"],
    ["M-5 0L-8-14L0-92L8-14L5 0Z", "M0 0V-92L8-14L5 0Z"],
    ["M-6 0C-7-14-14-28-11-42C-8-60-2-72 0-86C2-72 8-60 11-42C14-28 7-14 6 0Z", "M0 0V-86C2-72 8-60 11-42C14-28 7-14 6 0Z"],
    ["M-8 0C-14-12-2-20-8-34C-14-48-2-54-4-68L4-88C8-74 12-66 7-54C2-42 14-32 8-20C4-12 10-6 8 0Z", "M0 0C-5-12 6-20 0-34C-5-48 6-54 1-68L4-88C8-74 12-66 7-54C2-42 14-32 8-20C4-12 10-6 8 0Z"],
  ];
  const petals = (n, d, f, off = 0) => [...Array(n)].map((_, i) => `<path d="${d}" fill="${f}" transform="rotate(${off + (i * 360) / n})"/>`).join("");
  const BLOOM = [
    (h) => petals(3, "M0 2C-10-6-24-14-22-28C-20-39-6-40 0-31C6-40 20-39 22-28C24-14 10-6 0 2Z", h.bloom) + petals(3, "M0 2C2-10 1-22 0-31C6-40 20-39 22-28C24-14 10-6 0 2Z", h.bloom2) + petals(3, "M0-4V-22", "none") + `<circle r="6" fill="${GOLD}"/>`,
    (h) => petals(4, "M0 0L-15-20L0-42L15-20Z", h.bloom2, 45) + petals(4, "M0 0L-13-20L0-44L13-20Z", h.bloom) + petals(4, "M0 0V-44L13-20Z", "#f0c98a") + `<path d="M0-10L10 0L0 10L-10 0Z" fill="${RED2}"/><path d="M0-10L10 0H-10Z" fill="#ff7a5c"/>`,
    (h) => `<path d="M-20 18C-38 8-34-20-24-34C-18-22-8-14 0-14C8-14 18-22 24-34C34-20 38 8 20 18C12 26-12 26-20 18Z" fill="${h.bloom2}"/><path d="M0-46C16-28 24-10 18 6C14 20-14 20-18 6C-24-10-16-28 0-46Z" fill="${h.bloom}"/><path d="M0-46C16-28 24-10 18 6C15 16 6 18 0 17Z" fill="#8375dd"/><path d="M-24-34C-22-10-14 10 0 22C-22 26-36 10-24-34Z" fill="#cdc4ff"/><path d="M24-34C22-10 14 10 0 22C22 26 36 10 24-34Z" fill="${h.bloom2}"/>`,
    (h) => `<circle r="35" fill="${h.bloom2}"/><path d="M-35 0C-38-24-20-38 0-37C-17-28-21-12-12 2C-21 9-31 8-35 0ZM35 0C39-24 20-38 0-37C18-29 24-14 13 0C22 9 31 8 35 0ZM-27 22C-13 40 15 40 28 21C15 25 6 20 0 11C-6 20-17 26-27 22Z" fill="${h.bloom}"/><path d="M-14-7C-12-23 12-23 14-7C14 6-3 9-7 0C-9-8 4-11 6-4" fill="none" stroke="#8f1626" stroke-width="4" stroke-linecap="round"/>`,
  ];
  const CROWN = [
    ["M-42 26L-46-20C-38-8-30-6-24-12C-22-24-12-34 0-40C12-34 22-24 24-12C30-6 38-8 46-20L42 26Z", [[-46, -24], [0, -45], [46, -24]]],
    ["M-42 26L-50-24L-30-4L-22-38L-4-8L0-46L4-8L22-38L30-4L50-24L42 26Z", [[-50, -27], [-22, -41], [0, -49], [22, -41], [50, -27]]],
    ["M-42 26L-52-28L-26-2L0-48L26-2L52-28L42 26Z", [[-52, -32], [0, -53], [52, -32]]],
    ["M-42 26C-56 4-54-22-38-30C-24-34-12-24-8-8C-12-26-8-38 0-46C8-38 12-26 8-8C12-24 24-34 38-30C54-22 56 4 42 26Z", [[-38, -33], [0, -50], [38, -33]]],
  ];
  const RIGHT = '<clipPath id="ID"><rect x="0" y="-70" width="80" height="140"/></clipPath>';
  const POSE = {
    J: { f: [[-3, 50, 78, 34], [0, 48, 80, 36], [4, 50, 80, 36], [8, 54, 78, 36]], t: [-22, 34, 40, 1] },
    Q: { f: [[-2, 20, 40, 18], [5, 24, 48, 22], [17, 8, 16, 6], [32, 0, 6, 2]], t: [-16, 14, 14, 1.06] },
    K: { f: [[-8, 14, 30, 16], [-1, 12, 30, 18], [6, 14, 32, 18], [14, 18, 32, 16]], t: [-30, 20, 16, 1.02] },
  };
  const COURT = {
    J: { who: "north", x: 42, y: 66, r: -146, k: 0.47, flip: -1, side: 1, at: [6, 41, 34, 0.86] },
    Q: { who: "east", x: 69, y: 74, r: -157, k: 0.56, flip: -1, side: 1, at: [20, -19, 4, 0.86] },
    K: { who: "west", x: 38, y: 78, r: -104, k: 0.47, flip: 1, side: 1, at: [18, -13, 5, 0.72] },
  };
  function court(r, s) {
    const h = HOUSE[s], c = COURT[r], id = `ct${++ids}`, [ox, oy, oa, ok] = c.at;
    const thing = r === "J"
      ? `<path d="${BLADE[s][0]}" fill="${STEEL}" transform="translate(0 -24)"/><path d="${BLADE[s][1]}" fill="${STEEL2}" transform="translate(0 -24)"/><path d="M-21-30C-10-25 10-25 21-30L24-22C11-15-11-15-24-22Z" fill="${GOLD}"/><path d="M0-26.200C8-26 15-27.500 21-30L24-22C16-18 8-16.700 0-16.700Z" fill="${GOLD2}"/><path d="M-5-20H5V32H-5Z" fill="${h.coat}"/><circle cy="40" r="12.500" fill="${GOLD}"/>${pip(s, 0, 40, 0.155, h.deep)}`
      : r === "Q"
        ? `<path d="M0 14C-5 40-4 66 6 96" fill="none" stroke="#2f7a55" stroke-width="5" stroke-linecap="round"/><path d="M-3 48C-20 34-34 38-40 48C-30 60-14 60-3 48Z" fill="#3f9468"/><path d="M-3 48C-14 46-28 46-40 48C-30 60-14 60-3 48Z" fill="#2a6b4b"/>${BLOOM[s](h)}`
        : `<path d="${CROWN[s][0]}" fill="${GOLD}"/><g clip-path="url(#${id}h)"><path d="${CROWN[s][0]}" fill="${GOLD2}"/></g>${CROWN[s][1].map(([x, y]) => `<circle cx="${x}" cy="${y}" r="6" fill="${h.lit}"/>`).join("")}${pip(s, 0, 0, 0.27, h.deep)}<path d="M-43 24H43V40Q0 46-43 40Z" fill="${CREAM}"/><path d="M0 24H43V40Q22 43 0 43Z" fill="${CS}"/>${RIGHT.replace("ID", `${id}h`)}`;
    const hand = Rig.hand(c.who, POSE[r], { ...h, nail: r === "K" ? h.high : h.nail, ring: r === "Q" ? CREAM : GOLD, gem: r === "Q" ? RED2 : h.deep }, c.side, id);
    const q = c.k, place = `translate(${c.x} ${c.y}) rotate(${c.r}) scale(${q} ${c.flip * q})`;
    const cuff = {
      J: `<path d="M-200-48L-58-40L-14-29V29L-58 40L-200 48Z" fill="${h.trim}"/><path d="M-200 6L-14 4V29L-58 40L-200 48Z" fill="${h.dark}"/><path d="M-52-40V40M-34-35V35M-70-44V44" stroke="${h.coat}" stroke-width="7"/>`,
      Q: `<path d="M-200-60L-46-34V34L-200 60Z" fill="${h.coat}"/>${[-30, -15, 0, 15, 30].map((y) => `<circle cx="-36" cy="${y}" r="11" fill="${y > 6 ? CS : CREAM}"/>`).join("")}<path d="M-50-36V36" stroke="${GOLD}" stroke-width="6"/><path d="M-13-21Q-6 0-13 21M-5-20Q2 0-5 20" fill="none" stroke="${GOLD}" stroke-width="4.500" stroke-linecap="round"/>`,
      K: `<path d="M-200-74L-60-56V56L-200 74Z" fill="${h.coat}"/><path d="M-64-50Q-38-58-14-44V44Q-38 58-64 50Z" fill="${CREAM}"/><path d="M-64 6H-14V44Q-38 58-64 50Z" fill="${CS}"/>${[[-50, -30], [-30, -16], [-50, 2], [-28, 16], [-48, 32]].map(([x, y]) => `<path d="M${x - 6} ${y}L${x + 7} ${y - 4}L${x + 3} ${y}L${x + 7} ${y + 4}Z" fill="${h.coat}"/>`).join("")}<path d="M-64-56V56" stroke="${GOLD}" stroke-width="6"/>`,
    }[r];
    return `<g transform="translate(5 6)" opacity=".34" fill="#0b0810"><g transform="${place}">${hand.shape.map((d) => `<path d="${d}"/>`).join("")}</g></g><g transform="${place}">${hand.under}</g><g transform="translate(${ox} ${oy}) rotate(${oa}) scale(${ok})">${thing}</g><g transform="${place}">${hand.over}${cuff}</g>`;
  }
  // The type's own J wobbles at this weight, so this one is drawn.
  const JAY = "M-43-80H-15.500V-74.200H-21.500V-52C-21.500-42-28-37-38.500-37C-49-37-56-42-56-49.500C-56-54-53-57.200-48.900-57.200C-44.900-57.200-42-54.400-42-50.600C-42-47.300-43.600-46.200-43.600-44.300C-43.600-42.600-42.200-41.500-40.300-41.500C-37-41.500-36-44.500-36-50V-74.200H-43Z";
  const BACK = `<rect x="-55" y="-75" width="120" height="168" rx="7" fill="#0b0810" opacity=".36"/><rect x="-60" y="-84" width="120" height="168" rx="7" fill="${CR}"/><rect x="-53" y="-77" width="106" height="154" rx="3" fill="#7d1626"/><rect x="-46.500" y="-70.500" width="93" height="141" rx="2" fill="none" stroke="#d9694f" stroke-width="2"/><path d="M0-54L36 0L0 54L-36 0Z" fill="#5a0e1c"/><path d="M0-54L36 0L0 54L-36 0ZM0-38L25 0L0 38L-25 0Z" fill="#d9694f" fill-rule="evenodd"/><path d="M0-16L11 0L0 16L-11 0Z" fill="${CR}"/>`;
  const HELD = BACK.replace(/^<rect[^>]*>/, '<rect x="-57" y="-82" width="120" height="168" rx="7" fill="#0b0810" opacity=".5"/>');
  const SHADE = '<rect x="-60" y="-84" width="120" height="168" rx="7" fill="#0b0810"/>';

  /* ---------- moving ---------- */

  const ease = { io: (u) => u * u * (3 - 2 * u), in: (u) => u * u * u, out: (u) => 1 - (1 - u) ** 3, pull: (u) => u ** 1.9 };
  const turn = (r) => [Math.cos(r * RADS), Math.sin(r * RADS)];
  const near = (a, b) => b + ((((a - b + 180) % 360) + 360) % 360) - 180;       // the same angle, the short way round from b

  

  class HandsScene {
    constructor({ main, seats, trickArea, hud, plaque = null }) {
      Object.assign(this, { main, seats, trickArea, hud, plaque });
      this.players = [0, 1, 2, 3];
      this.teams = null;
      document.body.classList.add("classic", "hands");
      document.body.insertAdjacentHTML("beforeend", `<svg width="0" height="0" style="position:absolute" aria-hidden="true">${ClassicScene.DEFS}<defs>
        <pattern id="hands-pin" width="24" height="24" patternUnits="userSpaceOnUse"><rect width="24" height="3" fill="${R}"/></pattern>
        <pattern id="hands-hound" width="34" height="34" patternUnits="userSpaceOnUse" patternTransform="rotate(12)"><path d="M0 0H17V17H0ZM17 0L25.5 0L17 8.5ZM34 0V8.5L17 25.5V17ZM0 17L8.5 17L0 25.5ZM17 17V25.5L8.5 34H0Z" fill="${K}"/></pattern>
        <pattern id="hands-rib" width="18" height="18" patternUnits="userSpaceOnUse"><rect width="18" height="8" fill="${P}"/></pattern></defs></svg>`);
      const each = (tag, cls, inner = "") => [1, 3, 2].map((p) => `<${tag} class="${cls}" data-p="${p}">${inner}</${tag}>`).join("");
      main.insertAdjacentHTML("afterbegin", `
        <div class="scene room" aria-hidden="true"><svg class="full cloth"></svg><canvas class="full ground2" hidden></canvas><div class="flood" hidden><svg class="full wash"></svg><canvas class="full wash wash2" hidden></canvas></div>
          <svg class="limb led" viewBox="0 0 100 100"><path/></svg><svg class="limb aim" viewBox="-90 -96 180 162"><path d="M-46 24V-8H-86L0-92L86-8H46V24Q46 62 0 62Q-46 62-46 24Z"/></svg>
          <div class="props"></div><svg class="full">${each("g", "won")}</svg></div>
        <div class="scene below" aria-hidden="true">${each("div", "low", `<div class="shade">${pic("arm")}${pic("palm")}${print("palm2")}${pic("stub")}</div>${pic("under")}${print("under2")}${pic("pack")}`)}</div>
        <div class="scene above" aria-hidden="true">${each("div", "top", pic("sleeve") + pic("cigar") + pic("over") + print("over2") + pic("cuff"))}</div>
        <div class="scene held" aria-hidden="true">${each("div", "fan", pic("cast") + pic("back") + pic("cards") + pic("front"))}</div>
        <div class="pop" aria-hidden="true"></div>`);
      const q = (s) => main.querySelector(s);
      this.svgs = [...main.querySelectorAll("svg.full")];
      this.pop = q(".pop"); this.aim = q(".aim"); this.ground = q(".cloth"); this.wash = q(".wash"); this.wash2 = q(".wash2"); this.ground2 = q(".ground2"); this.flood = q(".flood"); this.led = q(".led"); this.props = q(".props");
      this.who = [null, 1, 2, 3].map((p) => {
        if (!p) return null;
        const at = (c) => q(`.${c}[data-p="${p}"]`), low = at("low"), top = at("top"), fan = at("fan"), el = {};
        for (const box of [low, top, fan]) for (const e of box.querySelectorAll(".limb, .shade")) el[e.classList[e.classList.length - 1]] = e;
        return { n: NAME[p], won: at("won"), low, top, fan, el, keys: [], flight: null, rk: null, mood: null, cards: 0, want: 0, stack: -1, pose: null, posed: 0, shown: null };
      });
      this.aimS = new Spring(0, 200, 17);
      this.ledS = new Spring(0, 170, 15);
      this.suit = null;          // the suit the table is dressed in
      this.lead = null;          // a suit led, whose card has not come down yet
      this.spill = null;         // the new colour, running out over the old one
      this.view = null; this.g = null; this.raf = 0; this.next = 0;
      this.live();               // habits, and things to touch: hands-life.js
    }

    get tempo() { return (window.arenaTable?.tempo || 1) * (this.g?.small ? 0.86 : 1); }      // less way to go on a phone

    /* ---------- the cloth takes the colour of the suit led ---------- */

    lay(el, suit) {
      const { w, h, S, cx, small } = this.g, C = suit === null ? BARE : CLOTH[suit], ey = S * 0.55, flat = el === this.wash ? this.wash2 : this.ground2;
      flat.hidden = !small; el.style.display = small ? "none" : "";
      if (small) {
        const x = flat.getContext("2d", { alpha: false }), z = 1.5;
        if (flat.width !== Math.round(w * z) || flat.height !== Math.round(h * z)) { flat.width = Math.round(w * z); flat.height = Math.round(h * z); }
        x.setTransform(z, 0, 0, z, 0, 0);
        x.fillStyle = C[0]; x.fillRect(0, 0, w + 1, h + 1);
        [[0.8, 0.75], [0.68, 0.625], [0.55, 0.5], [0.42, 0.375]].forEach(([a, b], i) => { x.fillStyle = C[i + 1]; x.beginPath(); x.ellipse(cx, ey, w * a, S * b, 0, 0, 7); x.fill(); });
        return;
      }
      const lamp = (a, b, f) => `<ellipse cx="${cx}" cy="${f1(ey)}" rx="${f1(w * a)}" ry="${f1(S * b)}" fill="${f}"/>`;
      el.innerHTML = `<rect width="100%" height="100%" fill="${C[0]}"/>` + lamp(small ? 0.8 : 0.5, 0.75, C[1]) + lamp(small ? 0.68 : 0.435, 0.625, C[2]) + lamp(small ? 0.55 : 0.355, 0.5, C[3]) + lamp(small ? 0.42 : 0.27, 0.375, C[4]);
    }

    // The dark outside colour. Set on the few things that wear it: set on the table, every card would be restyled.
    edge() {
      const C = (this.suit === null ? BARE : CLOTH[this.suit])[0];
      for (const el of [...this.seats, this.plaque]) el?.style.setProperty("--edge", C);
      this.main.style.backgroundColor = C;
    }

    dress(suit, from = null) {
      this.lead = null;
      clearTimeout(this.leadTimer);
      this.ledS.t = suit === null ? 0 : 1;
      if (suit !== null) {
        const mark = this.led.firstChild;
        mark.setAttribute("d", SUIT[suit]);
        mark.setAttribute("fill", CLOTH[suit][5]);
        if (suit !== this.suit || this.ledS.x < 0.5) this.ledS.x = 0.55;
      }
      if (suit !== this.suit) {
        if (this.spill) this.lay(this.ground, this.suit);      // the last one had not dried yet
        this.suit = suit;
        this.edge();
        if (!this.g) return;
        if (calm.matches || !this.view) { this.lay(this.ground, suit); this.spill = null; this.flood.hidden = true; }
        else {
          const { w, h, cx, cy } = this.g, x = from?.x ?? cx, y = from?.y ?? cy;
          this.lay(this.wash, suit);
          this.spill = { t: performance.now(), ms: 620 * (0.4 + 0.6 * this.tempo), x, y, R: Math.hypot(Math.max(x, w - x), Math.max(y, h - y)) + 2 };
          // a round window that grows, over a picture that stays put
          const { R } = this.spill;
          Object.assign(this.flood.style, { width: `${2 * R}px`, height: `${2 * R}px` });
          for (const el of [this.wash, this.wash2]) Object.assign(el.style, { left: `${R - x}px`, top: `${R - y}px`, width: `${w}px`, height: `${h}px`, transformOrigin: `${x}px ${y}px` });
          this.spread(0);
          this.flood.hidden = false;
        }
      }
      this.wake();
    }

    spread(u) {
      const { x, y, R } = this.spill, z = Math.max(0.02, u);
      this.flood.style.transform = `translate3d(${(x - R).toFixed(1)}px,${(y - R).toFixed(1)}px,0) scale(${z.toFixed(4)})`;
      this.wash.style.transform = this.wash2.style.transform = `scale(${(1 / z).toFixed(4)})`;
    }

    // CardTable: a card has come down on the table.
    down(c) {
      if (this.lead !== null) this.dress(this.lead, this.g?.cards.spots[c.seat]);
    }

    /* ---------- layout, in real pixels ---------- */

    geometry(twoRows = this.g?.asked) {
      const w = this.main.clientWidth, h = this.main.clientHeight, small = w < 640;
      const two = small && h >= 440 && !!twoRows;
      if (this.g && this.g.w === w && this.g.h === h && this.g.two === two) return this.g.cards;
      const north = this.players.includes(2), sides = this.players.includes(1);
      const cw = Math.round(small ? clamp(two ? Math.min(w * 0.235, h * 0.142) : Math.min(w * 0.205, h * 0.145), 50, 108) : clamp(Math.min(w * 0.086, h * 0.142), 58, 132));
      const ch = cw * 1.4, handW = Math.min(w - (small ? 10 : 24), cw * 8.7), side = (w - handW) / 2;
      const wide = side > 176, row = wide ? 0 : small ? 58 : 66, lift = two ? Math.round(ch * 0.5) : 0;
      const off = two ? Math.round(ch * 0.24) : 0;      // the front row runs off the bottom edge: the index is what you read, and the table gets the room
      const S = Math.round(h - ch - lift - (wide ? 50 : 34) - row + off), cx = w / 2;
      // one deck, one size: a card is as big on the table as in your hand, unless there is no room for it
      const head = north ? 0.62 : 0.12, foot = small ? 8 : 12;
      const tw = Math.min(cw, w / (small ? 4.5 : 7), (S - foot) / (1.4 * (2.08 + head))), th = tw * 1.4, k = tw / 120, gap = small ? 0.96 : 1.08;
      const top = th * head, room = S - top - foot, cy = top + room / 2 + (small ? Math.max(0, room - th * 2.08) * 0.16 : 0);
      const Y = (v) => (v * S) / 720, L = (x) => (small ? -10 : x * k), M = (x) => (small ? w + 10 : w - (1440 - x) * k), N = (x) => cx + (x - 720) * k;
      const kh = small ? k * 0.6 : k;      // what the others hold: on a phone, tucked into the edges
      const g = this.g = { w, h, two, asked: twoRows, small, wide, S, cx, cy, k, kh };
      const keep = (fx, fy, dx, dy, r, ex, ey, flip, sd) => ({ x: fx + dx * kh, y: fy + dy * kh, r, elbow: [fx + ex * kh, fy + ey * kh], flip, side: sd });
      const fy = Y(small ? 196 : 252), nx = N(small ? 720 : 884), ny = (small ? 14 : 62) * k;
      g.seat = [null,
        { elbow: [-560 * k, Y(790)], home: small ? [-96 * k, Y(656), -16] : [236 * k, Y(600), -8], behind: [-70 * k, Y(350)], pile: [226 * k, Y(446), 84], fan: [L(104), fy, 4], keep: keep(L(104), fy, -42, -112, 52, -524, -592, -1, -1) },
        { elbow: [N(330), -620 * k], home: [N(560), (small ? -330 : 58) * k, 74], behind: [N(760), -120 * k], pile: [N(402), 80 * k, -5], fan: [nx, ny, 92], keep: keep(nx, ny, 126, -52, 143, 536, -536, -1, 1) },
        { elbow: [w + 570 * k, Y(790)], home: small ? [w + 88 * k, Y(656), 196] : [w - 228 * k, Y(600), 188], behind: [w + 60 * k, Y(350)], pile: [w - 226 * k, Y(446), -84], fan: [M(1336), fy, 176], keep: keep(M(1336), fy, 40, -102, 128, 524, -592, 1, -1) }];
      const spots = [{ x: cx, y: cy + th * 0.52, r: -2 }, { x: cx - tw * gap, y: cy, r: -8 }, { x: cx, y: cy - th * 0.52, r: 3 }, { x: cx + tw * gap, y: cy, r: 7 }];
      if (!north) { spots[1].y -= th * 0.2; spots[3].y -= th * 0.2; }
      const nest = [{ x: wide ? side * 0.45 : 46, y: wide ? h - ch * 0.6 : S + 36 }, ...[1, 2, 3].map((p) => ({ x: g.seat[p].fan[0] + (p === 1 ? 60 : p === 3 ? -60 : 0) * k, y: g.seat[p].fan[1] + (p === 2 ? 60 * k : 0) }))];
      g.cards = { cw, small, lift, spots, nest, trickS: tw / cw, hand: { x: side, y: S + row + (wide ? 26 : 12) - 34, w: handW, cx }, trick: { cx, cy } };

      const px = (v) => `${Math.round(v)}px`, m = this.main;
      const put = (el, css) => Object.assign(el.style, { left: "", right: "", top: "", bottom: "", width: "", height: "", ...css });
      m.dataset.size = wide ? "wide" : small ? "small" : "mid";
      const score = small ? 29 : clamp(78 * k, 44, 96), mine = clamp((h - S) * 0.42, 44, 92);
      for (const [name, v] of [["--cx", cx], ["--cy", cy], ["--table-w", small ? w * (sides ? 0.56 : 0.82) : w * 0.42], ["--score", score], ["--mine", mine], ["--ask", S - 44], ["--pop", Math.min(tw * (small ? 1.05 : 2.1), room * 0.62)]]) m.style.setProperty(name, px(v));
      const edge = Math.max(50, 66 * k), low = Math.min(fy + 186 * kh, S - 58), beside = small ? Math.min(132 * kh + 44, w / 2 - 40) : Math.min(400 * k, w / 2 - 60);
      this.edge();
      put(this.seats[1], small ? { left: "12px", top: px(low) } : { left: px(edge), top: px(Y(446) - score * 0.8) });
      put(this.seats[3], small ? { right: "12px", top: px(low) } : { right: px(edge), top: px(Y(446) - score * 0.8) });
      put(this.seats[2], { left: px(cx + beside), top: small ? "8px" : "12px" });
      if (this.plaque) put(this.plaque, { left: px(north ? cx - (small ? beside : 425 * k) : cx), top: small ? "8px" : "12px" });
      put(this.seats[0], wide ? { left: "30px", top: px(h - mine - 58) } : { left: px(small ? 12 : 24), top: px(S + 14) });
      put(this.hud, wide ? { left: px(w / 2 + handW / 2 + 20), bottom: "18px", width: px(side - 34) } : { right: px(small ? 12 : 24), top: px(S + (small ? 6 : 14)), width: px(small ? w - 128 : w * 0.55) });
      put(this.trickArea, { left: px(spots[0].x - tw / 2), top: px(spots[0].y - th / 2), width: px(tw), height: px(th) });

      for (const s of this.svgs) s.setAttribute("viewBox", `0 0 ${w} ${h}`);
      this.spill = null;
      this.flood.hidden = true;
      this.lay(this.ground, this.suit);
      this.setThings(small ? [] : [["glass", GLASS, 1, 338 * k, Y(268), 0], ["tray", null, 1, 412 * k, Y(392), 0], ["lipstick", LIPSTICK, 3, w - 330 * k, Y(286), -24],
        ...(north ? [["specs", SPECS, 2, N(684), 92 * k, -6]] : []), ...(side > 410 * k ? [["watch", WATCH, 0, 350 * k, Y(702), 0]] : [])]);
      g.mark = Math.min(w * (small ? 0.0026 : 0.0019), S * 0.0034);
      for (const p of [1, 2, 3]) {        // a new shape of table: everybody back to their places
        const a = this.who[p];
        a.keys = [this.at(p, 0, ...g.seat[p].home, 0, "rest")];
        a.flight = a.rk = null; a.stack = -1; a.pose = null; a.shown = null;
      }
      for (const [el, q] of [[this.led, g.mark * 125], [this.aim, 0]]) if (q) el.style.width = el.style.height = px(q);
      this.aim.style.width = px(180 * g.mark); this.aim.style.height = px(162 * g.mark);
      this.paint(performance.now());
      this.wake();
      return g.cards;
    }

    /* ---------- where a hand is ---------- */

    at(p, t, x, y, r, lift, pose, e = "io") { if (p === 1 && pose === "rest") pose = "smoke"; return { t, x, y, r, lift, pose: typeof pose === "string" ? Rig.POSES[NAME[p]][pose] : pose, e }; }

    // where the wrist goes so that the grip lands on X,Y
    // how far from the wrist a card is held; on a phone West and East, half out of the picture, hold it deeper
    hold(p) { return BUILD[NAME[p]].hold - (this.g.small ? [0, 52, 0, 62][p] : 0); }

    reach(p, X, Y, r, d = this.hold(p)) { const [a, b] = turn(r), q = d * BUILD[NAME[p]].z * this.g.k; return [X - a * q, Y - b * q, r]; }

    grip(p, h, d = this.hold(p)) { const [a, b] = turn(h.r), q = d * BUILD[NAME[p]].z * this.g.k * (1 + h.lift * 0.05); return [h.x + a * q, h.y + b * q]; }

    face(p, X, Y) { const { elbow: [ex, ey], home } = this.g.seat[p]; return near(Math.atan2(Y - ey, X - ex) / RADS, home[2]); }

    sample(p, t) {
      const { keys } = this.who[p];
      let i = keys.length - 1;
      while (i > 0 && keys[i].t > t) i--;
      const a = keys[i], b = keys[i + 1];
      if (!b) return a;
      const e = ease[b.e](clamp((t - a.t) / (b.t - a.t || 1), 0, 1)), m = (q) => a[q] + (b[q] - a[q]) * e;
      return { x: m("x"), y: m("y"), r: m("r"), lift: m("lift"), pose: Rig.blend(a.pose, b.pose, e) };
    }

    // Start something new from wherever the hand is. A trick being raked in is finished first, out of sight.
    begin(p, now, after = 0) {
      const a = this.who[p], t = Math.max(now, after, a.rk && now < a.rk.off ? a.rk.off : 0), h = this.sample(p, t);
      if (a.rk) a.rk.end = Math.min(a.rk.end, t);
      this.letGo(p, t);
      a.keys = [...a.keys.filter((q) => q.t < t && q.t > now - 3000), { ...h, t, e: "io" }];
      return t;
    }

    script(p, T0) {
      const a = this.who[p], z = 1000 * this.tempo;
      return (t, spot, lift, pose, e) => a.keys.push(this.at(p, T0 + t * z, ...spot, lift, pose, e));
    }

    /* ---------- playing a card ---------- */

    play(p, c, now) {
      const a = this.who[p], { k, seat, small } = this.g, s = seat[p], z = 1000 * this.tempo, T = this.begin(p, now, this.next), key = this.script(p, T);
      this.next = T + 0.3 * z;       // one after another, however fast the cards are called
      const { x: X, y: Y, r: rot } = c.t, r = this.face(p, X, Y), back = this.reach(p, ...s.behind, this.face(p, ...s.behind)), on = (dx = 0, dy = 0, q = r) => this.reach(p, X + dx * k, Y + dy * k, q);
      const f = { id: c.id, X, Y, size: c.t.s, pick: 0.22, start: { 1: -26, 2: -20, 3: 24 }[p], rot, set: 0 };
      key(0.2, back, 0.35, "carry"); key(0.25, back, 0.35, "carry");
      if (small && p !== 2) {        // on a phone: in with the card, and out again, without a stop to see
        key(0.57, on(), 0, "carry"); key(0.61, on(), 0, "play"); key(1.16, s.home, 0, "rest");
        f.free = f.land = 0.57; f.start *= 0.7;
      } else if (p === 1) {          // up high, and down hard
        key(0.47, on(-150, 22, r - 6), 1, "carry", "out"); key(0.56, on(), 0, "carry", "in"); key(0.61, on(), 0, "play", "out"); key(0.67, on(), 0, "play");
        const [u, v] = turn(r); key(0.84, on(-u * 96, -v * 96), 0.35, "rest", "out"); key(1.16, s.home, 0, "rest");
        f.free = f.land = 0.56; f.slam = true;
      } else if (p === 2) {          // never leaves the cloth; stops, then sets it straight
        key(0.6, on(-2, -6, r + 2), 0, "carry"); key(0.65, on(-2, -6, r + 2), 0, "carry"); key(0.76, on(), 0, "play", "out"); key(1.14, s.home, 0, "rest");
        f.free = f.land = 0.75; f.set = -8;
      } else {                       // stops short and lets it slide the rest of the way
        key(0.46, on(190, 46, r + 12), 0.5, "carry", "out"); key(0.56, on(112, 20, r - 9), 0.3, "play", "in"); key(0.72, on(122, 24, r - 12), 0.35, "play", "out"); key(1.12, s.home, 0, "rest");
        f.free = 0.55; f.land = 0.8;
      }
      for (const q of ["pick", "free", "land"]) f[q] = T + f[q] * z;
      f.last = 120 * this.tempo;
      this.wake();
      return (a.flight = f);
    }

    // A card on its way from a hand to the table; null once it is down.
    flown(p, f, c, now) {
      if (now < f.pick) return { x: c.x, y: c.y, r: 0, s: 0.1, lift: 0 };
      if (now < f.free) {
        const h = this.sample(p, now), [x, y] = this.grip(p, h), go = ease.io((now - f.pick) / (f.free - f.pick)), set = f.set * (1 - ease.io(clamp((now - f.free + f.last) / f.last, 0, 1)));
        return { x, y, r: f.rot + f.start * (1 - go) + set, s: f.size, lift: h.lift, z: 56 };
      }
      if (f.slam) { f.slam = false; this.jolt(); }
      if (now < f.land) {
        const v = ease.out((now - f.free) / (f.land - f.free)), [x, y] = this.grip(p, this.sample(p, f.free));
        return { x: x + (f.X - x) * v, y: y + (f.Y - y) * v, r: f.rot, s: f.size, lift: 0.4 * (1 - v), z: 56 };
      }
      return null;
    }

    // The table asks: is somebody holding this card? Then it is wherever their fingers are.
    carry(c, now) {
      const a = this.who[c.seat];
      if (!a || !this.g || !this.players.includes(c.seat)) return null;
      const p = c.seat;
      if (c.zone === "trick") {
        return c.landing ? this.flown(p, a.flight?.id === c.id ? a.flight : this.play(p, c, now), c, now) : null;
      }
      const g = c.zone === "pile" && a.rk, q = g && g.cards.get(c);
      if (!q) return null;
      if (now >= g.off) { g.cards.delete(c); return { x: c.t.x, y: c.t.y, r: 0, s: 0.1, lift: 0 }; }
      if (now < g.press) return (q.f && this.flown(q.p, q.f, c, now)) || { ...q, lift: 0 };
      const { cx, cy, k } = this.g, [hx, hy] = this.grip(p, this.sample(p, now), g.d), tip = (hx - cx) * g.ax + (hy - cy) * g.ay;
      const moved = Math.max(0, q.along - tip - q.i * 5 * k), e = ease.io(Math.min(1, moved / (170 * k))), S = q.along - moved, L = q.off * (1 - e) + (q.i - 1.5) * 5 * k * e;
      return { x: cx + S * g.ax - L * g.ay, y: cy + S * g.ay + L * g.ax, r: q.r + (q.i * 7 - 10) * e, s: q.s, lift: 0, z: q.z };
    }

    /* Fingertips past the farthest card, press, and pull straight back along the arm: each card starts to move
       only when the fingers get to it. The trick leaves the light and comes back as a squared packet. */
    rake(cards, p, now) {
      const a = this.who[p];
      if (!a || !this.g || !this.players.includes(p) || calm.matches) return;
      const { cx, cy, k, seat, small } = this.g, s = seat[p], z = 1000 * this.tempo;
      const late = (c) => { const q = [1, 2, 3].find((n) => this.who[n].flight?.id === c.id && now < this.who[n].flight.land); return q ? { p: q, f: this.who[q].flight } : null; };
      const down = Math.max(0, ...cards.map((c) => (late(c)?.f.land || 0) + 0.25 * z)), T = this.begin(p, now, down), key = this.script(p, T);
      const r = this.face(p, cx, cy), [ax, ay] = turn(r), d = BUILD[a.n].hold - 34, pull = (q) => this.reach(p, cx + ax * q, cy + ay * q, r, d);
      const list = new Map(cards.map((c, i) => {
        const l = late(c), [x, y, rot, size] = l ? [l.f.X, l.f.Y, l.f.rot, l.f.size] : [c.x, c.y, c.r, c.s];
        return [c, { ...l, x, y, r: rot, s: size, z: 40 + i, i, along: (x - cx) * ax + (y - cy) * ay, off: -(x - cx) * ay + (y - cy) * ax }];
      }));
      const far = Math.max(...[...list.values()].map((q) => q.along)), gone = -(p === 2 ? (cy + 150 * k) / ay : (cx + 150 * k) / Math.abs(ax));
      a.rk = { cards: list, ax, ay, d, press: T + 0.32 * z, off: T + 0.74 * z, back: T + 0.82 * z, end: T + 1.09 * z };
      key(0.26, pull(far), 0.5, "good"); key(0.32, pull(far), 0, "rake", "in"); key(0.74, pull(gone), 0, "rake", "pull");
      let t = 0.82;
      if (small) { a.rk.end = a.rk.off; key(t, s.home, 0, "rest"); }
      else {
        const [px, py] = s.pile, pr = this.face(p, px, py), put = this.reach(p, px, py, pr);
        key(t, this.reach(p, ...s.behind, this.face(p, ...s.behind)), 0.2, "carry"); key(1.07, put, 0, "carry", "out"); key(1.14, put, 0, "play", "out"); key(t = 1.42, s.home, 0, "rest");
      }
      this.show(p, key, t);
      this.wake();
    }

    show(p, key, t) {
      const a = this.who[p], { home } = this.g.seat[p];
      if (!a.mood) return;
      if (a.mood === "bad") this.sulk(p, key, t);
      else { key(t + 0.12, home, 0, a.mood, "out"); key(t + 0.65, home, 0, a.mood); key(t + 0.9, home, 0, "rest"); }
      a.mood = null;
    }

    /* Somebody is about to shoot the moon (moments.js draws the gun). Their hand slips off the table to fetch it;
       the others see it, throw up their fingers, and are gone. With nobody shooting: everyone back to their places. */
    panic(from, { gun = 1000, rate = 1, back = 2500, each = null } = {}) {
      if (!this.g || calm.matches) return;
      const now = performance.now(), { k, small } = this.g;
      for (const p of this.players.filter(Boolean)) {
        const { home, elbow } = this.g.seat[p], T = this.begin(p, now), d = Math.hypot(elbow[0] - home[0], elbow[1] - home[1]) || 1, u = [(elbow[0] - home[0]) / d, (elbow[1] - home[1]) / d], gone = Math.min(620, (d / k) * (small ? 0.6 : 0.76)), from0 = this.sample(p, T);      // never past the elbow
        const key = (ms, q, lift, pose, e, r = 0) => this.who[p].keys.push(this.at(p, T + ms / rate, home[0] + u[0] * q * k, home[1] + u[1] * q * k, home[2] + r, lift, pose, e));
        if (from === null) { this.who[p].keys = [from0]; key(180 + p * 60, gone * 0.5, 0.2, "rest"); key(470 + p * 60, 0, 0, "rest", "out"); continue; }
        if (p === from) {      // it lies still, and then it slides away
          key(170, 0, 0, "rest"); key(900, gone, 0, "rest"); key(back + 200, gone, 0, "rest"); key(back + 620, 0, 0, "rest");
          continue;
        }
        const t0 = each ? each[p] : gun + p * 34, far = small ? 14 : 34;
        key(t0, 0, 0, "rest"); key(t0 + 260, far, 1, "good");
        key(t0 + 1150, gone, 0.6, "good", "io"); key(back + 200, gone, 0, "rest"); key(back + 520, 0, 0, "rest");
      }
      this.wake();
    }

    // ms until every hand has finished what it is doing
    still() { this.hush(); return this.g ? Math.max(0, ...this.players.filter(Boolean).map((p) => this.who[p].keys.at(-1).t - performance.now())) : 0; }

    /* ---------- what the game says ---------- */

    update(view) {
      const first = !this.view;
      this.view = view;
      const teams = view.teams && Object.values(view.teams).some(Boolean) ? view.teams : null;
      if ((view.players && view.players.join() !== this.players.join()) || Boolean(teams) !== Boolean(this.teams)) {
        this.players = [...(view.players || this.players)];
        this.teams = teams;
        this.g = null;
        this.main.classList.toggle("no-north", !this.players.includes(2));
      }
      for (let p = 0; p < 4; p++) this.seats[p].classList.toggle("turn", view.turn === p);
      for (const p of [1, 2, 3]) {
        const a = this.who[p];
        a.want = this.players.includes(p) ? view.handSizes[p] || 0 : 0;
        if (first || calm.matches) a.cards = a.want;
      }
      this.aimS.t = view.passing && view.passTo ? 1 : 0;
      if (view.passTo) this.aimAt = view.passTo;
      // a new suit waits for its card to land; the mark leaves with the trick, the colour stays until the next lead
      const led = view.trick.length ? view.trick[0].card.suit : null, held = view.handSizes.reduce((a, b) => a + (b || 0), 0);
      if (led === null) {
        this.lead = null;
        clearTimeout(this.leadTimer);
        if (view.passing || held > (this.dealt ?? 0)) { if (this.suit !== null) this.dress(null); } else this.ledS.t = 0;
      } else if (first) this.dress(led);
      else if ((led !== this.suit || !this.ledS.t) && led !== this.lead) {
        this.lead = led;
        clearTimeout(this.leadTimer);
        this.leadTimer = setTimeout(() => { if (this.lead !== null) this.dress(this.lead); }, 2000);      // nothing ever lands in a hidden page
      }
      this.dealt = held;
      this.main.classList.toggle("my-turn", view.turn === 0);
      this.wake();
    }

    took(seat, pts = 0, { good = false, text = `+${pts}` } = {}) {
      const a = this.who[seat];
      if (a && pts && !calm.matches) {
        a.mood = good ? "good" : "bad";
        setTimeout(() => {           // the last trick of a hand is not always raked in
          if (a.mood && this.g) { const T = this.begin(seat, performance.now()); this.show(seat, this.script(seat, T), 0); this.wake(); }
        }, 60);
      }
      if (!pts) return;
      this.pop.textContent = text;
      this.pop.classList.toggle("good", good);
      this.pop.classList.remove("go");
      void this.pop.offsetWidth;
      this.pop.classList.add("go");
    }

    /* ---------- drawing ---------- */

    wake() {
      if (calm.matches) {
        this.aimS.x = this.aimS.t; this.ledS.x = this.ledS.t;
        if (this.g) for (const p of [1, 2, 3]) { const a = this.who[p]; a.keys = [this.at(p, 0, ...this.g.seat[p].home, 0, "rest")]; a.cards = a.want; a.rk = null; }
        return this.paint(performance.now());
      }
      if (this.raf || !this.main.isConnected) return;
      let last = 0;
      const tick = (now) => {
        const dt = Math.min(0.1, (now - (last || now)) / 1000);
        last = now;
        let live = false;
        for (let i = 0, n = Math.max(1, Math.ceil(dt * 120)); i < n; i++) { const a = this.aimS.step(dt / n || 1 / 120), b = this.ledS.step(dt / n || 1 / 120); live = a || b; }
        for (const p of [1, 2, 3]) {
          const a = this.who[p], gap = a.want - a.cards;
          if (gap) { a.cards = gap > 0 ? Math.min(a.want, a.cards + dt * 15) : Math.max(a.want, a.cards - dt * 4); live = true; }
        }
        live = this.paint(now) || live;
        this.raf = live && this.ground.isConnected ? requestAnimationFrame(tick) : 0;
      };
      this.raf = requestAnimationFrame(tick);
    }

    // Waiting for their turn hands lie still; on it, each fidgets in their own way.
    fidget(p, pose, s) {
      pose = { f: pose.f.map((q) => [...q]), t: pose.t };
      if (p === 1) pose.f.forEach((q, i) => { if (i < 2) return; const w = Math.max(0, Math.sin(s * 9 + i * 0.95)) * (Math.sin(s * 1.5) > -0.2 ? 1 : 0); q[1] -= w * 24; q[2] -= w * 16; });
      if (p === 2) { const w = Math.max(0, Math.sin(s * 5)) ** 6; pose.f[0][1] -= w * 24; pose.f[0][2] -= w * 14; }
      if (p === 3) pose.f.forEach((q, i) => { const w = Math.sin(s * 2.1 - i * 0.7); q[1] -= w * 7; q[0] += w * (i - 1) * 1.2; });
      return pose;
    }

    // Sizes and the parts that never change: sleeve, cuff, the hand behind the held cards.
    measureArm(p, coat) {
      const { g } = this, a = this.who[p], { el } = a, s = g.seat[p], { k, kh } = g, b = BUILD[a.n];
      const q = a.q = b.z * k, reach = Math.min(2900, (Math.hypot(g.w, g.h) * 0.8) / q), v = Rig.sleeve(a.n, ...coat, b.side);
      a.long = [-reach, -100, reach - 55, 200];
      for (const e of [el.sleeve, el.arm]) fit(e, a.long, q);
      for (const e of [el.palm, el.under, el.over]) fit(e, BOX.hand, q);
      fit(el.cuff, BOX.cuff, q);
      el.sleeve.innerHTML = v.svg; el.cuff.innerHTML = v.cuff; el.arm.innerHTML = `<path d="${v.shape}"/>`;
      if (p === 1) this.light(el, q);
      fit(el.pack, BOX.pack, k);
      el.pack.innerHTML = [0, 1, 2].map((i) => `<g transform="translate(${i * 3} ${-i * 3}) rotate(${i * 2})">${BACK}</g>`).join("");
      el.pack.style.display = "none";
      a.pose = null; a.count = -1; a.where = "";
      this.printed(a, null);
      if (g.small && !calm.matches) Poses.get(a.n, b.side, q).then((set) => {
        if (this.g !== g || !this.ground.isConnected) return;
        this.printed(a, set);
        this.wake();
      }).catch(() => {});       // then they simply go on being drawn live

      const [x, y] = s.fan, R = 230 * kh, x0 = p === 1 ? 0 : x - R, x1 = p === 3 ? g.w : x + R * (p === 2 ? 1.6 : 1), box = [x0, 0, x1 - x0, y + R];
      for (const e of [el.back, el.front]) { fit(e, box, 1); shift(e, 0, 0, 0, 1, 1, box, 1); }
      for (const e of [el.cards, el.cast]) fit(e, BOX.fan, kh);
      a.gripped = null;
    }

    // Live drawings, or the set painted beforehand.
    printed(a, set) {
      a.set = set; a.frame = null; a.where = ""; a.pose = null;
      for (const part of ["palm", "under", "over"]) {
        const flat = a.el[`${part}2`];
        a.el[part].style.display = set ? "none" : "";
        flat.hidden = !set;
        if (set) { const one = set.list[0][part]; flat.width = one.width; flat.height = one.height; fit(flat, Poses.box[part], a.q); }
      }
    }

    // The same waiting, for painted hands: the whole hand moves, and never needs painting.
    wait(p, h, t) {
      const { k } = this.g, tap = p === 1 ? Math.max(0, Math.sin(t * 9)) * (Math.sin(t * 1.5) > -0.2 ? 1 : 0) : p === 2 ? Math.max(0, Math.sin(t * 5)) ** 4 : (1 + Math.sin(t * 2.1)) / 2;
      const [a, b] = turn(h.r), reach = tap * (p === 3 ? 9 : 4) * k;
      return { x: h.x + a * reach, y: h.y + b * reach, r: h.r + (p === 3 ? Math.sin(t * 2.1 - 0.7) * 2.2 : -tap * 1.8), lift: h.lift + tap * 0.14 };
    }

    paint(now) {
      const { g } = this;
      if (!g) return false;
      const { k, kh } = g;
      let live = false;
      const place = (x, y, r, s) => `<g transform="translate(${f1(x)} ${f1(y)}) rotate(${f1(r)}) scale(${k.toFixed(4)})">${s}</g>`;
      for (const p of [1, 2, 3]) {
        const a = this.who[p], s = g.seat[p], { el } = a, here = this.players.includes(p), look = here ? (this.teams ? "pair" : "own") : "none";
        if (a.shown !== look) {
          a.shown = look;
          for (const q of [a.low, a.top, a.fan]) q.style.display = here ? "" : "none";
          if (here) this.measureArm(p, (this.teams ? PAIRS : COAT)[a.n]); else a.won.innerHTML = "";
        }
        if (!here) continue;
        const b = BUILD[a.n], busy = a.keys[a.keys.length - 1].t > now, mine = !busy && !calm.matches && (this.view?.turn === p || a.drum > now);
        live = live || busy || mine;
        if (a.up && !busy) this.lower(p);

        // the tricks they have won
        if (a.rk && now >= a.rk.end) a.rk = null;
        const won = g.small ? 0 : (window.arenaTable?.won?.[p] || 0) - (a.rk ? 1 : 0);
        if (won !== a.stack) { a.stack = won; a.won.innerHTML = [...Array(clamp(won, 0, 4))].map((_, i) => place(s.pile[0] + i * 4 * k, s.pile[1] - i * 4 * k, s.pile[2] + (i % 2 ? 5 : -4), BACK)).join(""); }

        // the hand that plays: the fingers a few times a second, the arm on every frame
        let h = this.sample(p, now);
        if (a.set) {
          if (mine) h = { ...h, ...this.wait(p, h, now / 1000) };
          let best = a.frame, off = best ? gapOf(h.pose, best.pose) - 0.5 : 999;
          if (off > 0) for (const f of a.set.list) { const d = gapOf(h.pose, f.pose); if (d < off) { off = d; best = f; } }
          if (best !== a.frame) {
            a.frame = best;
            for (const part of ["palm", "under", "over"]) { const flat = el[`${part}2`], x = flat.getContext("2d"); x.clearRect(0, 0, flat.width, flat.height); x.drawImage(best[part], 0, 0); }
          }
        } else {
          const pose = mine ? this.fidget(p, h.pose, now / 1000) : h.pose, off = a.pose ? gapOf(pose, a.pose) : 99;
          if (off > (busy || mine ? 1.5 : 0.05) && (now - a.posed >= (g.small ? (mine ? 90 : 50) : 16) || !(busy || mine) || !a.pose)) {
            a.pose = pose; a.posed = now; if (p === 1) a.where = "";      // the cigar sits between the fingers
            const d = Rig.hand(a.n, pose, SKIN[a.n], b.side, `hs${p}`);
            el.palm.innerHTML = d.shape.map((q) => `<path d="${q}"/>`).join(""); el.under.innerHTML = d.under; el.over.innerHTML = d.over;
          }
        }
        const where = `${f1(h.x * 10)} ${f1(h.y * 10)} ${h.r.toFixed(2)} ${h.lift.toFixed(3)}`;
        if (where !== a.where || a.at !== g) {
          a.where = where; a.at = g;
          const arm = near(Math.atan2(h.y - s.elbow[1], h.x - s.elbow[0]) / RADS, h.r), m = 1 + h.lift * 0.05, f = m * b.flip, q = a.q, dx = (10 + h.lift * 26) * k, dy = (15 + h.lift * 46) * k;
          const flat = a.set ? "2" : "", put = (part, X, Y) => shift(el[part + flat], X, Y, h.r, m, f, a.set ? Poses.box[part] : BOX.hand, q);
          shift(el.arm, h.x + dx, h.y + dy, arm, m, f, a.long, q); put("palm", h.x + dx, h.y + dy);
          put("under", h.x, h.y); put("over", h.x, h.y);
          if (p === 1) this.smoker(a, h, a.set ? a.frame.pose : a.pose, m, dx, dy);
          shift(el.sleeve, h.x, h.y, arm, m, f, a.long, q); shift(el.cuff, h.x, h.y, arm, m, f, BOX.cuff, q);
          const dim = (0.42 - h.lift * 0.1).toFixed(2);
          if (dim !== a.dim) { a.dim = dim; el.arm.style.opacity = el.palm.style.opacity = el.palm2.style.opacity = el.stub.style.opacity = dim; }
        }
        const pack = Boolean(a.rk && now >= a.rk.back && now < a.rk.end);
        if (pack) { const [x, y] = this.grip(p, h); shift(el.pack, x, y, s.pile[2] + h.r - this.face(p, s.pile[0], s.pile[1]), 1, 1, BOX.pack, k); }
        if (pack !== a.packed) { a.packed = pack; el.pack.style.display = pack ? "" : "none"; }

        // the cards they hold: leaning, so from above foreshortened, with the shadow well clear
        const [x, y, axis] = s.fan, count = a.cards === a.want ? a.cards : g.small ? (a.want > a.cards ? Math.floor(a.cards / 4) * 4 : a.want) : Math.round(a.cards * 5) / 5, n = Math.ceil(count - 0.001);
        if (count !== a.count) {
          a.count = count;
          const step = Math.min(13, 82 / Math.max(1, count - 1));
          const set = (inner) => `<g transform="rotate(${axis}) scale(.7 1)">${[...Array(n)].map((_, i) => `<g transform="rotate(${((i - (n - 1) / 2) * (n > 1 ? Math.max(0, count - 1) / (n - 1) : 0) * step).toFixed(2)}) translate(92 0) rotate(90)">${inner}</g>`).join("")}</g>`;
          el.cast.innerHTML = set(SHADE); el.cards.innerHTML = set(HELD);
        }
        if (a.gripped !== n > 0) {
          a.gripped = n > 0;
          const u = s.keep, P0 = Rig.POSES[a.n];
          [el.back.innerHTML, el.front.innerHTML] = draw(`hk${p}`, a.n, (this.teams ? PAIRS : COAT)[a.n], { ...u, k: kh, arm: near(Math.atan2(u.y - u.elbow[1], u.x - u.elbow[0]) / RADS, u.r), pose: n ? Rig.blend(P0.wrap, P0.hold, 0.08) : P0.rest });
          a.sway = null;
        }
        const sway = mine ? Math.sin(now / 900) * 1.4 : 0;
        if (sway !== a.sway) { a.sway = sway; shift(el.cards, x, y, sway, 1, 1, BOX.fan, kh); shift(el.cast, x + 26 * kh, y + 44 * kh, sway, 1, 1, BOX.fan, kh); }
      }
      if (this.spill) {
        const u = (now - this.spill.t) / this.spill.ms;
        if (u >= 1) { this.lay(this.ground, this.suit); this.flood.hidden = true; this.spill = null; }
        else { this.spread(ease.io(clamp(u, 0, 1))); live = true; }
      }
      live = this.moveThings(now) || live;
      const q = Math.max(0, this.ledS.x), A = Math.max(0, this.aimS.x);
      if (q !== this.ledAt || this.markAt !== g) { this.ledAt = q; shift(this.led, g.cx, g.cy, (1 - q) * -24, q, q, [-50, -50], g.mark * 1.25); }
      if (A !== this.aimed || this.markAt !== g || this.aimAt !== this.aimedAt) { this.aimed = A; this.aimedAt = this.aimAt; shift(this.aim, g.cx, g.cy - (g.small ? 26 : 0), { 1: -90, 2: 0, 3: 90 }[this.aimAt] ?? 0, A, A, [-90, -96], g.mark); }
      this.markAt = g;
      return live;
    }

    /* ---------- cards and names ---------- */

    static animal(p) { return ["You", "West", "North", "East"][p]; }

    // For the windows: everybody is their hand; you are the one with the cards.
    static cameo(p) {
      const n = NAME[p], id = `hc${++ids}`;
      const art = n ? `<g transform="translate(2 6)">${draw(id, n, COAT[n], { x: 0, y: 62, r: -90, k: p === 2 ? 0.52 : 0.6, flip: p === 3 ? -1 : 1, side: 1, pose: Rig.POSES[n].rest }).join("")}</g>`
        : `<g transform="translate(0 34)">${[-24, 0, 24].map((r, i) => `<g transform="rotate(${r}) translate(0 -46) scale(.5)"><rect x="-55" y="-75" width="120" height="168" rx="9" fill="#0b0810" opacity=".36"/><rect x="-60" y="-84" width="120" height="168" rx="9" fill="${CREAM}"/>${pip([0, 3, 2][i], 0, 0, 0.7, CLOTH[[0, 3, 2][i]][3])}</g>`).join("")}</g>`;
      return `<div class="portrait" data-p="${p}" aria-hidden="true"><svg viewBox="-100 -100 200 200"><circle class="ground" r="98"/><g class="sitter">${art}</g></svg></div>`;
    }

    // A whole arm, for the builder's table. The wrist is at 0,0 and it reaches toward `turn`; with `card` it offers one face down.
    static arm(p, { turn = 0, arm = turn, size = 1, teams = false, card = false, pose = card ? "carry" : "rest" } = {}) {
      const n = NAME[p], [under, over] = draw(`ha${++ids}`, n, (teams ? PAIRS : COAT)[n], { x: 0, y: 0, r: turn, arm, k: size, flip: BUILD[n].flip, side: BUILD[n].side, pose: Rig.POSES[n][pose] });
      const z = size * 1.15, back = card ? `<g transform="rotate(${turn}) scale(${z}) translate(${n === "north" ? 150 : 140} 0) rotate(82) scale(.84)"><rect x="-50" y="-66" width="116" height="162" rx="8" fill="${K}" opacity=".4"/><rect x="-58" y="-81" width="116" height="162" rx="8" fill="${CREAM}"/><rect x="-50" y="-73" width="100" height="146" rx="4" fill="${DR}"/><path d="M0-52L34 0L0 52L-34 0Z" fill="none" stroke="${CREAM}" stroke-width="6"/><path d="M0-24L16 0L0 24L-16 0Z" fill="${O}"/></g>` : "";
      return `<svg class="b-arm" data-p="${p}" width="1" height="1" aria-hidden="true">${under}${back}${over}</svg>`;
    }

    // The same arm in two pieces, for something to go between: [behind, in front]. And how far from the wrist it is held.
    static limbs(p, { turn = 0, arm = turn, size = 1, pose = "rest", fist = false } = {}) {
      const n = NAME[p];
      return draw(`ha${++ids}`, n, COAT[n], { x: 0, y: 0, r: turn, arm, k: size, flip: BUILD[n].flip, side: BUILD[n].side, pose: fist ? POSE.J : Rig.POSES[n][pose] });
    }
    static scale(p) { return BUILD[NAME[p]].z; }
    static hold(p) { return BUILD[NAME[p]].hold * BUILD[NAME[p]].z; }

    // A page that knows its rules sends card.tag; without one these are Hearts cards.
    card(card) {
      const s = card.suit, r = card.rank_symbol, ten = r === "10";
      const tag = "tag" in card ? card.tag : s === 3 ? { text: "1" } : s === 2 && card.rank === 10 ? { text: "13" } : null;
      const face = r in COURT;
      return `<svg viewBox="-64 -89.6 128 179.2" class="s${s}" aria-hidden="true"><rect class="paper" x="-65" y="-91" width="130" height="182"/><path class="${face ? "half slab ground" : "half slab"}" d="${face ? "M61-91H65V91H-65V57Z" : "M65-61V91H-65Z"}"/>
        ${face ? `<g class="court">${court(r, s)}</g>` : `<path class="paper big" d="${SUIT[s]}" transform="translate(22 38) scale(.64) translate(-50 -50)"/>`}
        ${r === "J" ? `<path class="half" d="${JAY}"/>` : `<text class="half" x="-56" y="-38" font-size="${ten ? 52 : 60}">${r}</text>`}<path class="half" d="${SUIT[s]}" transform="translate(-39 -13) scale(.28) translate(-50 -50)"/><rect class="rim" x="-64" y="-89.600" width="128" height="179.200" rx="7.700"/></svg>
        ${tag ? `<b class="tag${tag.good ? " good" : ""}">${tag.text}</b>` : ""}`;
    }
  }

  HandsScene.kit = { Rig, BUILD, NAME, WHO: Rig.WHO, fit, shift, turn, near, ease, clamp, calm, dark, K, CR, CS, INK, CREAM, GOLD, RED2 };
  window.HandsScene = HandsScene;
})();
