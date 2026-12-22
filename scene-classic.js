/* =====================================================================
   Trick-Taking Arena: the "Classic" look
   A mahogany card table with a damask cloth let into it, gilt borders,
   and a deck drawn after the traditional double-ended pattern: ivory
   stock, one line weight, and only red, gold, blue and black. Same
   shape as PaperScene (scene-paper.js), so the page and table.js don't
   care which one they get.
   Seats are relative to the viewer: 0 you, 1 west, 2 north, 3 east.
   Styles live in classic.css.
   ===================================================================== */
(() => {
  "use strict";

  const IVORY = "#fbf6e9", RED = "#c4212f", BLACK = "#16181d", GOLD = "#eeb731", BLUE = "#2a4a8c", LINE = "#1a2140";
  const GILT = "url(#gilt)";
  const CLOTH = { [RED]: "url(#cloth-red)", [BLUE]: "url(#cloth-blue)", [BLACK]: "url(#cloth-black)" };
  const SUIT = [
    "M28 27a22 22 0 1 0 44 0a22 22 0 1 0-44 0ZM5 59a22 22 0 1 0 44 0a22 22 0 1 0-44 0ZM51 59a22 22 0 1 0 44 0a22 22 0 1 0-44 0ZM38 50a12 12 0 1 0 24 0a12 12 0 1 0-24 0ZM41 44C44 72 42 88 32 97H68C58 88 56 72 59 44Z",
    "M50 2C60 20 72 36 88 50C72 64 60 80 50 98C40 80 28 64 12 50C28 36 40 20 50 2Z",
    "M50 4C58 23 95 39 95 63C95 77 84 85 73 85C65 85 58 81 54 74C55 85 59 91 66 97L34 97C41 91 45 85 46 74C42 81 35 85 27 85C16 85 5 77 5 63C5 39 42 23 50 4Z",
    "M50 96C40 76 6 58 6 30C6 14 17 5 29 5C39 5 47 12 50 22C53 12 61 5 71 5C83 5 94 14 94 30C94 58 60 76 50 96Z",
  ];
  const INK = [BLACK, RED, BLACK, RED];
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const times = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join("");

  /* ---------- ornament ---------- */

  // Engine turning: a wave wrapped round a circle, repeated out of phase until it laces.
  const lace = (r0, r1, waves, strands) => {
    const mid = (r0 + r1) / 2, amp = (r1 - r0) / 2, n = waves * 16;
    return times(strands, (s) => "M" + Array.from({ length: n }, (_, i) => {
      const t = (i / n) * Math.PI * 2, r = mid + amp * Math.cos(waves * t + (s * Math.PI * 2) / strands);
      return `${(r * Math.sin(t)).toFixed(1)} ${(-r * Math.cos(t)).toFixed(1)}`;
    }).join("L") + "Z");
  };

  const CARD_BACK = (() => {
    const g = "#e9c987", iv = "#fbf6e9", red = "#8a1a28";
    const corner = `<path d="M13 13C24 11 33 14 36 21C38 27 31 31 28 26C27 23 30 22 31 24M13 13C11 24 14 33 21 36C27 38 31 31 26 28C23 27 22 30 24 31" fill="none" stroke="${g}" stroke-width="1.3" stroke-linecap="round"/><circle cx="15" cy="15" r="2.4" fill="${iv}"/>`;
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 140"><defs><pattern id="l" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0H7M0 0V7" stroke="${g}" stroke-width=".7" opacity=".7"/><circle cx="3.5" cy="3.5" r=".8" fill="${g}"/></pattern></defs>
      <rect width="100" height="140" fill="${red}"/><rect x="4" y="4" width="92" height="132" fill="none" stroke="${iv}" stroke-width="1.6"/><rect x="8" y="8" width="84" height="124" fill="url(#l)" stroke="${g}" stroke-width=".8"/>
      ${[["", 0], ["translate(100 0) scale(-1 1)"], ["translate(0 140) scale(1 -1)"], ["translate(100 140) scale(-1 -1)"]].map(([t]) => `<g transform="${t}"><path d="M8 8H40Q38 38 8 40Z" fill="${red}"/>${corner}</g>`).join("")}
      <g transform="translate(50 70)"><circle r="33" fill="${red}" stroke="${iv}" stroke-width="1.4"/><path d="${lace(17, 31, 12, 4)}" fill="none" stroke="${g}" stroke-width=".7"/><circle r="15" fill="${red}" stroke="${iv}" stroke-width="1.2"/>
      ${[0, 1, 2, 3].map((s) => `<path d="${SUIT[s]}" transform="rotate(${s * 90}) translate(0 -7.4) scale(.08) translate(-50 -50)" fill="${iv}"/>`).join("")}</g></svg>`;
  })();
  const BACK_URI = `data:image/svg+xml,${encodeURIComponent(CARD_BACK)}`;

  /* ---------- the deck, drawn in a 430 x 602 card ---------- */

  const st = (w = 4) => `stroke="${LINE}" stroke-width="${w}" stroke-linejoin="round" stroke-linecap="round"`;
  const shape = (d, fill, w = 4) => `<path d="${d}" fill="${fill}" ${st(w)}/>`;
  const pen = (d, w = 4, c = LINE) => `<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/>`;
  const pip = (s, x, y, size, fill = INK[s], flip = false) =>
    `<path d="${SUIT[s]}" transform="translate(${x} ${y})${flip ? " rotate(180)" : ""} scale(${size / 100}) translate(-50 -50)" fill="${fill}"/>`;
  const dots = (pts, r, c) => pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`).join("");
  const gems = (pts, r, c) => pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" ${st(2.6)}/>`).join("");
  const mirror = (a) => a + `<g transform="translate(434 0) scale(-1 1)">${a}</g>`;   // about x = 217

  const WEAR = [
    { robe: BLUE, panel: BLACK, hair: GOLD },
    { robe: RED, panel: BLUE, hair: IVORY },
    { robe: BLACK, panel: RED, hair: IVORY },
    { robe: RED, panel: BLACK, hair: GOLD },
  ];

  // Heads are turned three-quarters to the right, as the old patterns do:
  // one brow runs on into the nose, and the far eye is narrower.
  const skin = shape("M177 86C173 108 173 128 177 146C182 168 202 188 224 192C240 190 252 172 257 152C260 142 257 132 253 124C256 112 258 100 255 86Z", IVORY);
  const NEAR = "M191 125Q206 112 222 126Q207 133 191 125Z", FAR = "M239 125Q248 114 257 124Q249 132 239 125Z";
  const features = (look = 0) => `
    <g class="brows">${pen("M187 112Q204 100 225 110", 4.4)}${pen("M257 109Q247 102 238 110", 4.4)}</g>
    ${pen("M238 110C233 124 241 137 248 147Q243 156 231 151", 3.6)}
    ${shape(NEAR, "#fff", 3)}${shape(FAR, "#fff", 3)}
    <g class="pupils">${dots([[208 + look, 123], [249 + look, 122]], 5, LINE)}</g>
    ${pen("M190 125Q206 111 223 126M238 125Q248 113 258 124", 4)}
    <g class="lids">${shape(NEAR, IVORY, 3)}${shape(FAR, IVORY, 3)}</g>`;
  const neck = shape("M198 172H244V214Q220 232 198 214Z", IVORY);

  const hand = (x, y) => `${shape(`M${x - 21} ${y - 16}Q${x} ${y - 25} ${x + 20} ${y - 15}V${y + 17}Q${x} ${y + 25} ${x - 21} ${y + 17}Z`, IVORY)}
    ${pen(`M${x - 19} ${y - 6}H${x + 6}M${x - 19} ${y + 4}H${x + 6}M${x - 19} ${y + 13}H${x + 4}`, 3)}`;
  const cuff = (x, y) => shape(`M${x - 26} ${y + 20}L${x + 24} ${y + 20}L${x + 44} ${y + 62}L${x - 42} ${y + 62}Z`, GILT)
    + pen(`M${x - 14} ${y + 24}L${x - 24} ${y + 58}M${x} ${y + 24}V${y + 58}M${x + 13} ${y + 24}L${x + 24} ${y + 58}`, 3);
  const jewel = (x, y, r, c) => `<path d="M${x} ${y - r}L${x + r} ${y}L${x} ${y + r}L${x - r} ${y}Z" fill="${c}" ${st(3)}/><path d="M${x - r * 0.4} ${y}L${x} ${y - r * 0.5}" ${st(2)} style="stroke:${IVORY}"/>`;

  // [the figure, what it holds]
  const HALF = {
    11: (s, w) => [`
      ${shape("M30 242Q84 200 150 184H284Q350 200 400 242V480H30Z", CLOTH[w.robe])}
      ${mirror(`${shape("M30 242L54 224Q46 330 56 480H30Z", GILT)}${dots([[42, 252], [41, 274], [41, 296], [42, 318], [43, 340]], 4.6, w.panel)}
        ${shape("M88 208Q118 192 154 183Q140 300 156 480H112Q90 320 88 208Z", IVORY)}
        ${[[112, 216], [134, 206], [110, 244], [130, 236], [113, 272], [132, 266], [116, 300], [134, 296], [120, 328], [137, 326]].map(([x, y]) => pip(s, x, y, 15, LINE)).join("")}
        ${shape("M154 183Q140 300 156 480H186V190Z", CLOTH[w.panel])}${pen("M160 192Q148 300 163 440", 5, GOLD)}`)}
      ${shape("M186 196H248V480H186Z", GILT)}${[244, 280, 316, 352].map((y) => jewel(217, y, 15, w.panel)).join("")}
      ${pen("M192 226H242M192 262H242M192 298H242M192 334H242", 3)}
      ${shape("M182 82C158 94 158 128 140 148C126 160 130 178 146 178C142 190 156 200 168 191C182 180 185 158 180 136Z", w.hair)}
      ${pen("M172 98C160 124 164 142 150 158C142 168 146 174 154 168M178 116C172 144 174 158 164 176C160 184 166 188 171 180", 3)}
      ${shape("M252 86C268 102 264 126 278 142C292 154 288 174 272 173C262 170 257 160 257 148Z", w.hair)}${pen("M260 106C262 130 264 142 274 154C280 162 276 167 270 162", 3)}
      ${skin}${features(s === 1 ? -3 : 2)}
      ${shape("M176 130C170 162 174 188 194 206C200 222 212 232 226 240C242 232 256 214 261 192C265 174 263 158 258 146C252 156 245 159 238 156C226 152 216 159 206 160C190 160 180 148 176 130Z", w.hair)}
      ${pen("M184 160C184 182 196 196 206 210M198 172C200 194 210 206 218 224M216 180C216 198 222 212 226 228M250 172C252 190 244 206 236 222M236 180C238 196 234 208 230 220", 3)}
      ${shape("M227 168Q238 163 248 168Q238 179 227 168Z", RED, 3)}
      ${shape("M239 153C224 144 204 152 192 170C210 175 230 170 239 161C247 169 257 169 267 162C260 150 249 146 239 153Z", w.hair, 3.4)}${pen("M206 166Q220 162 230 157M247 157Q254 162 260 161", 2.6)}
      ${shape("M136 34L126 2L160 22L176 -8L198 17L217 -14L236 17L258 -8L274 22L308 2L298 34Z", GILT)}${gems([[126, 2], [176, -8], [217, -13], [258, -8], [308, 2]], 6.5, IVORY)}
      ${shape("M164 74L134 30Q217 16 300 30L270 74Q217 56 164 74Z", GILT)}
      ${jewel(217, 42, 13, w.panel === BLACK ? BLUE : w.panel)}${[[178, 46], [256, 46]].map(([x, y]) => dots([[x, y - 8], [x - 8, y + 3], [x + 8, y + 3]], 6, BLACK)).join("")}
      ${shape("M160 98Q217 78 274 98L270 72Q217 54 164 72Z", RED)}${gems([[178, 82], [197, 77], [217, 75], [237, 77], [256, 82]], 5.5, IVORY)}`,
      `${s === 1
        ? `${shape("M346 58H360V300H346Z", GILT)}${shape("M346 70Q318 66 304 88Q312 112 304 138Q322 156 346 146Z", IVORY)}${pen("M334 78Q324 108 334 140", 3)}${jewel(328, 108, 7, RED)}`
        : `${shape("M341 60L353 34L365 60V170H341Z", IVORY)}${pen("M353 62V160", 3)}${shape("M322 168Q318 176 322 184H384Q388 176 384 168Z", GILT)}${jewel(353, 176, 8, RED)}`}
      ${cuff(353, 204)}${hand(353, 206)}`],

    10: (s, w) => { const veil = s === 2 ? BLACK : BLUE; return [`
      ${shape("M170 60C116 120 130 190 88 240L217 264L346 240C304 190 318 120 264 60Z", CLOTH[veil])}
      ${mirror(pen("M160 92C132 146 144 196 108 236", 7, GOLD) + pen("M160 92C132 146 144 196 108 236", 2, LINE))}
      ${shape("M30 262Q80 224 132 206Q217 262 302 206Q354 224 400 262V480H30Z", CLOTH[w.robe])}
      ${mirror(`${shape("M30 262L96 222Q78 320 104 480H30Z", CLOTH[w.panel])}
        ${[[60, 282], [56, 330]].map(([x, y]) => `<g transform="translate(${x} ${y})">${[0, 72, 144, 216, 288].map((a) => `<circle r="9" cy="-11" transform="rotate(${a})" fill="${s % 2 ? IVORY : GOLD}" ${st(2.4)}/>`).join("")}<circle r="6" fill="${RED}" ${st(2.4)}/></g>`).join("")}
        ${shape("M96 222L132 206Q116 320 150 480H112Q78 320 96 222Z", IVORY)}${pen("M114 222L126 236L106 250L122 264L104 278L122 292L106 306L126 320L112 334", 5, w.robe === BLACK ? RED : w.robe)}`)}
      ${shape("M184 250H250V480H184Z", IVORY)}${[272, 296, 320, 344].map((y) => pen(`M190 ${y}L217 ${y + 17}L244 ${y}`, 6, w.panel === BLACK ? BLUE : w.panel)).join("")}${pen("M184 250V400M250 250V400", 7, GOLD)}
      ${neck}${shape("M132 206Q217 262 302 206L324 218Q217 304 110 218Z", GILT)}
      ${[[136, 222], [165, 239], [198, 250], [236, 250], [269, 239], [298, 222]].map(([x, y], i) => jewel(x, y, 9.5, i % 2 ? BLUE : RED)).join("")}
      ${jewel(217, 272, 15, RED)}
      ${skin}
      ${shape("M224 78C186 78 167 102 167 136C167 164 154 182 140 194C166 206 190 190 190 156C189 130 196 106 230 94Z", w.hair)}${pen("M212 86C184 98 178 118 178 142C178 166 170 182 158 193M190 112C182 134 186 160 178 178", 3)}
      ${shape("M224 78C254 78 270 100 269 130C269 160 281 178 294 190C272 200 256 188 256 160C262 140 254 108 230 94Z", w.hair)}${pen("M242 90C260 104 262 124 262 146C262 168 270 182 278 190", 3)}
      ${features(s === 2 ? -4 : 2)}${pen("M200 146h.1", 9, "rgb(196 33 47 / .25)")}
      ${shape("M224 167Q231 161 237 164Q243 161 249 166Q238 179 224 167Z", RED, 2.6)}
      ${shape("M148 34L138 6L172 24L190 -2L217 20L244 -2L262 24L296 6L286 34Z", GILT)}${gems([[138, 6], [190, -2], [244, -2], [296, 6]], 6.5, IVORY)}
      ${shape("M170 68L146 30Q217 18 288 30L264 68Q217 50 170 68Z", GILT)}${[[182, 47], [217, 39], [252, 47]].map(([x, y], i) => jewel(x, y, 11, i === 1 ? RED : BLUE)).join("")}
      ${shape("M166 90Q217 70 268 90L264 66Q217 48 170 66Z", veil)}${gems([[182, 75], [199, 71], [217, 69], [235, 71], [252, 75]], 5.4, IVORY)}`,
      `${pen("M352 200Q348 170 354 130", 6)}${shape("M350 178Q328 178 323 158Q344 156 350 178Z", GILT, 3)}
      <g transform="translate(354 100)">${[36, 108, 180, 252, 324].map((a) => `<ellipse cy="-20" rx="13" ry="17" transform="rotate(${a})" fill="${GILT}" ${st(3)}/>`).join("")}${[0, 72, 144, 216, 288].map((a) => `<ellipse cy="-15" rx="12" ry="15" transform="rotate(${a})" fill="${s === 2 ? IVORY : RED}" ${st(3.4)}/>`).join("")}<circle r="8" fill="${GOLD}" ${st(3)}/></g>
      ${cuff(352, 214)}${hand(352, 214)}`]; },

    9: (s, w) => [`
      ${shape("M30 252Q84 212 142 196H292Q350 212 400 252V480H30Z", CLOTH[w.robe])}
      ${mirror(`${[0, 30, 60, 90].map((d) => shape(`M30 ${260 + d}Q66 ${244 + d} 106 ${238 + d}V${251 + d}Q66 ${257 + d} 30 ${273 + d}Z`, GILT, 3)).join("")}
        ${shape("M104 212L142 196L170 480H128Z", IVORY)}${pen("M116 222L146 230L122 248L150 258L126 276L152 286L128 304L154 314L130 332", 5, w.panel === BLACK ? RED : w.panel)}
        ${shape("M142 196L176 206L184 480H170Z", CLOTH[w.panel])}`)}
      ${shape("M176 206H258L250 480H184Z", GILT)}${[250, 282, 314, 346].map((y) => pen(`M184 ${y - 22}L217 ${y}L250 ${y - 22}`, 7, w.panel) + dots([[217, y - 17]], 4.5, RED)).join("")}
      ${neck}${shape("M142 196Q176 188 198 202Q220 222 244 202Q266 188 292 196L284 224Q217 256 150 224Z", IVORY)}${pen("M160 212Q217 244 274 212", 4, RED)}${jewel(219, 240, 12, w.robe === BLACK ? RED : w.robe)}
      ${shape("M182 82C156 106 164 136 156 154C134 148 118 168 129 187C143 205 174 198 181 172C186 150 180 120 186 96Z", w.hair)}
      ${pen("M172 98C162 126 170 150 168 172C163 188 146 188 142 177C142 168 152 166 154 174M180 112C176 134 180 150 176 164", 3)}
      ${shape("M250 86C268 104 264 134 270 152C288 146 302 161 293 180C282 195 261 188 257 168Z", w.hair)}${pen("M260 106C262 134 262 150 264 166C268 180 282 180 283 171C282 164 275 164 274 170", 3)}
      ${skin}${features(s === 1 ? -3 : 3)}${pen("M200 147h.1", 9, "rgb(196 33 47 / .25)")}${pen("M226 169Q238 174 247 166", 4, RED)}${pen("M232 179Q237 181 241 179", 2.6)}
      ${shape("M175 86H257V104Q247 95 233 102Q204 93 176 111Z", w.hair, 3.4)}
      ${shape("M130 34C124 2 170-8 217-6C264-8 310 2 304 34Z", s === 2 ? BLUE : RED)}${pen("M172 32C172 12 190 0 217-6C244 0 262 12 262 32M217 30V-6", 3)}${gems([[217, -7]], 7, GOLD)}
      ${shape("M160 90Q217 70 274 90L304 30Q217 18 130 30Z", s === 2 ? BLUE : RED)}
      ${[[160, 64, -14], [198, 54, -4], [236, 54, 4], [274, 64, 14]].map(([x, y, r]) => `<rect x="-8" y="-17" width="16" height="30" transform="translate(${x} ${y}) rotate(${r})" fill="${IVORY}" ${st(3)}/>`).join("")}
      ${shape("M156 98Q217 76 278 98L276 80Q217 60 158 80Z", GILT)}${gems([[178, 84], [204, 79], [230, 79], [256, 84]], 4.8, w.robe === BLACK ? RED : w.robe)}
      ${shape("M260 78C268 50 292 24 322 -4C338 18 322 58 278 84Z", IVORY)}${pen("M266 80C282 52 300 30 318 8M282 54L300 58M290 42L310 44M300 30L318 30M280 56L276 42M292 41L288 27", 2.8)}${jewel(266, 82, 10, RED)}`,
      `${shape("M344 128H364V360H344Z", BLACK)}${dots([[354, 146], [354, 170], [354, 194], [354, 218]], 5, GOLD)}
      ${s === 0 || s === 2
        ? shape("M354 36Q380 74 366 128H342Q328 74 354 36Z", GILT) + pen("M354 58V112", 3)
        : shape("M342 128Q306 116 316 80Q330 94 344 90L354 40L364 90Q378 94 392 80Q402 116 366 128Z", GILT)}
      ${jewel(354, 130, 11, s % 2 ? BLUE : RED)}${cuff(354, 206)}${hand(354, 206)}`],
  };

  // Everything above the join, then the same half turned about the centre.
  const court = (r, s) => {
    const w = WEAR[s];
    const half = `<g clip-path="url(#court-half)">${HALF[r](s, w).join("")}</g>`;
    const zig = "M-190 0" + times(19, (i) => `L${-180 + i * 20} ${i % 2 ? 8 : -8}`) + "L190 0";
    const beads = Array.from({ length: 19 }, (_, i) => [-180 + i * 20, i % 2 ? -5 : 5]);
    return `<symbol id="court-${r}-${s}" viewBox="0 0 430 602"><g clip-path="url(#court-frame)"><rect width="430" height="602" fill="url(#diaper)"/>
      ${half}<g transform="rotate(180 215 301)">${half}</g>
      <g transform="translate(215 301) rotate(-15)"><rect x="-230" y="-26" width="460" height="52" fill="${GILT}" ${st(4)}/><rect x="-230" y="-17" width="460" height="34" fill="${w.robe === BLACK ? RED : BLUE}" ${st(3)}/>${pen(zig, 4.5, GOLD)}${dots(beads, 3, IVORY)}
      <path d="M0-37L37 0L0 37L-37 0Z" fill="${GILT}" ${st(4)}/><path d="M0-27L27 0L0 27L-27 0Z" fill="${IVORY}" ${st(3)}/><g transform="rotate(15)">${pip(s, 0, 0, 27)}</g></g></g>
      <path d="M98 34H396V404M332 568H34V198" fill="none" ${st(4)}/><path d="M98 26H404V404M332 576H26V198" fill="none" stroke="#c9962f" stroke-width="2.5"/></symbol>`;
  };

  // Where pips go: columns by thirds, rows from top to bottom.
  const L = 138, C = 215, R = 292, T = 104, B = 498;
  const at = (t) => T + (B - T) * t;
  const pair = (...ts) => ts.flatMap((t) => [[L, at(t)], [R, at(t)]]);
  const PIPS = {
    2: [[C, T], [C, B]], 3: [[C, T], [C, 301], [C, B]], 4: pair(0, 1), 5: [...pair(0, 1), [C, 301]], 6: pair(0, 0.5, 1),
    7: [...pair(0, 0.5, 1), [C, at(0.25)]], 8: [...pair(0, 0.5, 1), [C, at(0.25)], [C, at(0.75)]],
    9: [...pair(0, 1 / 3, 2 / 3, 1), [C, 301]], 10: [...pair(0, 1 / 3, 2 / 3, 1), [C, at(1 / 6)], [C, at(5 / 6)]],
  };

  // The font's J is squat with a heavy ball, so this one is drawn: same height and stem as its K.
  const JAY = "M35 20H76V26.5C69 27 66 29 66 35V62C66 78 56 86.5 43 86.5C31 86.5 24 80 24 71.5C24 65 28.5 61 34 61C39.5 61 43 64.5 43 69.5C43 74 39.5 75.5 40 78.5C40.4 80.6 42 81 43.4 80.4C46.6 79 48 74 48 66V35C48 29 44 27 35 26.5Z";

  // What a card is worth in this game, as a small enamel coin under its index.
  const coin = ({ text, good }) => {
    const n = text.length, w = clamp(34 + n * 28, 72, 98), size = Math.min(52, 84 / (n * 0.58));
    return `<g class="coin"><rect x="${50 - w / 2}" y="168" width="${w}" height="72" rx="36" fill="${good ? GILT : "#b01f2d"}" stroke="${good ? "#7a5413" : "#e9c987"}" stroke-width="3.5"/>
      <text x="50" y="${204 + size * 0.35}" text-anchor="middle" font-size="${size}" style="font-family:var(--font-ui)" fill="${good ? "#2e1a02" : IVORY}">${text}</text></g>`;
  };

  const face = (rank, s, symbol, tag) => {
    const k = INK[s], n = rank + 2;
    const glyph = rank === 9 ? `<path d="${JAY}" fill="${k}"/>`
      : `<text x="50" y="84" text-anchor="middle" ${symbol === "10" ? 'textLength="74" lengthAdjust="spacingAndGlyphs" font-size="86"' : 'font-size="92"'} fill="${k}">${symbol}</text>`;
    const index = `<g class="index">${glyph}${pip(s, 50, 128, 58)}${tag ? coin(tag) : ""}</g>`;
    let art;
    if (rank >= 9 && rank <= 11) art = `<use href="#court-${rank}-${s}" width="430" height="602"/>`;
    else if (n === 14) art = `<use href="#ace-lace" x="${s === 2 ? 25 : 55}" y="${s === 2 ? 111 : 141}" width="${s === 2 ? 380 : 320}" height="${s === 2 ? 380 : 320}" style="color:${s === 2 ? "#b98a2c" : k}"/>` + (s === 2
      ? `${pip(2, 215, 301, 250)}${pip(2, 215, 303, 200, GILT)}${pip(2, 215, 304, 180)}
         <g transform="translate(215 316)">${[0, 60, 120, 180, 240, 300].map((a) => `<path d="M0-6Q13-26 0-46Q-13-26 0-6Z" transform="rotate(${a})" fill="${IVORY}"/><path d="M0-20V-52" transform="rotate(${a + 30})" stroke="${GOLD}" stroke-width="4" stroke-linecap="round"/>`).join("")}<circle r="8" fill="${GOLD}"/></g>`
      : pip(s, 215, 301, 150));
    else art = PIPS[n].map(([x, y]) => pip(s, x, y, 76, k, y > 302)).join("");
    return `<svg viewBox="0 0 430 602" aria-hidden="true"><rect width="430" height="602" fill="${IVORY}"/>${art}${index}<g transform="rotate(180 215 301)">${index}</g></svg>`;
  };

  // One damask figure: a palmette on a pair of scrolls.
  const PALMETTE = `${[[-78, 0.62], [-52, 0.8], [-26, 0.95], [0, 1.1], [26, 0.95], [52, 0.8], [78, 0.62]].map(([a, k]) => `<path d="M0-6Q10-22 0-42Q-10-22 0-6Z" transform="rotate(${a}) scale(${k})"/>`).join("")}
    <circle r="5"/><path d="M0 8Q8 22 0 40Q-8 22 0 8Z"/><path d="M4 10C22 8 34 20 26 31C20 38 10 32 15 25M-4 10C-22 8-34 20-26 31C-20 38-10 32-15 25" fill="none" stroke="currentColor" stroke-width="3.4" stroke-linecap="round"/>`;

  const DEFS = `<defs>
    <clipPath id="court-half"><path d="M0-10H430V243.4L0 358.6Z"/></clipPath>
    <clipPath id="court-frame"><path d="M98 34H396V404H332V568H34V198H98Z"/></clipPath>
    <clipPath id="cameo"><path d="M93-24H341V150H320A103 103 0 0 1 114 150H93Z"/></clipPath>
    <linearGradient id="gilt" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#f8d469"/><stop offset=".42" stop-color="#e5a62a"/><stop offset=".58" stop-color="#ffe596"/><stop offset="1" stop-color="#d4931f"/></linearGradient>
    <linearGradient id="brass" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="190" y2="130" spreadMethod="reflect"><stop offset="0" stop-color="#9c7430"/><stop offset=".45" stop-color="#e2bd72"/><stop offset=".6" stop-color="#fff0c6"/><stop offset=".75" stop-color="#d9b063"/><stop offset="1" stop-color="#a67c35"/></linearGradient>
    <pattern id="cloth-red" width="26" height="26" patternUnits="userSpaceOnUse"><rect width="26" height="26" fill="${RED}"/><g fill="${GOLD}"><circle cx="13" cy="8.6" r="3"/><circle cx="13" cy="17.4" r="3"/><circle cx="8.6" cy="13" r="3"/><circle cx="17.4" cy="13" r="3"/><circle r="2.6"/><circle cx="26" r="2.6"/><circle cy="26" r="2.6"/><circle cx="26" cy="26" r="2.6"/></g></pattern>
    <pattern id="cloth-blue" width="22" height="22" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="22" height="22" fill="${BLUE}"/><path d="M0 0H22M0 0V22" stroke="${GOLD}" stroke-width="4"/><circle cx="12" cy="12" r="3.2" fill="${IVORY}"/></pattern>
    <pattern id="cloth-black" width="28" height="24" patternUnits="userSpaceOnUse"><rect width="28" height="24" fill="${BLACK}"/><path d="M0 0A14 12 0 0 0 28 0M-14 12A14 12 0 0 0 14 12A14 12 0 0 0 42 12" fill="none" stroke="${GOLD}" stroke-width="2.6"/><circle cx="14" cy="5" r="2.2" fill="${GOLD}"/><circle cy="17" r="2.2" fill="${GOLD}"/><circle cx="28" cy="17" r="2.2" fill="${GOLD}"/></pattern>
    <pattern id="diaper" width="20" height="20" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="20" height="20" fill="${IVORY}"/><path d="M0 0H20M0 0V20" stroke="#e6d6a9" stroke-width="2.4"/><circle cx="10" cy="10" r="1.8" fill="#dcc88f"/></pattern>
    ${[9, 10, 11].map((r) => [0, 1, 2, 3].map((s) => court(r, s)).join("")).join("")}
    <symbol id="ace-lace" viewBox="-104 -104 208 208"><g fill="none" stroke="currentColor" stroke-width="1"><path d="${lace(70, 100, 16, 4)}"/><circle r="66" stroke-width="1.6"/><circle r="102.5" stroke-width="1.6"/></g></symbol>
    <pattern id="damask" width="132" height="196" patternUnits="userSpaceOnUse"><g fill="currentColor" style="color:#0c4630"><path d="M66 0C70 40 132 52 132 98C132 144 70 156 66 196C62 156 0 144 0 98C0 52 62 40 66 0Z" fill="none" stroke="currentColor" stroke-width="2.4"/><g transform="translate(66 98)">${PALMETTE}</g>${[[0, 0], [132, 0], [0, 196], [132, 196]].map(([x, y]) => `<g transform="translate(${x} ${y})">${PALMETTE}</g>`).join("")}</g></pattern>
    <radialGradient id="felt-light" cx="50%" cy="46%" r="68%"><stop offset="0" stop-color="#23805a"/><stop offset=".55" stop-color="#155c3f"/><stop offset="1" stop-color="#0b3b29"/></radialGradient>
    </defs>`;

  const MEDAL = `<svg class="medal" viewBox="-104 -104 208 208" aria-hidden="true">
    <g fill="none" stroke="url(#brass)"><circle r="102" stroke-width="1.6"/><path d="${lace(86, 99, 36, 3)}" stroke-width=".55"/><circle r="83.5" stroke-width="1"/>
    <path d="${lace(58, 81, 16, 6)}" stroke-width=".5"/><circle r="55.5" stroke-width="1.4"/><circle r="52.5" stroke-width=".5"/></g>
    ${[0, 1, 2, 3].map((s) => `<g transform="rotate(${45 + s * 90}) translate(0 -70)"><circle r="12.5" fill="#135239" stroke="url(#brass)" stroke-width="1.3"/><path d="${SUIT[s]}" transform="scale(.135) translate(-50 -50)" fill="${s % 2 ? "#e07368" : "#f1d79c"}"/></g>`).join("")}</svg>`;

  const SCROLL = `<path d="M30 14C58 6 92 10 112 24C128 36 122 56 106 54C94 51 96 37 106 39M60 11C66 24 80 30 92 24M44 12C46 28 58 38 70 34C78 30 74 21 68 25"/><path class="leaf" d="M112 24Q126 14 144 16Q130 28 112 24ZM86 14Q92 2 104 4Q100 14 86 14Z"/>`;
  const FILIGREE = `<g>${SCROLL}</g><g transform="matrix(0 1 1 0 0 0)">${SCROLL}</g><path class="leaf" d="M22 22Q46 26 56 56Q26 46 22 22Z"/>`;

  /* ---------- the table ---------- */

  const SITTER = { 0: [9, 3, "#1c5c43"], 1: [11, 1, "#7d1c2a"], 2: [10, 3, "#174f3a"], 3: [9, 2, "#7d1c2a"] };
  const UP = 0.586, DOWN = 0.414, TALL = 290 / 248;      // where a cameo's centre sits in its box

  const cameo = (p) => {
    const [r, s, ground] = SITTER[p];
    return `<div class="portrait" data-p="${p}" aria-hidden="true"><svg viewBox="93 -20 248 290">
      <g transform="translate(217 150)"><circle class="ground" r="110" fill="${ground}"/><path d="${lace(46, 104, 14, 4)}" fill="none" stroke="#f1d79c" stroke-width="1.2" opacity=".5"/>
      <circle r="109" fill="none" stroke="url(#brass)" stroke-width="14"/><circle class="band" r="109" fill="none" stroke="#2a140c" stroke-width="7"/><circle r="109" fill="none" stroke="#f6dc9f" stroke-width="5" stroke-linecap="round" stroke-dasharray="0 11.414"/></g>
      <g clip-path="url(#cameo)"><g class="sitter">${HALF[r](s, WEAR[s])[0]}</g></g></svg></div>`;
  };

  class ClassicScene {
    // plaque (optional): an element for the trump, hung beside North
    constructor({ main, seats, trickArea, hud, plaque = null }) {
      Object.assign(this, { main, seats, trickArea, hud, plaque });
      this.players = [0, 1, 2, 3];
      this.trump = -1;
      document.body.classList.add("classic");
      document.body.style.setProperty("--card-back", `url("${BACK_URI}")`);
      main.insertAdjacentHTML("afterbegin", `
        <svg class="scene" aria-hidden="true">${DEFS}<g class="cloth"></g>
          <g class="lead"><path/></g>
          <g class="arrow"><path d="M-16 74V-22H-46L0-82L46-22H16V74L0 58Z"/></g></svg>
        ${MEDAL}
        <svg class="scene fans" aria-hidden="true">${[1, 2, 3].map((p) => `<g class="fan" data-p="${p}"></g>`).join("")}</svg>
        ${[0, 1, 2, 3].map(cameo).join("")}
        <div class="pop" aria-hidden="true"></div>`);
      this.layers = [...main.querySelectorAll("svg.scene")];
      const find = (q) => main.querySelector(q);
      this.cloth = find(".cloth");
      this.lead = find(".lead");
      this.arrow = find(".arrow");
      this.medal = find(".medal");
      this.pop = find(".pop");
      this.spin = 0;
      this.fans = {}; this.portrait = {};
      main.querySelectorAll(".fan").forEach((el) => { this.fans[el.dataset.p] = { el, n: -1 }; });
      main.querySelectorAll(".portrait").forEach((el) => { this.portrait[el.dataset.p] = el; });
      this.view = null;
      this.g = null;
    }

    static suit(s) { return `<svg class="suit s${s}" viewBox="0 0 100 100" aria-hidden="true"><path d="${SUIT[s]}"/></svg>`; }
    static cameo(p) { return cameo(p); }
    static animal(p) { return ["You", "West", "North", "East"][p]; }

    // twoRows: a long hand on a phone is held in two rows (see table.js)
    geometry(twoRows = this.g?.asked) {
      const w = this.main.clientWidth, h = this.main.clientHeight;
      const two = w < 640 && h >= 560 && !!twoRows;
      if (this.g && this.g.w === w && this.g.h === h && this.g.two === two) return this.g.cards;
      const small = w < 640;
      const cw = Math.round(small ? clamp(two ? Math.min(w * 0.235, h * 0.142) : Math.min(w * 0.205, h * 0.145), 50, 108) : clamp(Math.min(w * 0.088, h * 0.145), 58, 136));
      const ch = cw * 1.4;
      const handW = Math.min(w - (small ? 10 : 24), cw * 8.8);
      const side = (w - handW) / 2;
      const wide = side > 176;
      const row = wide ? 0 : small ? 58 : 64;
      const lift = two ? Math.round(ch * 0.5) : 0;                    // how far the back row stands over the front
      const S = Math.round(h - ch - lift - (wide ? 52 : 34) - row);         // the bottom of the cloth
      const pw = Math.round(small ? clamp(w * 0.18, 56, 82) : clamp(Math.min(w * 0.1, h * 0.158), 80, 170)), ph = pw * TALL;
      const pad = small ? 13 : clamp(w * 0.028, 18, 56);
      const north = this.players.includes(2), sides = this.players.includes(1);
      const Y0 = north ? (small ? 4 : 8) + ph * UP : small ? 42 : 58;
      const cx = w / 2;
      // a duel sits at a smaller table
      const X0 = Math.max(pad + pw / 2, sides ? 0 : cx - (S - Y0) * 0.98), X1 = w - X0;
      const fk = pw / 118;
      const top = Y0 + (north ? pw * 0.74 : small ? 32 : 46), room = S - top - (small ? 14 : 20);
      const inner = X1 - X0 - (sides ? pw * (small ? 1.15 : 1.5) : small ? 40 : 80);
      const tw = Math.min(cw * 1.02, sides ? inner / (small ? 3 : 3.9) : 999, room / 1.4 / 2.12), th = tw * 1.4;
      const cy = top + room / 2;
      const sideY = (Y0 + S) / 2 - (small ? 14 : 30);
      const at = { 1: [X0, sideY], 2: [cx, Y0], 3: [X1, sideY] };
      const g = this.g = { w, h, two, asked: twoRows, small, S, cx, cy, tw, th, X0, X1, Y0, pw, ph, fk, at };
      const gap = small ? 0.96 : 1.26;
      const spots = [
        { x: cx, y: cy + th * 0.53, r: -2 }, { x: cx - tw * gap, y: cy, r: -6 },
        { x: cx, y: cy - th * 0.53, r: 2 }, { x: cx + tw * gap, y: cy, r: 6 },
      ];
      if (!north) { spots[1].y -= th * 0.28; spots[3].y -= th * 0.28; }
      const nest = [{ x: wide ? side * 0.45 : 46, y: wide ? h - ch * 0.6 : S + 40 }, ...[1, 2, 3].map((p) => ({ x: at[p][0], y: at[p][1] }))];
      g.cards = { cw, small, lift, spots, nest, trickS: tw / cw, hand: { x: side, y: S + row + (wide ? 26 : 12) - 34, w: handW, cx }, trick: { cx, cy } };

      const px = (v) => `${Math.round(v)}px`;
      const put = (el, css) => Object.assign(el.style, { left: "", right: "", top: "", bottom: "", width: "", height: "", ...css });
      const mine = Math.min(side * 0.46, 132), mineX = 18 + mine / 2, mineY = S + 26 + mine * TALL * UP;
      const hang = (p, x, y, size) => put(this.portrait[p], { left: px(x - size / 2), top: px(y - size * TALL * UP), width: px(size), height: px(size * TALL) });
      for (const p of [1, 2, 3]) hang(p, at[p][0], at[p][1], pw);
      hang(0, mineX, mineY, mine);
      for (const p of [1, 2, 3]) this.portrait[p].hidden = this.seats[p].hidden = !this.players.includes(p);
      this.portrait[0].hidden = !wide;
      if (this.plaque) put(this.plaque, { left: px(north ? cx - pw / 2 - (small ? 0 : 2) : cx), top: px(Y0) });
      this.main.classList.toggle("no-north", !north);
      const under = sideY + ph * DOWN - (small ? 4 : 8);
      put(this.seats[1], { left: px(X0), top: px(under) });
      put(this.seats[3], { left: px(X1), top: px(under) });
      put(this.seats[2], { left: px(cx + pw / 2 + (small ? 0 : 2)), top: px(Y0) });
      put(this.seats[0], wide ? { left: px(18 + mine - 8), top: px(mineY) } : { left: px(small ? 8 : 20), top: px(S + (small ? 13 : 16)) });
      put(this.hud, wide ? { left: px(w / 2 + handW / 2 + 18), top: px(S + 28), width: px(side - 34) } : { right: px(small ? 12 : 26), top: px(S + (small ? 13 : 30)), width: px(small ? w - 152 : w * 0.55) });
      const m = this.main;
      m.dataset.size = wide ? "wide" : small ? "small" : "mid";
      m.style.setProperty("--cx", px(cx));
      m.style.setProperty("--cy", px(cy));
      m.style.setProperty("--table-w", px(inner));
      m.style.setProperty("--pop", px(Math.min(tw * 1.5, room * 0.5)));
      put(this.trickArea, { left: px(spots[0].x - tw / 2), top: px(spots[0].y - th / 2), width: px(tw), height: px(th) });
      this.layers.forEach((l) => l.setAttribute("viewBox", `0 0 ${w} ${h}`));
      this.furnish();
      return g.cards;
    }

    // The cloth is let into the wood; its gilt border runs behind the three cameos.
    furnish() {
      const { S, cx, cy, X0, X1, Y0, small, tw, fk, at } = this.g;
      const n = small ? 16 : 30, k = small ? 0.5 : 1;
      const edge = (o) => {
        const [a, b, c, d] = [X0 + o, Y0 + o, X1 - o, S - o];
        return `M${a + n} ${b}H${c - n}Q${c - n} ${b + n} ${c} ${b + n}V${d - n}Q${c - n} ${d - n} ${c - n} ${d}H${a + n}Q${a + n} ${d - n} ${a} ${d - n}V${b + n}Q${a + n} ${b + n} ${a + n} ${b}Z`;
      };
      const r = Math.max(8, Math.min(tw * (small ? 1.6 : 1.85), S - cy - (small ? 12 : 24)));
      const f = small ? 0.34 : clamp((S - Y0) / 620, 0.5, 1);
      this.cloth.innerHTML = `<clipPath id="cloth-edge"><path d="${edge(0)}"/></clipPath>
        <path d="${edge(0)}" fill="#000" opacity=".5" stroke="#000" stroke-width="${30 * k}"/>
        <g clip-path="url(#cloth-edge)"><path d="${edge(0)}" fill="url(#felt-light)"/><path d="${edge(0)}" fill="url(#damask)" class="damask"/>
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="#155c3f"/>
        ${[54, 38, 24].map((q) => `<path d="${edge(0)}" fill="none" stroke="#03170f" stroke-opacity=".2" stroke-width="${q * k}"/>`).join("")}</g>
        <path d="${edge(0)}" class="gild" stroke-width="${16 * k}"/><path d="${edge(0)}" fill="none" stroke="#2a140c" stroke-width="${10 * k}"/>
        <path d="${edge(0)}" class="gild" stroke-width="${4.6 * k}" stroke-linecap="round" stroke-dasharray="0 ${12 * k}"/>
        <path d="${edge(small ? 8 : 17)}" class="gild" stroke-width="${small ? 0.8 : 1.4}"/>
        ${[[X0, Y0, 1, 1, 3], [X1, Y0, -1, 1, 2], [X0, S, 1, -1, 1], [X1, S, -1, -1, 0]].map(([x, y, sx, sy, own]) => [x, y, sx, sy, this.trump >= 0 ? this.trump : own]).map(([x, y, sx, sy, s]) => `<g class="filigree" transform="translate(${x + sx * n * 0.75} ${y + sy * n * 0.75}) scale(${sx * f} ${sy * f})">${FILIGREE}</g>
          <circle cx="${x}" cy="${y}" r="${24 * k}" fill="#2a140c" stroke="url(#brass)" stroke-width="${3.4 * k}"/><circle cx="${x}" cy="${y}" r="${18.5 * k}" fill="none" stroke="url(#brass)" stroke-width="${1.2 * k}"/>
          <path d="${SUIT[s]}" transform="translate(${x} ${y}) scale(${0.2 * k}) translate(-50 -50)" fill="${s % 2 ? "#e4584f" : "#f1d79c"}"/>`).join("")}`;

      const D = r * 2;
      Object.assign(this.medal.style, { left: `${cx - r}px`, top: `${cy - r}px`, width: `${D}px`, height: `${D}px` });
      this.lead.setAttribute("transform", `translate(${cx} ${cy}) scale(${r * 0.0078}) translate(-50 -50)`);
      this.arrow.setAttribute("transform", `translate(${cx} ${cy}) rotate(${{ 1: -90, 2: 0, 3: 90 }[this.arrowTo] ?? 0}) scale(${r * 0.0058})`);
      const turn = { 1: 90, 2: 180, 3: -90 };
      for (const p of [1, 2, 3]) this.fans[p].el.setAttribute("transform", `translate(${at[p][0]} ${at[p][1]}) rotate(${turn[p]}) scale(${fk})`);
    }

    // Face-down cards showing from behind each cameo.
    deal(p, n) {
      const f = this.fans[p];
      if (f.n === n) return;
      f.n = n;
      const step = Math.min(8, 74 / Math.max(1, n));
      f.el.innerHTML = times(n, (i) => `<g transform="translate(0 34) rotate(${((i - (n - 1) / 2) * step).toFixed(1)}) translate(0 -88)">
        <rect x="-22" y="-31" width="44" height="62" rx="4" fill="${IVORY}" stroke="rgb(0 0 0 / .5)" stroke-width="1"/><image href="${BACK_URI}" x="-20" y="-28" width="40" height="56"/></g>`);
    }

    // players: who is seated; trump: -1 for none (its suit takes all four
    // corners); teams: "us" / "them" per seat. All optional.
    update(view) {
      this.view = view;
      if (view.players && view.players.join() !== this.players.join()) { this.players = [...view.players]; this.g = null; }
      if ((view.trump ?? -1) !== this.trump) { this.trump = view.trump ?? -1; if (this.g) this.furnish(); }
      const suit = view.trick.length ? view.trick[0].card.suit : null;
      if (suit !== null) {
        this.lead.firstElementChild.setAttribute("d", SUIT[suit]);
        this.lead.classList.toggle("red", suit % 2 === 1);
      }
      this.lead.classList.toggle("on", suit !== null);
      for (let p = 1; p < 4; p++) this.deal(p, view.handSizes[p] || 0);
      for (let p = 0; p < 4; p++) {
        for (const side of ["us", "them"]) this.portrait[p].classList.toggle(side, view.teams?.[p] === side);
        this.portrait[p].classList.toggle("turn", view.turn === p);
        this.seats[p].classList.toggle("turn", view.turn === p);
      }
      this.main.classList.toggle("my-turn", view.turn === 0);
      this.arrow.classList.toggle("on", Boolean(view.passing && view.passTo));
      if (view.passTo && view.passTo !== this.arrowTo) { this.arrowTo = view.passTo; if (this.g) this.furnish(); }
    }

    // The medallion clicks round a quarter turn with every trick taken.
    // pts: how much it hurts (or helps, when good). Nothing pops for 0.
    took(seat, pts, { good = false, text = `+${pts}` } = {}) {
      const again = (el, cls) => { el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls); };
      this.spin += 90;
      this.medal.style.rotate = `${this.spin}deg`;
      if (!pts) { again(this.portrait[seat], "won"); return; }
      again(this.portrait[seat], good ? "won" : "stung");
      if (pts >= 13 && !good) again(this.medal, "queen");
      this.pop.textContent = text;
      this.pop.classList.toggle("good", good);
      again(this.pop, "go");
    }

    card(card) { return face(card.rank, card.suit, card.rank_symbol, card.tag); }
  }

  ClassicScene.DEFS = DEFS;       // the windows use its portraits whatever the look
  window.ClassicScene = ClassicScene;
})();

// On a phone the header is one line, and everything else waits behind this button.
addEventListener("DOMContentLoaded", () => {
  const body = document.body, bar = document.querySelector(".app-bar");
  if (!bar || !body.classList.contains("classic")) return;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.id = "menu-btn";
  btn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7H20M4 12H20M4 17H20"/></svg>Menu';
  const set = (open) => { body.classList.toggle("menu-open", open); btn.setAttribute("aria-expanded", String(open)); };
  set(false);
  bar.append(btn);
  btn.addEventListener("click", () => set(!body.classList.contains("menu-open")));
  const inMenu = (el) => el.closest?.(".app-bar .controls, .rules-strip");
  document.addEventListener("pointerdown", (e) => { if (!inMenu(e.target) && !btn.contains(e.target)) set(false); });
  document.addEventListener("click", (e) => {
    const b = e.target.closest?.("button");
    if (b && inMenu(b) && !b.matches("#sfx-toggle, #speed-toggle")) set(false);
  });
  document.addEventListener("change", (e) => { if (inMenu(e.target)) set(false); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && body.classList.contains("menu-open")) { set(false); btn.focus(); }
  });
});
