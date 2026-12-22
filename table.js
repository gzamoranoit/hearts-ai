/* =====================================================================
   Trick-Taking Arena: the physical card table
   52 persistent card objects that move on springs between the deck,
   the hands, the trick and the captured piles. Nothing is redrawn in
   place: every state change is a card going somewhere.

   const table = new CardTable({ main, handRow, trickArea, plates,
                                 markup, faceClass, label,
                                 onPlay, onTogglePass, onLand });
   table.sync(view)      reconcile the cards with a game snapshot
   geometry(twoRows) (optional) returns where everything goes; without it the
   anchors are read from the page. With it, cards nobody can see shrink
   away into their owner instead of lying face down.
   carrier() (optional) returns something with carry(card, now) and rake(cards,
   seat, now): while carry answers with a place, that is where the card is.
   table.tell(fn, wait)  say something about the cards: now, or (wait) once every card
                         on its way to the trick has landed; a newer call replaces it
   await table.landed()  resolves when those cards are down
   await table.idle()    resolves once a deal or a pass has played out
   table.setFast(bool)   quick play

   Seats are relative to the viewer: 0 you, 1 west, 2 north, 3 east.
   Fewer players or shorter hands: pass view.seats (say [0, 1, 3]) and
   view.handSize with each deal; cards left over slip out of sight.
   Styles live in table.css.
   ===================================================================== */
(() => {
  "use strict";

  const RATIO = 1.4;
  const reducedQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const rand = (lo, hi) => lo + Math.random() * (hi - lo);
  const DEG = Math.PI / 180;

  class CardTable {
    constructor(opts) {
      Object.assign(this, opts);
      this.layer = document.createElement("div");
      this.layer.className = "card-layer";
      // Plain classes, not :has(): with that the browser rechecks the whole table whenever anything in it moves.
      const { main } = this;
      main.classList.add("has-cards");
      const banners = [...main.querySelectorAll(".banner")], ask = () => main.classList.toggle("asking", banners.some((b) => !b.hidden && !b.classList.contains("at-hand")));
      const eye = new MutationObserver(ask);
      for (const b of banners) eye.observe(b, { attributes: true, attributeFilter: ["hidden", "class"] });
      ask();
      this.main.appendChild(this.layer);

      this.view = null;
      this.pending = null;      // card id played but not yet confirmed by the engine
      this.pendingTimer = 0;
      this.hover = -1;          // index in the hand
      this.pointer = { x: 0, y: 0 };
      this.drag = null;
      this.lockUntil = 0;       // input and bots wait for the deal / pass
      this.holdUntil = 0;       // bots wait for a big moment
      this.timing = { first: 120, gather: 280, step: 13, flight: 200, flip: 18, tail: 60 };
      this.lastWinner = 0;
      this.trickCount = 0;
      this.won = [0, 0, 0, 0];  // tricks taken this hand
      this.waiting = [];        // whoever is waiting for the cards to land
      this.anchors = null;
      this.fast = false;
      this.raf = 0;
      this.last = 0;

      this.cards = Array.from({ length: 52 }, (_, i) => this.makeCard(i));
      this.bindPointer();
      const ro = new ResizeObserver(() => this.layout());
      ro.observe(this.main);
      ro.observe(this.trickArea);
      ro.observe(this.handRow);
    }

    get reduced() { return reducedQuery.matches; }
    get tempo() { return this.reduced ? 0 : this.fast ? 0.45 : 1; }
    get locked() { return performance.now() < this.lockUntil; }

    setFast(v) { this.fast = Boolean(v); }

    idle() {
      const ms = Math.max(this.lockUntil, this.holdUntil) - performance.now();
      return ms > 0 ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve();
    }

    get airborne() { return this.cards.some((c) => c.zone === "trick" && c.landing); }

    tell(fn, wait = false) {
      clearTimeout(this.tellTimer);
      this.telling = null;
      if (!wait || !this.airborne) return fn();
      this.telling = fn;
      this.tellTimer = setTimeout(() => this.touchdown(true), 2500);   // a hidden page never lands anything
    }

    landed() {
      if (!this.airborne) return Promise.resolve();
      return new Promise((r) => { this.waiting.push(r); setTimeout(r, 2500); });
    }

    // A card came down. If it was the last one up, say what there is to say.
    touchdown(force = false) {
      if (this.airborne && !force) return;
      clearTimeout(this.tellTimer);
      const fn = this.telling;
      this.telling = null;
      fn?.();
      for (const r of this.waiting.splice(0)) r();
      if (this.view && this.hushed) { this.point(); this.layout(); }
    }

    // The winning card, and the cards you can play, are only pointed out once the table is still.
    // (Your cards do work before that.)
    point() {
      const { myTurn, winnerSeat } = this.view;
      this.hushed = (myTurn || winnerSeat !== null) && this.airborne;
      this.pointing = myTurn && !this.hushed;
      this.crowned = this.hushed ? null : winnerSeat;
      for (const c of this.cards) {
        c.el.classList.toggle("is-off", this.pointing && c.zone === "hand" && !c.legal);
        c.el.classList.toggle("is-winner", c.zone === "trick" && this.crowned === c.seat);
      }
    }

    /* ---------- card objects ---------- */

    makeCard(i) {
      const el = document.createElement("button");
      el.type = "button";
      el.className = "tc";
      el.tabIndex = -1;
      el.setAttribute("aria-hidden", "true");
      el.innerHTML = '<span class="tc-shadow far"></span><span class="tc-shadow near"></span><span class="tc-back"></span><span class="tc-face card"></span>';
      this.layer.appendChild(el);
      const [far, near, back, face] = el.children;
      const c = {
        el, far, near, back, face,
        id: null, card: null,
        zone: "deck", seat: 0, order: i,
        x: 0, y: 0, r: 0, s: 1, f: 0, rx: 0, ry: 0,
        vx: 0, vy: 0, vr: 0, vs: 0, vf: 0, vrx: 0, vry: 0,
        t: { x: 0, y: 0, r: 0, s: 1, f: 0, rx: 0, ry: 0, z: 0 },
        jx: 0, jy: 0, jr: 0,
        at: 0, flipAt: 0, landing: false, moving: true, placed: false, from: 0,
      };
      el.addEventListener("click", (e) => {
        // Mouse and touch are handled by the pointer code; this is keyboard and assistive tech.
        if (e.detail === 0) this.activate(c);
      });
      el.addEventListener("focus", () => {
        if (el.matches(":focus-visible")) { this.hover = this.hand().indexOf(c); this.layout(); }
      });
      el.addEventListener("blur", () => { if (!this.drag) { this.hover = -1; this.layout(); } });
      return c;
    }

    setIdentity(c, card) {
      if (c.id === card.id) return;
      c.id = card.id;
      c.card = card;
      c.face.className = "tc-face card" + this.faceClass(card);
      c.face.innerHTML = this.markup(card);
    }

    // The look changed: print every face again and measure the table afresh.
    redress() {
      for (const c of this.cards) if (c.card) c.face.innerHTML = this.markup(c.card);
      this.cw = 0;
      this.layout();
    }

    clearIdentity(c) {
      c.id = null;
      c.card = null;
    }

    hand() {
      return this.cards.filter((c) => c.zone === "hand").sort((a, b) => a.order - b.order);
    }

    move(c, zone, seat = 0) {
      if (c.zone === zone && c.seat === seat) return;
      c.zone = zone;
      c.seat = seat;
      c.at = 0;
      c.flipAt = 0;
      c.landing = zone === "trick";
      c.pack = null;
      c.forget = false;
      if (zone === "trick") {
        c.jx = rand(-4, 4);
        c.jy = rand(-4, 4);
        c.jr = rand(-8, 8);
      } else if (zone === "pile") {
        c.jx = rand(-3, 3);
        c.jy = rand(-2, 2);
        c.jr = (this.trickCount % 2 ? 8 : -8) + rand(-4, 4);
      } else {
        c.jx = c.jy = c.jr = 0;
      }
    }

    /* ---------- reconcile with the game ---------- */

    sync(view) {
      const prev = this.view;
      this.view = view;
      if (view.winnerSeat !== null) this.lastWinner = view.winnerSeat;

      if (view.deal) this.deal(view);
      else this.reconcile(view, prev);

      // hand order, state classes and accessibility
      const byId = new Map(view.hand.map((card, i) => [card.id, { card, i }]));
      for (const c of this.cards) {
        const inHand = c.zone === "hand";
        const spec = inHand ? byId.get(c.id) : null;
        if (spec) c.order = spec.i;
        const legal = Boolean(spec) && view.legal.has(c.id);
        const picked = Boolean(spec) && view.selected.has(c.id);
        c.legal = legal;
        c.picked = picked;
        c.el.classList.toggle("in-hand", inHand);
        c.el.classList.toggle("is-legal", legal);
        c.el.classList.toggle("is-picked", picked);
        c.el.classList.toggle("is-new", Boolean(spec) && view.received.has(c.id));
        c.el.tabIndex = inHand ? 0 : -1;
        if (inHand && spec) {
          c.el.removeAttribute("aria-hidden");
          c.el.setAttribute("aria-label", this.label(spec.card, {
            received: view.received.has(c.id),
            playable: view.passing ? !view.passSubmitted : legal,
          }));
          c.el.setAttribute("aria-disabled", String(view.passing ? view.passSubmitted : !legal));
          if (view.passing) c.el.setAttribute("aria-pressed", String(picked));
          else c.el.removeAttribute("aria-pressed");
        } else {
          c.el.setAttribute("aria-hidden", "true");
        }
      }
      this.orderDom();
      this.point();
      this.layout();
      if (this.hushed && !this.airborne) { this.point(); this.layout(); }     // reduced motion: down already
    }

    // Keep tab order equal to hand order without disturbing focus.
    orderDom() {
      const hand = this.hand();
      const inDom = [...this.layer.children].filter((el) => el.classList.contains("in-hand"));
      if (hand.every((c, i) => c.el === inDom[i])) return;
      const focused = document.activeElement;
      for (const c of hand) this.layer.appendChild(c.el);
      if (focused && focused !== document.activeElement && this.layer.contains(focused)) focused.focus();
    }

    deal(view) {
      this.pending = null;
      this.drag = null;
      this.hover = -1;
      this.trickCount = 0;
      this.won = [0, 0, 0, 0];
      const now = performance.now();
      const T = this.tempo;
      const seen = this.cards.some((c) => c.zone !== "deck");
      const { timing } = this;
      const gather = (seen ? timing.gather : timing.first) * T;
      const step = timing.step * T;

      const seats = view.seats || [0, 1, 2, 3];
      const each = view.handSize ?? 13;
      const total = seats.length * each;
      const dealt = now + gather + total * step + timing.flight * T;

      const queues = [[], [], [], []];
      this.cards.forEach((c, k) => {
        const seat = k < total ? seats[(k + 1) % seats.length] : -1;
        c.dealSeat = seat;
        if (seat < 0) { c.dealAt = dealt; return; }
        queues[seat].push(c);
        c.dealAt = now + gather + k * step;
      });
      for (const c of this.cards) {
        this.clearIdentity(c);
        c.el.classList.remove("is-winner", "is-picked", "is-new", "is-off");
        if (c.dealSeat < 0) this.move(c, "deck");
        else this.move(c, c.dealSeat === 0 ? "hand" : "opp", c.dealSeat);
        if (c.dealSeat === 0) c.seat = 0;
        c.at = c.dealAt;
        c.viaDeck = !this.reduced;
      }
      view.hand.forEach((card, i) => {
        const c = queues[0][i];
        this.setIdentity(c, card);
        c.order = i;
        c.flipAt = dealt + i * timing.flip * T;
      });
      for (let p = 1; p < 4; p++) queues[p].forEach((c, i) => { c.order = i; });
      this.lockUntil = T ? dealt + (each * timing.flip + timing.tail) * T : 0;
    }

    reconcile(view, prev) {
      const now = performance.now();
      const T = this.tempo;
      const find = (id) => this.cards.find((c) => c.id === id);
      const handIds = new Set(view.hand.map((c) => c.id));
      const trickIds = new Set(view.trick.map((e) => e.card.id));

      if (this.pending !== null && (trickIds.has(this.pending) || !handIds.has(this.pending))) this.pending = null;

      // 1. cards on the table
      for (const { player, card } of view.trick) {
        let c = find(card.id);
        if (!c) {
          c = this.take("opp", player) || this.take("pile", -1) || this.take("deck", -1);
          if (!c) continue;
          this.setIdentity(c, card);
        }
        this.move(c, "trick", player);
      }

      // 2. cards that left my hand without being played were passed
      const giver = view.passTo ? (4 - view.passTo) % 4 : 0;
      let k = 0;
      for (const c of this.hand()) {
        if (handIds.has(c.id) || trickIds.has(c.id) || c.id === this.pending) continue;
        if (view.justSwapped && view.passTo) {
          this.move(c, "opp", view.passTo);
          c.at = now + k++ * 70 * T;
          c.forget = true;
        } else {
          this.move(c, "pile", this.lastWinner);
        }
      }

      // 3. cards that joined my hand came from whoever passed them
      const arriving = [];
      for (const card of view.hand) {
        if (card.id === this.pending) continue;
        let c = find(card.id);
        if (!c) {
          c = (giver && this.take("opp", giver, true)) || this.take("deck", -1) || this.take("pile", -1) || this.take("opp", 1);
          if (!c) continue;
          this.setIdentity(c, card);
          this.move(c, "hand");
          arriving.push(c);
        } else {
          this.move(c, "hand");
        }
      }
      if (arriving.length && prev && T) {
        arriving.forEach((c, i) => {
          c.at = now + (180 + i * 60) * T;
          c.flipAt = now + (440 + i * 70) * T;
        });
        this.lockUntil = now + 760 * T;
      }

      // 4. a finished trick goes to its winner, face down
      const leaving = this.cards.filter((c) => c.zone === "trick" && !trickIds.has(c.id) && c.id !== this.pending);
      if (leaving.length) {
        this.trickCount++;
        leaving.sort((a, b) => (a.seat === this.lastWinner) - (b.seat === this.lastWinner));
        this.sweep(leaving, now, T);
      }

      // 5. opponents hold as many cards as the game says
      for (let p = 1; p < 4; p++) {
        const held = this.cards.filter((c) => c.zone === "opp" && c.seat === p);
        const want = view.handSizes[p];
        while (held.length > want) this.move(held.pop(), "pile", p);
        for (let n = held.length; n < want; n++) {
          const c = this.take("deck", -1) || this.take("pile", -1);
          if (!c) break;
          this.clearIdentity(c);
          this.move(c, "opp", p);
          held.push(c);
        }
        held.sort((a, b) => a.order - b.order).forEach((c, i) => { c.order = i; });
      }
    }

    sweep(leaving, now, T) {
      this.won[this.lastWinner]++;
      leaving.forEach((c, i) => {
        this.move(c, "pile", this.lastWinner);
        c.order = this.trickCount * 4 + i;
        c.at = now + (150 + i * 14) * T;
        c.pack = T ? { x: (i - 1.5) * 3, y: (1.5 - i) * 3, r: (i - 1.5) * 3 } : null;
        c.forget = true;
      });
      if (T) this.carrier?.()?.rake?.(leaving, this.lastWinner, now);
    }

    // An anonymous card from a zone (seat -1: anywhere).
    take(zone, seat, avoidPassed = false) {
      const pool = this.cards.filter((c) => c.zone === zone && (seat < 0 || c.seat === seat) && !(avoidPassed && c.forget));
      return pool.length ? pool[Math.floor(Math.random() * pool.length)] : null;
    }

    /* ---------- layout: where every card should be ---------- */

    measure() {
      if (this.geometry) {
        const g = this.geometry(this.twoRows);
        if (g.cw !== this.cw) {
          this.cw = g.cw;
          this.main.style.setProperty("--cw", `${g.cw}px`);
        }
        return g;
      }
      const base = this.main.getBoundingClientRect();
      const rel = (el) => {
        const r = el.getBoundingClientRect();
        return { x: r.left - base.left, y: r.top - base.top, w: r.width, h: r.height, cx: r.left - base.left + r.width / 2, cy: r.top - base.top + r.height / 2 };
      };
      const hand = rel(this.handRow);
      const cw = Math.round(clamp(hand.w * 0.088, 52, 92));
      if (cw !== this.cw) {
        this.cw = cw;
        this.main.style.setProperty("--cw", `${cw}px`);
      }
      return { hand: rel(this.handRow), trick: rel(this.trickArea), plates: this.plates.map(rel), small: hand.w < 560 };
    }

    // How many cards sit in the back row. Cards keep their row while the hand empties, so
    // nothing jumps under your thumb; they are dealt out again only when it gets lopsided.
    splitHand(hand) {
      const n = hand.length;
      if (n <= 7) { for (const c of hand) c.row = null; return 0; }
      let back = hand.filter((c) => c.row === 0).length;
      const kept = hand.every((c, i) => c.row === (i < back ? 0 : 1));
      if (!kept || Math.abs(n - 2 * back) > 3) {
        back = n >> 1;
        hand.forEach((c, i) => { c.row = i < back ? 0 : 1; });
      }
      return back;
    }

    layout() {
      const held = this.hand().length;
      if (held > 7) this.twoRows = true;
      else if (held > (this.held || 0)) this.twoRows = false;   // a new, short deal
      this.held = held;
      if (!this.view) { this.geometry?.(); return; }
      const a = this.measure();
      if (this.anchors) {
        // If the page itself moved (a banner, a resize), carry the cards with it.
        const dt = [a.trick.cx - this.anchors.trick.cx, a.trick.cy - this.anchors.trick.cy];
        const dh = [a.hand.cx - this.anchors.hand.cx, a.hand.y - this.anchors.hand.y];
        for (const c of this.cards) {
          const [dx, dy] = c.zone === "hand" ? dh : dt;
          c.x += dx; c.y += dy;
        }
      }
      this.anchors = a;
      const cw = this.cw, ch = cw * RATIO;
      const mini = (a.small ? 25 : 34) / cw;
      const trickS = a.trickS ?? (a.small ? 62 : 86) / cw;

      // One fan, or on a phone two: the back row shows its indexes over the front row.
      const hand = this.hand();
      const lift = a.lift || 0;
      const back = lift ? this.splitHand(hand) : 0;
      const frontY = a.hand.y + 34 + ch / 2 + lift * (back ? 1 : 0.5);
      const row = (start, n, baseY) => {
        const gap = n > 1 ? Math.min(cw * 0.74, (a.hand.w - cw - 14) / (n - 1)) : 0;
        return { start, n, gap, baseY, x0: a.hand.cx - ((n - 1) / 2) * gap };
      };
      const rows = back ? [row(0, back, frontY - lift), row(back, hand.length - back, frontY)] : [row(0, hand.length, frontY)];
      this.fan = { rows, n: hand.length, baseY: rows[0].baseY };

      for (const { start, n, gap, baseY } of rows) {
        const stepDeg = Math.min(1.35, 13 / Math.max(1, n - 1));
        const radius = gap / (stepDeg * DEG) || 1;
        const hover = this.hover - start;
        hand.slice(start, start + n).forEach((c, i) => {
          const d = i - (n - 1) / 2;
          const ang = d * stepDeg;
          const t = c.t;
          t.x = a.hand.cx + d * gap;
          t.y = baseY + radius * (1 - Math.cos(ang * DEG));
          t.r = ang; t.s = 1; t.f = 1; t.rx = 0; t.ry = 0;
          t.z = 100 + start + i;
          c.el.classList.toggle("is-under", i < n - 1 && gap < cw * 0.8 && hover !== i && this.drag?.c !== c);      // only its left edge shows
          if (c.picked) t.y -= 24;
          else if (this.pointing && c.legal) t.y -= 7;
          else if (this.pointing && this.geometry) t.y += ch * 0.05;
          if (hover >= 0 && hover < n) {
            const k = i - hover;
            if (k === 0) {
              t.y = Math.min(t.y, baseY - (c.picked ? 24 : 0)) - 20;
              t.r *= 0.25;
              t.s = 1.1;
              t.z = 160;
              t.ry = clamp((this.pointer.x - t.x) / (cw / 2), -1, 1) * 11;
              t.rx = clamp((this.pointer.y - t.y) / (ch / 2), -1, 1) * -8;
            } else {
              const room = Math.max(0, cw - gap) * 0.55 + 5;
              t.x += Math.sign(k) * room * Math.exp(-(Math.abs(k) - 1) / 1.15) * (a.small ? 0.8 : 1);
            }
          }
        });
      }

      const counts = [0, 0, 0, 0];
      for (const c of this.cards) if (c.zone === "opp") counts[c.seat]++;
      const DIRS = [[0, 0.42], [-0.98, 0.03], [0, -0.42], [0.98, -0.03]];

      for (const c of this.cards) {
        const t = c.t;
        if (c.zone === "hand") continue;
        c.el.classList.remove("is-under");
        t.rx = t.ry = 0;
        if (a.nest && (c.zone === "opp" || c.zone === "pile")) {
          const q = a.nest[c.seat];
          t.x = q.x; t.y = q.y; t.r = 0; t.s = 0.1; t.f = c.zone === "pile" ? 1 : 0; t.z = 45;
          continue;
        }
        const p = a.plates?.[c.seat];
        if (c.zone === "opp") {
          const d = c.order - (counts[c.seat] - 1) / 2;
          const sp = Math.min(a.small ? 9 : 11.5, Math.max(3.2, (p.w - 40) / 13));
          t.x = p.cx + d * sp;
          t.y = p.y + d * d * 0.019 * sp + (a.small ? 1 : 2);
          t.r = d * 0.165 * sp;
          t.s = mini; t.f = 0; t.z = 5 + c.order * 0;
          t.z = 5 + c.order;
        } else if (c.zone === "trick") {
          const [ux, uy] = DIRS[c.seat];
          const spot = a.spots?.[c.seat];
          t.x = (spot ? spot.x : a.trick.cx + ux * trickS * cw) + c.jx;
          t.y = (spot ? spot.y : a.trick.cy + uy * trickS * ch) + c.jy;
          t.r = (spot ? spot.r : 0) + c.jr * (spot ? 0.5 : 1);
          t.s = trickS * (this.crowned === c.seat ? 1.08 : 1);
          t.f = 1;
          const pos = this.view.trick.findIndex((e) => e.card.id === c.id);
          t.z = 40 + (pos < 0 ? 5 : pos);
        } else if (c.zone === "pile") {
          const side = c.seat === 0 || c.seat === 2;
          t.x = (side ? p.x + p.w + (a.small ? 22 : 34) : p.cx) + c.jx;
          t.y = (side ? p.cy : p.y + p.h + (a.small ? 20 : 34)) + c.jy;
          t.r = c.jr; t.s = mini * 0.92; t.f = 0; t.z = 2;
        } else {
          t.x = a.trick.cx; t.y = a.trick.cy; t.r = 0; t.s = a.nest ? 0.1 : trickS * 0.8; t.f = 0; t.z = 8;
        }
      }

      if (this.drag?.live) {
        const { c } = this.drag;
        c.t.x = this.drag.x; c.t.y = this.drag.y;
        c.t.r = this.drag.legal ? clamp(this.drag.vx * 0.012, -16, 16) : c.t.r;
        c.t.ry = 0; c.t.rx = 0;
        c.t.s = this.drag.legal ? 1.1 : 1.03;
        c.t.z = 300;
      }

      for (const c of this.cards) {
        if (!c.placed) {
          // first ever layout: everything starts as a squared-up deck
          c.placed = true;
          c.x = a.trick.cx + rand(-1, 1); c.y = a.trick.cy + rand(-1, 1);
          c.s = trickS * 0.8; c.f = 0;
        }
        c.moving = true;
      }
      this.deckPos = { x: a.trick.cx, y: a.trick.cy, s: trickS * 0.8 };
      this.wake();
    }

    /* ---------- motion ---------- */

    wake() {
      if (this.reduced) {
        for (const c of this.cards) {
          const dragging = this.drag?.live && this.drag.c === c;
          Object.assign(c, { x: c.t.x, y: c.t.y, r: c.t.r, s: c.t.s, f: c.t.f, rx: 0, ry: 0, vx: 0, vy: 0, vr: 0, vs: 0, vf: 0, vrx: 0, vry: 0, viaDeck: false });
          c.moving = false;
          if (c.landing) { c.landing = false; this.onLand?.(c.seat); this.carrier?.()?.down?.(c); }
          this.paint(c, dragging ? 1 : 0);
        }
        return;
      }
      if (this.raf) return;
      this.last = performance.now();
      const tick = (now) => {
        this.raf = 0;
        const dt = Math.min(0.3, (now - this.last) / 1000);   // slow frames skip ahead, never slow motion
        this.last = now;
        let active = false;
        for (const c of this.cards) if (c.moving && this.step(c, dt, now)) active = true;
        if (active) this.raf = requestAnimationFrame(tick);
      };
      this.raf = requestAnimationFrame(tick);
    }

    step(c, dt, now) {
      const t = c.t;
      const dragging = this.drag?.live && this.drag.c === c;
      const held = !dragging && this.carrier?.()?.carry?.(c, now);
      if (held) {                                 // in somebody's fingers
        c.x = held.x; c.y = held.y; c.r = held.r; c.s = held.s; c.f = 1; c.rx = c.ry = 0;
        c.vx = c.vy = c.vr = c.vs = c.vf = c.vrx = c.vry = 0;
        this.paint(c, held.lift, false, held.z);
        return true;
      }
      const waiting = c.at > now;
      let tx = t.x, ty = t.y, tr = t.r, ts = t.s, tf = c.flipAt > now ? 0 : t.f;
      let k = 230, d = 27;                       // flights
      if (waiting) {
        if (c.viaDeck) { tx = this.deckPos.x; ty = this.deckPos.y; tr = 0; ts = this.deckPos.s; tf = 0; k = 210; d = 29; }
        else if (c.pack) {
          // a finished trick squares up into one packet before it leaves
          tx = this.deckPos.x + c.pack.x; ty = this.deckPos.y + c.pack.y; tr = c.pack.r;
          ts = this.deckPos.s * 1.2; tf = 1; k = 620; d = 44;
        } else { tx = c.x; ty = c.y; tr = c.r; ts = c.s; tf = c.f; }
      } else {
        c.viaDeck = false;
        c.pack = null;
      }
      if (dragging) { k = 1100; d = 58; }
      else if (c.zone === "hand" && !waiting) { k = 380; d = 33; }
      if (this.fast && !dragging) { k *= 2.1; d *= 1.45; }

      const n = Math.max(1, Math.ceil(dt * 120)), h = dt / n;
      for (let i = 0; i < n; i++) {
        c.vx += ((tx - c.x) * k - c.vx * d) * h; c.x += c.vx * h;
        c.vy += ((ty - c.y) * k - c.vy * d) * h; c.y += c.vy * h;
        c.vr += ((tr - c.r) * k * 0.8 - c.vr * d * 0.8) * h; c.r += c.vr * h;
        c.vs += ((ts - c.s) * k * 1.1 - c.vs * d) * h; c.s += c.vs * h;
        c.vf += ((tf - c.f) * 190 - c.vf * 27) * h; c.f += c.vf * h;
        c.vrx += ((t.rx - c.rx) * 240 - c.vrx * 26) * h; c.rx += c.vrx * h;
        c.vry += ((t.ry - c.ry) * 240 - c.vry * 26) * h; c.ry += c.vry * h;
      }

      const dist = Math.hypot(tx - c.x, ty - c.y);
      const speed = Math.hypot(c.vx, c.vy);
      if (c.landing && !waiting && dist < 16) {
        c.landing = false;
        c.vs -= 1.5;                             // presses into the felt
        this.nudge(c);
        this.onLand?.(c.seat);
        this.carrier?.()?.down?.(c);
        this.touchdown();
      }
      const still = !waiting && c.flipAt <= now && dist < 0.15 && speed < 2
        && Math.abs(tr - c.r) < 0.05 && Math.abs(ts - c.s) < 0.001 && Math.abs(tf - c.f) < 0.002
        && Math.abs(t.rx - c.rx) < 0.05 && Math.abs(t.ry - c.ry) < 0.05 && Math.abs(c.vr) < 1 && Math.abs(c.vs) < 0.01;
      if (still) {
        c.x = tx; c.y = ty; c.r = tr; c.s = ts; c.f = tf; c.rx = t.rx; c.ry = t.ry;
        c.vx = c.vy = c.vr = c.vs = c.vf = c.vrx = c.vry = 0;
        c.moving = dragging;
        if (c.forget && (c.f < 0.5 || this.geometry)) { this.clearIdentity(c); c.forget = false; }
      }
      const air = dragging ? 1 : waiting && !c.viaDeck ? 0 : clamp(dist / 130, 0, 1);
      const raised = c.zone === "hand" && (t.s > 1 || c.picked) ? 0.45 : 0;
      this.paint(c, Math.max(air, raised), dist > 14 && !waiting);
      return c.moving;
    }

    // A card landing jostles the ones already there.
    nudge(c) {
      for (const o of this.cards) {
        if (o === c || o.zone !== "trick" || o.landing) continue;
        const dx = o.x - c.x, dy = o.y - c.y;
        const m = Math.hypot(dx, dy) || 1;
        const push = clamp(Math.hypot(c.vx, c.vy) / 8, 12, 90);
        o.vx += (dx / m) * push; o.vy += (dy / m) * push;
        o.vr += rand(-22, 22);
        o.moving = true;
      }
    }

    paint(c, lift, flying = false, over = 0) {
      if (this.geometry) {
        const o = Math.round(clamp((c.s - 0.16) / 0.16, 0, 1) * 50) / 50;
        if (o !== c.o) { c.o = o; c.el.style.opacity = o; c.el.style.visibility = o ? "" : "hidden"; }
      }
      const W = this.cw, H = W * RATIO;
      const faceUp = c.f > 0.5;
      const flip = faceUp ? (1 - c.f) * 180 : -c.f * 180;
      const ry = c.ry + flip;
      const tilt = Math.abs(ry) > 0.05 || Math.abs(c.rx) > 0.05
        ? ` perspective(${W * 8}px) rotateX(${c.rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)` : "";
      const s = c.s * (1 + lift * 0.05);
      const at =
        `translate3d(${(c.x - W / 2).toFixed(2)}px,${(c.y - H / 2 - lift * 5).toFixed(2)}px,0) rotate(${c.r.toFixed(2)}deg) scale(${s.toFixed(4)})${tilt}`;
      if (at !== c.at2) c.el.style.transform = c.at2 = at;
      // in flight, my own card clears my hand; everyone else's clears the plates
      const z = over || (flying ? Math.max(c.t.z, c.zone === "trick" && c.seat === 0 ? 170 : 36) : c.t.z);
      if (z !== c.z) { c.z = z; c.el.style.zIndex = z; }
      if (faceUp !== c.faceUp) { c.faceUp = faceUp; c.el.classList.toggle("face-up", faceUp); }
      const l = Math.round(lift * 50) / 50;
      if (l !== c.l) {
        c.l = l;
        c.far.style.opacity = l;
        c.near.style.opacity = 1 - l * 0.7;
        c.far.style.transform = `translate(${l * W * 0.1}px,${l * W * 0.24}px)`;
      }
    }

    /* ---------- playing ---------- */

    activate(c) {
      if (c.zone !== "hand" || this.locked) return;
      if (this.view.passing) {
        if (!this.view.passSubmitted) this.onTogglePass(c.id);
      } else if (c.legal) {
        this.commit(c);
      } else {
        this.refuse(c);
      }
    }

    // Leave the hand at once; the engine's answer catches up.
    commit(c, throwRot = 0) {
      const id = c.id;
      this.pending = id;
      clearTimeout(this.pendingTimer);
      this.pendingTimer = setTimeout(() => {
        if (this.pending !== id) return;
        this.pending = null;
        this.sync({ ...this.view, deal: false });
      }, 6000);
      this.hover = -1;
      this.move(c, "trick", 0);
      c.jr = clamp(c.jr + throwRot, -16, 16);
      c.el.classList.remove("in-hand", "is-legal", "is-new");
      c.el.setAttribute("aria-hidden", "true");
      c.el.tabIndex = -1;
      if (document.activeElement === c.el) (this.hand()[0]?.el || this.main).focus({ focusVisible: false });
      this.layout();
      this.onPlay(id);
    }

    refuse(c) {
      if (!this.view.myTurn) return;
      this.shake(c);
      c.moving = true;
      c.el.classList.remove("refused");
      void c.el.offsetWidth;
      c.el.classList.add("refused");
      this.wake();
    }

    shake(c) { c.vx += 420; c.vr += 90; }

    /* ---------- pointer: hover, drag, throw, scrub ---------- */

    handIndexAt(x, y, only = null) {
      const f = this.fan;
      if (!f || !f.n) return -1;
      const ch = this.cw * RATIO;
      for (const r of only ? [only] : [...f.rows].reverse()) {       // the front row lies on top
        const above = r === f.rows[0] ? 14 : 7;
        if (y < r.baseY - ch / 2 - above || y > r.baseY + ch / 2 + 34) continue;
        const left = r.x0 - this.cw / 2;
        const right = r.x0 + (r.n - 1) * r.gap + this.cw / 2;
        if (x < left || x > right) continue;
        return r.start + clamp(Math.floor((x - left) / (r.gap || 1)), 0, r.n - 1);
      }
      return -1;
    }

    bindPointer() {
      const at = (e) => {
        const b = this.main.getBoundingClientRect();
        return { x: e.clientX - b.left, y: e.clientY - b.top };
      };

      this.main.addEventListener("pointermove", (e) => {
        const p = at(e);
        this.pointer = p;
        if (this.drag) return this.dragMove(e, p);
        if (e.pointerType !== "mouse") return;
        const i = this.locked ? -1 : this.handIndexAt(p.x, p.y);
        if (i !== this.hover || i >= 0) { this.hover = i; this.layout(); }
      });
      this.main.addEventListener("pointerleave", () => {
        if (!this.drag && this.hover >= 0) { this.hover = -1; this.layout(); }
      });

      this.main.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || this.drag || this.locked || e.target.closest("button:not(.tc), a, select")) return;
        const p = at(e);
        const hand = this.hand();
        const el = e.target.closest(".tc.in-hand");
        const c = hand[this.handIndexAt(p.x, p.y)] || (el && this.cards.find((o) => o.el === el));
        if (!c) return;
        try { this.main.setPointerCapture(e.pointerId); } catch { /* pointer already gone */ }
        this.pointer = p;
        this.hover = hand.indexOf(c);
        this.drag = {
          c, id: e.pointerId, touch: e.pointerType !== "mouse", live: false, scrub: false,
          sx: p.x, sy: p.y, x: p.x, y: p.y, vx: 0, vy: 0, t: performance.now(),
          ox: 0, oy: 0, legal: c.legal && !this.view.passing,
        };
        this.layout();
      });

      const end = (e) => { if (this.drag && e.pointerId === this.drag.id) this.dragEnd(e.type === "pointercancel"); };
      this.main.addEventListener("pointerup", end);
      this.main.addEventListener("pointercancel", end);
    }

    dragMove(e, p) {
      const g = this.drag;
      if (e.pointerId !== g.id) return;
      const now = performance.now();
      const dt = Math.max(4, now - g.t) / 1000;
      const lx = g.px ?? g.sx, ly = g.py ?? g.sy;
      g.vx = g.vx * 0.55 + ((p.x - lx) / dt) * 0.45;
      g.vy = g.vy * 0.55 + ((p.y - ly) / dt) * 0.45;
      g.px = p.x; g.py = p.y; g.t = now;
      const dx = p.x - g.sx, dy = p.y - g.sy;

      if (!g.live) {
        // On touch, sliding sideways browses the fan; pulling up picks the card up.
        if (g.touch && !g.scrub && Math.abs(dx) > 6 && Math.abs(dx) > Math.abs(dy)) g.scrub = true;
        if (g.scrub) {
          const at = this.hand().indexOf(g.c);
          const row = this.fan.rows.find((r) => at >= r.start && at < r.start + r.n);
          const i = row ? this.handIndexAt(p.x, row.baseY, row) : -1;
          if (i >= 0 && i !== this.hover) {
            this.hover = i;
            g.c = this.hand()[i];
            g.legal = g.c.legal && !this.view.passing;
            g.sy = p.y;
          }
          if (p.y - g.sy > -26) return this.layout();
          g.scrub = false;
          g.sx = p.x;
        } else if (Math.hypot(dx, dy) < (g.touch ? 11 : 7)) return;
        g.live = true;
        const from = this.screenPos(g.c);
        g.ox = from.x - p.x;
        g.oy = from.y - p.y;
        g.hx = from.x; g.hy = from.y;
        this.main.classList.add("dragging");
      }
      g.ox *= 0.9; g.oy *= 0.9;                  // the card centres itself under the pointer
      if (g.legal) {
        g.x = p.x + g.ox;
        g.y = p.y + g.oy - (g.touch ? this.cw * 0.5 : 0);
      } else {
        // not playable: it strains against the hand
        const pull = Math.hypot(p.x - g.sx, p.y - g.sy) || 1;
        const give = 34 * (1 - Math.exp(-pull / 90));
        g.x = g.hx + ((p.x - g.sx) / pull) * give;
        g.y = g.hy + ((p.y - g.sy) / pull) * give;
      }
      this.trickArea.classList.toggle("armed", g.legal && this.overTable(g));
      this.layout();
    }

    screenPos(c) { return { x: c.x, y: c.y }; }

    launch(c, g) {
      const m = Math.hypot(g.vx, g.vy);
      const cap = m > 2600 ? 2600 / m : 1;
      c.vx = g.vx * cap; c.vy = g.vy * cap;
      c.vr += clamp(g.vx * 0.12, -240, 240);
    }

    overTable(g) { return g.y < this.fan.baseY - this.cw * RATIO * 0.62; }

    dragEnd(cancelled) {
      const g = this.drag;
      this.drag = null;
      this.main.classList.remove("dragging");
      this.trickArea.classList.remove("armed");
      const c = g.c;
      if (g.touch) this.hover = -1;
      if (cancelled || g.scrub) return this.layout();
      if (!g.live) { this.layout(); return this.activate(c); }

      if (performance.now() - g.t > 90) { g.vx = 0; g.vy = 0; }  // paused before letting go
      if (this.view.passing) {
        this.layout();
        const up = g.y < g.hy - 6;
        if (!this.view.passSubmitted && up !== c.picked) this.onTogglePass(c.id);
        return;
      }
      const thrown = g.vy < -650;
      if (g.legal && c.legal && (thrown || this.overTable(g))) {
        this.launch(c, g);
        return this.commit(c, clamp(g.vx * 0.006, -9, 9));
      }
      this.hover = -1;
      this.layout();
      if (!g.legal) this.refuse(c);
    }
  }

  window.CardTable = CardTable;
})();
