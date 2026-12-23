/* =====================================================================
   Trick-Taking Arena: a first hand of Hearts
   Three tricks on the real table, with cards chosen in advance so that each
   one shows something. It stands in for the engine: the page asks it for the
   same things and gets the same kind of answer. The game that was going on
   is not touched, and is there again when the lesson closes.
   ===================================================================== */
(() => {
  "use strict";

  const SEEN = "trick_arena_lesson_v1";
  const seen = () => { try { return Boolean(localStorage.getItem(SEEN)); } catch { return true; } };
  const markSeen = () => { try { localStorage.setItem(SEEN, "1"); } catch { /* private window */ } };

  const RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"], SUITS = "♣♦♠♥";
  const id = (name) => SUITS.indexOf(name.at(-1)) * 13 + RANKS.indexOf(name.slice(0, -1));
  const ids = (names) => names.split(" ").map(id);
  const card = (c) => ({ id: c, rank: c % 13, suit: Math.floor(c / 13), rank_symbol: RANKS[c % 13], suit_symbol: SUITS[Math.floor(c / 13)] });
  const cost = (c) => (c >= 39 ? 1 : c === id("Q♠") ? 13 : 0);

  const HAND = ids("3♣ 6♣ 10♣ K♣ 2♠ 5♠ 9♠ K♠ A♠ 3♥ 7♥ J♥ A♥");      // no diamonds: that is the trick of it
  const GIFT = ids("9♣ Q♠ 4♥");
  const HIGH = ids("K♣ K♠ A♠ J♥ A♥");
  // who leads, and what the others play; seats are 0 you, 1 West, 2 North, 3 East
  const TRICKS = [
    { lead: 1, play: { 1: id("2♣"), 2: id("7♣"), 3: id("A♣") } },
    { lead: 3, play: { 3: id("8♦"), 1: id("10♦"), 2: id("K♦") } },
    { lead: 2, play: { 2: id("10♠"), 3: id("J♠"), 1: id("8♥") } },
  ];

  let bar = null;
  function strip(cls) {
    bar?.remove();
    bar = document.createElement("section");
    bar.id = "coach";
    bar.className = cls;
    bar.setAttribute("aria-label", "How to play");
    document.querySelector("main").before(bar);
    return bar;
  }
  const press = (text, cls, act) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `ctrl-btn ${cls}`;
    b.textContent = text;
    b.addEventListener("click", act);
    return b;
  };
  const close = () => { bar?.remove(); bar = null; };

  /* ---- the offer, once, to somebody new ---- */
  function invite(start) {
    if (seen()) return;
    const el = strip("ask");
    el.innerHTML = '<p><strong>New to Hearts?</strong> <span>Learn it by playing three tricks. It takes about a minute.</span></p><div class="coach-do"></div>';
    el.lastElementChild.append(press("Teach me", "primary", start), press("No, thanks", "", dismiss));
  }
  function dismiss() { if (bar?.classList.contains("ask")) { markSeen(); close(); } }

  /* ---- the lesson ---- */
  const STEPS = 9;
  function begin({ base, stop, again, changed }) {
    markSeen();
    const el = strip("lesson");
    el.innerHTML = `<div class="coach-dots" aria-hidden="true">${"<i></i>".repeat(STEPS)}</div><p aria-live="polite"></p><div class="coach-do"></div>`;
    const [dots, line, does] = el.children;

    let text = "", hand = [...HAND], phase = "pass", at = 0, trick = [], gone = [], sizes = [13, 13, 13, 13], scores = [0, 0, 0, 0], opened = false, fresh = false, passed = [];
    const self = { marks: new Set(), talking: false };

    const show = () => { line.innerHTML = window.Looks.tintText(text); };
    function say(step, words, marks = [], buttons = []) {
      text = words;
      show();
      [...dots.children].forEach((d, i) => { d.className = i < step ? "done" : i === step ? "on" : ""; });
      does.replaceChildren(...buttons, press("Skip", "coach-skip", stop));
      self.marks = new Set(marks);
      changed();
    }
    // Say it, and wait to be told to go on
    const talk = (step, words, go = "Next") => new Promise((next) => {
      self.talking = true;
      say(step, words, [], [press(go, "primary", () => { self.talking = false; next(); })]);
    });

    const inHand = (suit) => hand.filter((c) => Math.floor(c / 13) === suit);
    function legal() {
      if (at === 0) return inHand(0);
      return at === 1 ? [id("Q♠")] : inHand(2);
    }
    const order = () => { const from = TRICKS[at].lead; return [0, 1, 2, 3].map((k) => (from + k) % 4); };
    const turn = () => order()[trick.length];
    const plays = (list) => list.map(([player, c]) => ({ player, card: card(c) }));

    function snap(extra = {}) {
      const b = base(), playing = phase === "play" && at < TRICKS.length;
      return {
        opponent_key: b.opponent_key, bots_available: b.bots_available, names: ["You", "West", "North", "East"], match_target: 100,
        phase, done: false, match_done: false, match_winners: [], completed_hand_log: null, moon_shooter: null,
        hand_number: 1, hands_played: "lesson", trick_index: Math.min(at, 12), hearts_broken: opened,
        viewer_pass_submitted: phase !== "pass", waiting_pass_seats: [], passed_to: 1, passed_to_name: "West", passed_cards: passed.map(card),
        just_swapped: fresh, received_cards: fresh ? GIFT.map(card) : [],
        hand: [...hand].sort((x, y) => x - y).map(card), hand_sizes: [...sizes], current_trick: plays(trick),
        current_player: playing ? turn() : 1, current_player_is_human: playing && turn() === 0, legal_cards: playing && turn() === 0 ? legal() : [],
        scores: [...scores], session_scores: [0, 0, 0, 0], voids: [0, 1, 2, 3].map(() => [false, false, false, false]),
        trick_just_finished: false, last_completed_trick: null, last_trick_winner: null,
        ...extra,
      };
    }

    let winner = 0;
    function put(seat, c) {
      trick.push([seat, c]);
      sizes[seat]--;
      if (c >= 39) opened = true;
      if (trick.length < 4) return snap();
      const suit = Math.floor(trick[0][1] / 13);
      winner = trick.filter(([, x]) => Math.floor(x / 13) === suit).reduce((a, x) => (x[1] > a[1] ? x : a))[0];
      scores[winner] += trick.reduce((n, [, x]) => n + cost(x), 0);
      const done = plays(trick);
      trick = [];
      at++;
      return snap({ trick_just_finished: true, last_completed_trick: done, last_trick_winner: winner });
    }

    function prompt() {
      if (at === 0) say(3, "Clubs were led, so you have to play a club too. Any of yours will do.", legal());
      if (at === 1) say(5, "A diamond, and you have none. Now you may throw any card you like. Get rid of the Q♠!", legal());
      if (at === 2) {
        const under = legal().filter((c) => c < id("J♠"));
        if (under.length) say(7, "Spades. The highest one takes the trick, so stay under the J♠ and it can’t be you.", under);
        else say(7, "Spades. All of yours are high, so this trick will be yours. It happens to everyone.", legal());
      }
    }

    async function step() {
      if (at === 0 && !trick.length) {
        await talk(2, "East gave you three cards, and one is the Q♠: 13 points! Don’t worry, somebody else is going to take her.");
        fresh = false;
        say(3, "Whoever has the 2♣ begins. Here it is West.");
      } else if (at === 1 && !trick.length) {
        await talk(4, "The highest club won: East’s A♣. Only the suit that was led can win. The winner leads the next trick.");
      } else if (at === 2 && !trick.length) {
        await talk(6, "North’s K♦ takes the trick, with your Q♠ in it. 13 points for North, none for you!");
      } else if (at === 3) {
        await talk(8, winner === 0
          ? "West had no spades and threw a heart: 1 point for you. Hearts are open now. Until one is thrown, nobody may lead them."
          : "West had no spades and threw a heart: 1 point for East. Hearts are open now. Until one is thrown, nobody may lead them.");
        await talk(8, "One surprise: if you take all the hearts and the Q♠, you shoot the moon. You get 0 and everyone else gets 26.");
        self.talking = true;
        say(8, "A hand is 13 tricks. When someone reaches 100 points the match ends, and the lowest score wins. You’re ready!", [], [press("Play for real", "primary", stop), press("Once more", "", again)]);
        does.lastElementChild.remove();
        return new Promise(() => {});      // the lesson ends with one of those buttons
      }
      const seat = turn(), next = put(seat, TRICKS[at].play[seat]);
      if (!next.trick_just_finished && next.current_player === 0) prompt();
      else changed();
      return next;
    }

    self.snap = snap;
    self.show = show;
    self.api = async (path, body) => {
      if (path === "/api/pass") {
        passed = [...body.cards];
        hand = hand.filter((c) => !passed.includes(c)).concat(GIFT);
        phase = "play";
        fresh = true;
        self.marks = new Set();
        return snap();
      }
      if (path === "/api/play") {
        hand = hand.filter((c) => c !== body.card);
        self.marks = new Set();
        return put(0, body.card);
      }
      return step();
    };
    self.open = async () => {
      await talk(0, "In Hearts you don’t want points. Every ♥ costs 1, and the Q♠ costs 13. The lowest score wins.");
      say(1, "First, give three cards to West. High cards win tricks, and tricks bring points, so let go of some of the marked ones.", HIGH);
    };
    return self;
  }

  window.Lesson = { invite, dismiss, begin, close };
})();
