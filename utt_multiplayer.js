/**
 * utt_multiplayer.js — Host-Authoritative Multiplayer over Secure WebSockets (MQTT-over-WSS)
 * for Universal Trick-Taking Arena (2, 3, or 4 players, any mix of human friends & R16 bots).
 *
 * - Host runs utt_wasm.wasm + R16 bots locally and publishes each guest's privacy-filtered
 *   snapshot (viewer_seat's private hand only) on their private topic.
 * - Guests NEVER have to download the 10 MB R16 model weights!
 * - Supports live rule switching (presets, Random Wild Game, Custom Builder), seat swapping
 *   (e.g., partner up across from a friend in 2v2 Spades/Whist), per-bot solver toggle,
 *   simultaneous multi-human passing, and 1-click bot takeover if a friend disconnects.
 */

const TOPIC_ROOT = 'utt-arena-gz/v1';
const CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
const BROKERS = [
  'wss://broker.emqx.io:8084/mqtt',
  'wss://test.mosquitto.org:8081/mqtt',
];
const BOT_NAME_POOL = [
  'Nora', 'Felix', 'Ruby', 'Milo', 'Cleo', 'Oscar', 'Vera', 'Hugo',
  'Clara', 'Leo', 'Maya', 'Theo', 'Iris', 'Bruno', 'Zoe', 'Sam',
];

let mqttPromise = null;

async function loadMqtt() {
  if (!mqttPromise) {
    mqttPromise = (async () => {
      try {
        const mod = await import('https://cdn.jsdelivr.net/npm/mqtt@5.10.3/dist/mqtt.esm.js');
        return mod.default || mod;
      } catch {
        const mod = await import('https://unpkg.com/mqtt@5.10.3/dist/mqtt.esm.js');
        return mod.default || mod;
      }
    })();
  }
  return mqttPromise;
}

export function generateRoomCode(len = 6) {
  const bytes = new Uint8Array(len);
  crypto.getRandomValues(bytes);
  let out = '';
  for (let i = 0; i < len; i++) out += CODE_ALPHABET[bytes[i] % CODE_ALPHABET.length];
  return out;
}

export function getOrCreateClientId() {
  try {
    let id = sessionStorage.getItem('utt_arena_client_id');
    if (!id) {
      id = crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now();
      sessionStorage.setItem('utt_arena_client_id', id);
    }
    return id;
  } catch {
    return String(Math.random()).slice(2) + Date.now();
  }
}

export function sanitizeName(raw, fallback) {
  const cleaned = String(raw || '').replace(/[\r\n\t]+/g, ' ').trim().slice(0, 22);
  return cleaned || fallback;
}

function pickUniqueBotName(usedSet) {
  const avail = BOT_NAME_POOL.filter((n) => !usedSet.has(n.toLowerCase()));
  const pool = avail.length ? avail : BOT_NAME_POOL;
  const b = new Uint32Array(1);
  crypto.getRandomValues(b);
  const name = pool[b[0] % pool.length];
  usedSet.add(name.toLowerCase());
  return name;
}

function connectBroker(mqtt, url, clientId, will) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const client = mqtt.connect(url, {
      clientId: `utt_${clientId.replace(/[^a-zA-Z0-9]/g, '').slice(0, 14)}_${Math.random().toString(36).slice(2, 6)}`,
      clean: true,
      connectTimeout: 8000,
      reconnectPeriod: 3000,
      keepalive: 20,
      will,
    });

    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        try { client.end(true); } catch { /* ignore */ }
        reject(new Error(`Timed out connecting to ${url}`));
      }
    }, 9000);

    client.on('connect', () => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        resolve(client);
      }
    });

    client.on('error', (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        try { client.end(true); } catch { /* ignore */ }
        reject(err instanceof Error ? err : new Error(String(err || 'Relay error')));
      }
    });
  });
}

export class UniversalMultiplayer {
  /**
   * @param {{
   *   sendWorker: (payload: object) => Promise<any>,
   *   getRules: () => object,
   *   onRulesSync: (rules: object) => void,
   *   onSnapshot: (snap: object, meta: { handNumber: number, totals: number[], seatNames: string[], seatMeta: object[], lastEvent?: string, ms?: number }) => void,
   *   onLobbyChange: (lobby: object) => void,
   *   onStatus: (msg: string) => void,
   *   onError: (msg: string) => void,
   * }} callbacks
   */
  constructor(callbacks) {
    this.cb = callbacks;
    this.mode = 'solo'; // 'solo' | 'host' | 'guest'
    this.client = null;
    this.brokerIdx = 0;
    this.roomCode = '';
    this.mySeat = 0;
    this.started = false;
    this.handNumber = 0;
    this.sessionTotals = [0, 0, 0, 0];
    this.handScored = false;
    this.clientId = getOrCreateClientId();
    this.hostQueue = Promise.resolve();
    this.botLoopToken = 0;
    this.seats = this._defaultSeats('Host', true);
  }

  _defaultSeats(hostName, useSolver) {
    const used = new Set([hostName.toLowerCase()]);
    return [0, 1, 2, 3].map((i) => ({
      seat: i,
      is_human: i === 0,
      name: i === 0 ? hostName : null,
      bot_name: pickUniqueBotName(used),
      clientId: i === 0 ? 'HOST' : null,
      connected: i === 0,
      use_solver: Boolean(useSolver),
    }));
  }

  _tHost() { return `${TOPIC_ROOT}/${this.roomCode}/to-host`; }
  _tBcast() { return `${TOPIC_ROOT}/${this.roomCode}/broadcast`; }
  _tGuest(cid) { return `${TOPIC_ROOT}/${this.roomCode}/to/${cid}`; }

  _pub(topic, obj) {
    if (!this.client || !this.client.connected) return;
    this.client.publish(topic, JSON.stringify(obj), { qos: 1 });
  }

  getInviteUrl() {
    const url = new URL(window.location.href);
    url.searchParams.set('room', this.roomCode);
    if (this.brokerIdx > 0) url.searchParams.set('b', String(this.brokerIdx));
    else url.searchParams.delete('b');
    return url.toString();
  }

  _activeSeatCount() {
    return Math.max(2, Math.min(4, Number(this.cb.getRules()?.num_players || 4)));
  }

  _seatSummary() {
    const np = this._activeSeatCount();
    return this.seats.slice(0, np).map((s) => ({
      seat: s.seat,
      is_human: s.is_human,
      name: s.name,
      bot_name: s.bot_name,
      connected: s.connected,
      use_solver: s.use_solver,
    }));
  }

  _displayNames() {
    const np = this._activeSeatCount();
    return this.seats.slice(0, np).map((s) => {
      if (s.is_human) return s.name || `Friend ${s.seat + 1}`;
      return `${s.bot_name} (${s.use_solver ? 'R16+' : 'R16'})`;
    });
  }

  _enqueueHost(fn) {
    this.hostQueue = this.hostQueue.then(fn).catch((err) => {
      this.cb.onError?.(err instanceof Error ? err.message : String(err));
    });
    return this.hostQueue;
  }

  async _syncSeatsToWasm() {
    await this.cb.sendWorker({
      type: 'set_seats',
      isHuman: this.seats.map((s) => s.is_human),
      botSolver: this.seats.map((s) => s.use_solver),
      viewerSeat: 0,
    });
  }

  _broadcastLobby() {
    const payload = {
      type: 'lobby',
      roomCode: this.roomCode,
      started: this.started,
      rules: this.cb.getRules(),
      seats: this._seatSummary(),
      handNumber: this.handNumber,
      totals: this.sessionTotals.slice(0, this._activeSeatCount()),
    };
    this._pub(this._tBcast(), payload);
    this.cb.onLobbyChange?.(payload);
  }

  async _broadcastState(lastEvent = '', ms = null, overrideTrickFinished = null) {
    const np = this._activeSeatCount();
    const names = this._displayNames();
    const seatMeta = this._seatSummary();

    const hostRes = await this.cb.sendWorker({ type: 'state_for', seat: 0 });
    const hostSnap = hostRes.state;
    if (overrideTrickFinished !== null) hostSnap.trick_just_finished = overrideTrickFinished;

    if (hostSnap.done && !this.handScored && hostSnap.breakdown) {
      this.handScored = true;
      for (let p = 0; p < np; p++) this.sessionTotals[p] += hostSnap.breakdown.total_raw[p];
    }

    const sharedMeta = {
      handNumber: this.handNumber,
      totals: this.sessionTotals.slice(0, np),
      seatNames: names,
      seatMeta,
      lastEvent,
      ms,
    };

    this.cb.onSnapshot(hostSnap, sharedMeta);

    for (let seat = 1; seat < np; seat++) {
      const s = this.seats[seat];
      if (s.is_human && s.connected && s.clientId) {
        const gRes = await this.cb.sendWorker({ type: 'state_for', seat });
        const gSnap = gRes.state;
        if (overrideTrickFinished !== null) gSnap.trick_just_finished = overrideTrickFinished;
        this._pub(this._tGuest(s.clientId), {
          type: 'state',
          seat,
          snap: gSnap,
          meta: sharedMeta,
        });
      }
    }
    return hostSnap;
  }

  async _runBotLoop(token) {
    while (this.mode === 'host' && this.started && token === this.botLoopToken) {
      const cur = (await this.cb.sendWorker({ type: 'state_for', seat: 0 })).state;
      if (cur.done) break;
      const isBotBid = cur.phase === 2 && !cur.current_player_is_human;
      const isBotPlay = cur.phase === 0 && !cur.current_player_is_human;
      if (!isBotBid && !isBotPlay) break;

      await new Promise((r) => setTimeout(r, 260));
      if (this.mode !== 'host' || token !== this.botLoopToken) return;

      const stepRes = await this.cb.sendWorker({ type: 'step_bot' });
      if (this.mode !== 'host' || token !== this.botLoopToken) return;

      const st = stepRes.state;
      const names = this._displayNames();
      const who = names[st.acted_seat] || `Seat ${st.acted_seat + 1}`;
      const evTxt = st.acted_phase === 2
        ? `${who} bid ${st.action}`
        : `${who} played card:${st.action}${st.used_solver ? ' [Max^n]' : ''}`;

      const snap = await this._broadcastState(evTxt, stepRes.ms, Boolean(st.trick_just_finished));
      if (snap.trick_just_finished) {
        await new Promise((r) => setTimeout(r, 950));
        if (this.mode !== 'host' || token !== this.botLoopToken) return;
        await this._broadcastState('', null, false);
        if (snap.done) break;
      }
    }
  }

  async createRoom(hostName, useSolver = true) {
    this.leave();
    this.cb.onStatus?.('Connecting to secure WebSocket relay...');
    const mqtt = await loadMqtt();
    this.roomCode = generateRoomCode(6);
    this.mode = 'host';
    this.mySeat = 0;
    this.started = false;
    this.handNumber = 0;
    this.sessionTotals = [0, 0, 0, 0];
    this.handScored = false;
    this.seats = this._defaultSeats(sanitizeName(hostName, 'Host'), useSolver);

    const will = {
      topic: this._tBcast(),
      payload: JSON.stringify({ type: 'host_closed' }),
      qos: 1,
      retain: false,
    };

    let client = null;
    let lastErr = null;
    for (let i = 0; i < BROKERS.length; i++) {
      try {
        client = await connectBroker(mqtt, BROKERS[i], this.clientId, will);
        this.brokerIdx = i;
        break;
      } catch (err) {
        lastErr = err;
      }
    }
    if (!client) {
      this.mode = 'solo';
      throw lastErr || new Error('Could not connect to multiplayer relay');
    }

    this.client = client;
    await new Promise((resolve, reject) => {
      client.subscribe(this._tHost(), { qos: 1 }, (err) => (err ? reject(err) : resolve()));
    });

    client.on('message', (_topic, payload) => {
      let msg;
      try { msg = JSON.parse(payload.toString()); } catch { return; }
      this._onHostMessage(msg);
    });

    await this._syncSeatsToWasm();
    this._broadcastLobby();
    this.cb.onStatus?.(`Room ${this.roomCode} ready — share the invite link!`);
    return { roomCode: this.roomCode, inviteUrl: this.getInviteUrl() };
  }

  _onHostMessage(msg) {
    if (this.mode !== 'host' || !msg || !msg.type) return;
    const cid = String(msg.clientId || '');
    if (!cid) return;
    const np = this._activeSeatCount();

    if (msg.type === 'join') {
      const name = sanitizeName(msg.name, 'Friend');
      let seatObj = this.seats.slice(0, np).find((s) => s.clientId === cid);
      if (seatObj) {
        seatObj.connected = true;
        seatObj.name = name;
      } else {
        seatObj = this.seats.slice(1, np).find((s) => !s.is_human);
        if (!seatObj) {
          this._pub(this._tGuest(cid), { type: 'rejected', reason: `Table is full (${np}/${np} humans).` });
          return;
        }
        seatObj.is_human = true;
        seatObj.name = name;
        seatObj.clientId = cid;
        seatObj.connected = true;
      }

      this._enqueueHost(async () => {
        await this._syncSeatsToWasm();
        this._pub(this._tGuest(cid), {
          type: 'welcome',
          seat: seatObj.seat,
          roomCode: this.roomCode,
          started: this.started,
          rules: this.cb.getRules(),
          seats: this._seatSummary(),
        });
        this._broadcastLobby();
        this.cb.onStatus?.(`${seatObj.name} joined Seat ${seatObj.seat + 1}!`);
        if (this.started) {
          await this._broadcastState(`${seatObj.name} joined the table`);
        }
      });
      return;
    }

    if (msg.type === 'leave') {
      const seatObj = this.seats.find((s) => s.clientId === cid);
      if (!seatObj) return;
      seatObj.connected = false;
      this.cb.onStatus?.(`${seatObj.name || 'Friend'} disconnected (click "Bot Takeover" to continue).`);
      this._broadcastLobby();
      return;
    }

    if (msg.type === 'pass' || msg.type === 'bid' || msg.type === 'play') {
      const seatObj = this.seats.slice(0, np).find((s) => s.clientId === cid && s.is_human);
      if (!seatObj) return;
      if (msg.type === 'pass') this.submitPass(msg.cards, seatObj.seat);
      else if (msg.type === 'bid') this.submitBid(msg.bid, seatObj.seat);
      else this.submitPlay(msg.card, seatObj.seat);
    }
  }

  async joinRoom(roomCode, guestName, preferredBroker = 0) {
    this.leave();
    const code = String(roomCode || '').trim().toUpperCase().replace(/[^A-Z0-9]/g, '');
    if (code.length < 4) throw new Error('Enter a valid room code');
    this.cb.onStatus?.(`Connecting to room ${code}...`);
    const mqtt = await loadMqtt();
    this.roomCode = code;
    this.mode = 'guest';
    this.started = false;

    const order = preferredBroker === 1 ? [1, 0] : [0, 1];
    let client = null;
    let lastErr = null;
    const will = {
      topic: this._tHost(),
      payload: JSON.stringify({ type: 'leave', clientId: this.clientId }),
      qos: 1,
      retain: false,
    };

    for (const idx of order) {
      try {
        client = await connectBroker(mqtt, BROKERS[idx], this.clientId, will);
        this.brokerIdx = idx;
        break;
      } catch (err) {
        lastErr = err;
      }
    }
    if (!client) {
      this.mode = 'solo';
      throw lastErr || new Error('Could not connect to multiplayer relay');
    }

    this.client = client;
    await new Promise((resolve, reject) => {
      client.subscribe([this._tBcast(), this._tGuest(this.clientId)], { qos: 1 }, (err) => (err ? reject(err) : resolve()));
    });

    const cleanName = sanitizeName(guestName, 'Friend');
    const welcome = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`Room ${code} did not respond. Check the code or ask the host to create a room.`)), 8000);
      const onMsg = (_topic, payload) => {
        let msg;
        try { msg = JSON.parse(payload.toString()); } catch { return; }
        if (msg.type === 'welcome') {
          clearTimeout(timer);
          this.mySeat = msg.seat;
          this.started = Boolean(msg.started);
          if (msg.rules) this.cb.onRulesSync?.(msg.rules);
          this.cb.onLobbyChange?.({
            type: 'lobby', roomCode: this.roomCode, started: this.started,
            rules: msg.rules, seats: msg.seats,
          });
          resolve(msg);
        } else if (msg.type === 'rejected') {
          clearTimeout(timer);
          reject(new Error(msg.reason || 'Join rejected'));
        }
      };
      client.on('message', onMsg);
      this._pub(this._tHost(), { type: 'join', clientId: this.clientId, name: cleanName });
    });

    client.on('message', (_topic, payload) => {
      let msg;
      try { msg = JSON.parse(payload.toString()); } catch { return; }
      if (msg.type === 'lobby') {
        this.started = Boolean(msg.started);
        if (msg.rules) this.cb.onRulesSync?.(msg.rules);
        this.cb.onLobbyChange?.(msg);
      } else if (msg.type === 'state') {
        this.mySeat = msg.seat;
        this.started = true;
        this.cb.onSnapshot(msg.snap, msg.meta);
      } else if (msg.type === 'host_closed') {
        this.cb.onError?.('The host closed the room.');
        this.leave();
      }
    });

    this.cb.onStatus?.(`Joined room ${code} as Seat ${welcome.seat + 1}!`);
    return welcome;
  }

  /* ---- Host Lobby & Table Controls ---- */

  swapSeats(seatA, seatB) {
    if (this.mode !== 'host') return;
    const np = this._activeSeatCount();
    if (seatA < 0 || seatB < 0 || seatA >= np || seatB >= np || seatA === seatB) return;
    if (seatA === 0 || seatB === 0) return; // keep Host anchored at Seat 0
    const tmp = { ...this.seats[seatA], seat: seatB };
    this.seats[seatA] = { ...this.seats[seatB], seat: seatA };
    this.seats[seatB] = tmp;
    this._enqueueHost(async () => {
      await this._syncSeatsToWasm();
      this._broadcastLobby();
      if (this.started) await this._broadcastState('Seats updated');
    });
  }

  toggleBotSolver(seat, useSolver) {
    if (this.mode !== 'host') return;
    const s = this.seats[seat];
    if (!s || s.is_human) return;
    s.use_solver = Boolean(useSolver);
    this._enqueueHost(async () => {
      await this._syncSeatsToWasm();
      this._broadcastLobby();
    });
  }

  takeOverWithBot(seat) {
    if (this.mode !== 'host' || seat <= 0 || seat >= 4) return;
    const s = this.seats[seat];
    if (!s || !s.is_human) return;
    s.is_human = false;
    s.clientId = null;
    s.name = null;
    s.connected = false;
    this._enqueueHost(async () => {
      await this._syncSeatsToWasm();
      this._broadcastLobby();
      if (this.started) {
        const tok = ++this.botLoopToken;
        await this._broadcastState(`${s.bot_name} (R16) took over Seat ${seat + 1}`);
        await this._runBotLoop(tok);
      }
    });
  }

  onRulesChanged(resetStandings = true) {
    if (this.mode !== 'host') return;
    const np = this._activeSeatCount();
    // Ensure any human seated beyond np (e.g., switching 4P -> 2P) is cleanly notified
    for (let i = np; i < 4; i++) {
      if (this.seats[i].is_human) {
        this.seats[i].is_human = false;
        this.seats[i].clientId = null;
        this.seats[i].name = null;
        this.seats[i].connected = false;
      }
    }
    if (resetStandings) {
      this.sessionTotals = [0, 0, 0, 0];
      this.handNumber = 0;
    }
    this._broadcastLobby();
    if (this.started) {
      this.startNewHand();
    }
  }

  startNewHand() {
    if (this.mode !== 'host') return;
    this.started = true;
    this.handNumber++;
    this.handScored = false;
    const tok = ++this.botLoopToken;
    this._enqueueHost(async () => {
      await this._syncSeatsToWasm();
      const rules = this.cb.getRules();
      const starter = (this.handNumber - 1) % rules.num_players;
      await this.cb.sendWorker({
        type: 'new_hand',
        rules,
        starter,
        viewerSeat: 0,
      });
      this._broadcastLobby();
      await this._broadcastState(`Hand #${this.handNumber} dealt (${rules.title})`);
      await this._runBotLoop(tok);
    });
  }

  submitPass(cards, explicitSeat = null) {
    if (this.mode === 'guest') {
      this._pub(this._tHost(), { type: 'pass', clientId: this.clientId, cards });
      return;
    }
    const seat = explicitSeat ?? 0;
    const tok = ++this.botLoopToken;
    this._enqueueHost(async () => {
      const res = await this.cb.sendWorker({ type: 'submit_pass', seat, cards });
      const who = this._displayNames()[seat];
      const msg = res.state.phase === 1
        ? `${who} locked in pass`
        : `${who} passed — all cards swapped!`;
      await this._broadcastState(msg, res.ms);
      await this._runBotLoop(tok);
    });
  }

  submitBid(bid, explicitSeat = null) {
    if (this.mode === 'guest') {
      this._pub(this._tHost(), { type: 'bid', clientId: this.clientId, bid });
      return;
    }
    const seat = explicitSeat ?? 0;
    const tok = ++this.botLoopToken;
    this._enqueueHost(async () => {
      await this.cb.sendWorker({ type: 'submit_bid', seat, bid });
      const who = this._displayNames()[seat];
      await this._broadcastState(`${who} bid ${bid}`);
      await this._runBotLoop(tok);
    });
  }

  submitPlay(card, explicitSeat = null) {
    if (this.mode === 'guest') {
      this._pub(this._tHost(), { type: 'play', clientId: this.clientId, card });
      return;
    }
    const seat = explicitSeat ?? 0;
    const tok = ++this.botLoopToken;
    this._enqueueHost(async () => {
      const res = await this.cb.sendWorker({ type: 'submit_play', seat, card });
      const who = this._displayNames()[seat];
      const snap = await this._broadcastState(
        `${who} played card:${card}`,
        null,
        Boolean(res.state.trick_just_finished)
      );
      if (snap.trick_just_finished) {
        await new Promise((r) => setTimeout(r, 950));
        if (this.mode !== 'host' || tok !== this.botLoopToken) return;
        await this._broadcastState('', null, false);
      }
      if (!snap.done) await this._runBotLoop(tok);
    });
  }

  leave() {
    this.botLoopToken++;
    if (this.client) {
      if (this.mode === 'host') {
        this._pub(this._tBcast(), { type: 'host_closed' });
      } else if (this.mode === 'guest') {
        this._pub(this._tHost(), { type: 'leave', clientId: this.clientId });
      }
      try { this.client.end(true); } catch { /* ignore */ }
      this.client = null;
    }
    this.mode = 'solo';
    this.roomCode = '';
    this.mySeat = 0;
    this.started = false;
    this.cb.onLobbyChange?.({ type: 'lobby', roomCode: '', started: false, seats: [] });
  }
}
