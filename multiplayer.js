/* Live Turn-Based Multiplayer over Secure WebSockets (MQTT-over-WSS Relay)
 *
 * - Replaces STUN-only WebRTC so connections work reliably across VPNs,
 *   mobile 4G/5G carrier NATs, university Wi-Fi, Safari, Opera, Chrome, and Firefox.
 * - Host-authoritative: Host runs the Wasm engine + AI bots locally and publishes
 *   each guest's rotated, privacy-filtered snapshot to that guest's private 128-bit topic.
 * - Supports 1–4 humans + independently swappable AI bots per seat + seat reordering.
 */

const TOPIC_ROOT = "hearts-ai-gz/v1";
const CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const BROKERS = [
  "wss://broker.emqx.io:8084/mqtt",
  "wss://test.mosquitto.org:8081/mqtt",
];
const BOT_NAME_POOL = [
  "Linda", "Jeff", "Milo", "Cleo", "Oscar", "Nora", "Felix", "Ruby",
  "Bruno", "Clara", "Hugo", "Vera", "Sam", "Maya", "Leo", "Iris",
  "Walter", "Grace", "Theo", "Zoe",
];
const SHORT_BOT_LABELS = {
  random: "L0 Random",
  dumb: "L1a Dumb",
  smart_v2: "L1b Smart V2",
  mc: "L2 Flat MC",
  mc_dumb: "L2+ Flat MC",
  ismcts_2k: "L3 IS-MCTS",
  l3_gm_boss: "L3-GM Boss",
  nnue_4k: "L4 NNUE",
  v2c_solo: "L5 v2c Solo",
  v2c_fast: "L6 v2c Fast",
  v2c_eq8k: "L6+ v2c Strong",
  v2c_boss: "L6 Boss v2c",
  v3_solo: "L5 v3 Solo",
  v3_fast: "L6 v3 Fast",
  v3_eq8k: "L6+ v3 Strong",
  v3_boss: "L6 Boss v3",
};

function pickUniqueBotName(usedLowerSet) {
  const avail = BOT_NAME_POOL.filter((n) => !usedLowerSet.has(n.toLowerCase()));
  const pool = avail.length > 0 ? avail : BOT_NAME_POOL;
  const bytes = new Uint32Array(1);
  crypto.getRandomValues(bytes);
  const chosen = pool[bytes[0] % pool.length];
  usedLowerSet.add(chosen.toLowerCase());
  return chosen;
}

let mqttPromise = null;

async function loadMqtt() {
  if (!mqttPromise) {
    mqttPromise = (async () => {
      try {
        const mod = await import("https://cdn.jsdelivr.net/npm/mqtt@5.10.3/dist/mqtt.esm.js");
        return mod.default || mod;
      } catch {
        const mod = await import("https://unpkg.com/mqtt@5.10.3/dist/mqtt.esm.js");
        return mod.default || mod;
      }
    })();
  }
  return mqttPromise;
}

export function generateRoomCode(len = 6) {
  const bytes = new Uint8Array(len);
  crypto.getRandomValues(bytes);
  let out = "";
  for (let i = 0; i < len; i++) {
    out += CODE_ALPHABET[bytes[i] % CODE_ALPHABET.length];
  }
  return out;
}

export function getOrCreateClientId() {
  try {
    let id = sessionStorage.getItem("hearts_ai_client_id");
    if (!id) {
      id = crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now();
      sessionStorage.setItem("hearts_ai_client_id", id);
    }
    return id;
  } catch {
    return String(Math.random()).slice(2) + Date.now();
  }
}

export function sanitizeName(raw, fallback) {
  const cleaned = String(raw || "").replace(/[\r\n\t]+/g, " ").trim().slice(0, 24);
  return cleaned || fallback;
}

function connectBroker(mqtt, url, clientId, will) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const client = mqtt.connect(url, {
      clientId: `hai_${clientId.replace(/[^a-zA-Z0-9]/g, "").slice(0, 14)}_${Math.random().toString(36).slice(2, 6)}`,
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
        reject(new Error(`Timed out connecting to relay ${url}`));
      }
    }, 9000);

    client.on("connect", () => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        resolve(client);
      }
    });

    client.on("error", (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        try { client.end(true); } catch { /* ignore */ }
        reject(err instanceof Error ? err : new Error(String(err || "Relay error")));
      }
    });
  });
}

export class HeartsMultiplayer {
  constructor(callbacks) {
    this.cb = callbacks; // { api, onSnapshot, onLobbyChange, onStatus, onError }
    this.mode = "solo"; // "solo" | "host" | "guest"
    this.client = null;
    this.brokerIdx = 0;
    this.roomCode = "";
    this.mySeat = 0;
    this.started = false;
    this.clientId = getOrCreateClientId();
    this.hostQueue = Promise.resolve();
    this.botLoopToken = 0;
    this.botKey = "v3_boss";
    this.seats = [0, 1, 2, 3].map((i) => ({
      seat: i,
      is_human: i === 0,
      name: i === 0 ? "You" : null,
      clientId: i === 0 ? "HOST" : null,
      connected: i === 0,
      bot_key: "v3_boss",
    }));
  }

  _topicHost() {
    return `${TOPIC_ROOT}/${this.roomCode}/to-host`;
  }

  _topicBroadcast() {
    return `${TOPIC_ROOT}/${this.roomCode}/broadcast`;
  }

  _topicGuest(cid) {
    return `${TOPIC_ROOT}/${this.roomCode}/to/${cid}`;
  }

  _pub(topic, obj) {
    if (!this.client || !this.client.connected) return;
    this.client.publish(topic, JSON.stringify(obj), { qos: 1 });
  }

  getInviteUrl() {
    const url = new URL(window.location.href);
    url.searchParams.set("room", this.roomCode);
    if (this.brokerIdx > 0) url.searchParams.set("b", String(this.brokerIdx));
    else url.searchParams.delete("b");
    return url.toString();
  }

  _seatSummary() {
    return this.seats.map((s) => ({
      seat: s.seat,
      is_human: s.is_human,
      name: s.name,
      bot_name: s.bot_name || null,
      connected: s.connected,
      bot_key: s.bot_key,
    }));
  }

  _shortDisplayName(cfg) {
    if (!cfg) return "Player";
    if (cfg.is_human) return cfg.name || "Friend";
    return cfg.bot_name || "Bot";
  }

  _overlayNames(snap, viewerSeat) {
    const names = [...snap.names];
    for (let rel = 0; rel < 4; rel++) {
      const absSeat = (viewerSeat + rel) & 3;
      const cfg = this.seats[absSeat];
      if (!cfg) continue;
      if (rel === 0) {
        names[0] = cfg.name ? `${cfg.name} (You)` : "You";
      } else if (cfg.is_human) {
        const tag = cfg.connected ? "" : " · offline";
        names[rel] = `${cfg.name || "Friend"}${tag}`;
      } else {
        const bName = cfg.bot_name || `Bot ${absSeat + 1}`;
        const bTag = SHORT_BOT_LABELS[cfg.bot_key] || cfg.bot_key || "AI";
        names[rel] = `${bName} (${bTag})`;
      }
    }
    snap.names = names;
    if (snap.passed_to !== null && snap.passed_to !== undefined) {
      const targetAbs = (viewerSeat + snap.passed_to) & 3;
      const targetCfg = this.seats[targetAbs];
      if (targetCfg) {
        snap.passed_to_name = this._shortDisplayName(targetCfg);
      }
    }
    if (snap.completed_hand_log) {
      snap.completed_hand_log.seat_names = this.seats.map((s) =>
        s.is_human
          ? (s.name || `Seat ${s.seat + 1}`)
          : `${s.bot_name || "Bot"} (${SHORT_BOT_LABELS[s.bot_key] || s.bot_key})`
      );
    }
    return snap;
  }

  _enqueueHost(fn) {
    this.hostQueue = this.hostQueue.then(fn).catch((err) => {
      this.cb.onError?.(err instanceof Error ? err.message : String(err));
    });
    return this.hostQueue;
  }

  async _syncSeatsToWasm() {
    await this.cb.api("/api/set_seats", {
      seats: this.seats.map((s) => ({
        is_human: s.is_human,
        bot_key: s.bot_key || this.botKey,
      })),
    });
  }

  async _broadcastState(trickJustFinished = false) {
    const hostSnap = this._overlayNames(
      await this.cb.api("/api/state_for", { seat: 0, trick_just_finished: trickJustFinished }),
      0
    );
    this.cb.onSnapshot(hostSnap);

    for (let seat = 1; seat < 4; seat++) {
      const s = this.seats[seat];
      if (s.is_human && s.connected && s.clientId) {
        const guestSnap = this._overlayNames(
          await this.cb.api("/api/state_for", { seat, trick_just_finished: trickJustFinished }),
          seat
        );
        this._pub(this._topicGuest(s.clientId), { type: "state", seat, snap: guestSnap });
      }
    }
    return hostSnap;
  }

  _broadcastLobby() {
    const payload = {
      type: "lobby",
      roomCode: this.roomCode,
      botKey: this.botKey,
      started: this.started,
      seats: this._seatSummary(),
    };
    this._pub(this._topicBroadcast(), payload);
    this.cb.onLobbyChange?.(payload);
  }

  async _runBotLoop(token) {
    while (this.mode === "host" && this.started && token === this.botLoopToken) {
      const cur = await this.cb.api("/api/state_for", { seat: 0, trick_just_finished: false });
      if (cur.done || cur.phase !== "play" || cur.current_player_is_human) {
        break;
      }
      await new Promise((r) => setTimeout(r, 340));
      if (this.mode !== "host" || token !== this.botLoopToken) return;

      const after = await this.cb.api("/api/bot_step", {});
      if (this.mode !== "host" || token !== this.botLoopToken) return;

      const snap = await this._broadcastState(Boolean(after.trick_just_finished));
      if (snap.trick_just_finished) {
        await new Promise((r) => setTimeout(r, 1080));
        if (this.mode !== "host" || token !== this.botLoopToken) return;
        if (snap.done) break;
      }
    }
  }

  async createRoom(hostName, botKey = "v3_boss") {
    this.leave();
    this.cb.onStatus?.("Connecting to secure WebSocket relay...");
    const mqtt = await loadMqtt();
    this.roomCode = generateRoomCode(6);
    this.mode = "host";
    this.mySeat = 0;
    this.started = false;
    this.botKey = botKey;
    const cleanHost = sanitizeName(hostName, "Host");
    const usedNames = new Set([cleanHost.toLowerCase()]);

    this.seats = [0, 1, 2, 3].map((i) => ({
      seat: i,
      is_human: i === 0,
      name: i === 0 ? cleanHost : null,
      bot_name: pickUniqueBotName(usedNames),
      clientId: i === 0 ? "HOST" : null,
      connected: i === 0,
      bot_key: botKey,
    }));

    const will = {
      topic: this._topicBroadcast(),
      payload: JSON.stringify({ type: "host_closed" }),
      qos: 1,
      retain: false,
    };

    let client = null;
    let lastErr = null;
    for (let idx = 0; idx < BROKERS.length; idx++) {
      try {
        client = await connectBroker(mqtt, BROKERS[idx], this.clientId, will);
        this.brokerIdx = idx;
        break;
      } catch (err) {
        lastErr = err;
      }
    }
    if (!client) {
      this.mode = "solo";
      throw lastErr || new Error("Could not reach any WebSocket relay server.");
    }

    this.client = client;
    await new Promise((resolve, reject) => {
      client.subscribe(this._topicHost(), { qos: 1 }, (err) => {
        if (err) reject(err);
        else resolve();
      });
    });

    client.on("message", (_topic, payloadBuf) => {
      let msg;
      try {
        msg = JSON.parse(payloadBuf.toString());
      } catch {
        return;
      }
      if (!msg || typeof msg !== "object") return;
      this._handleHostMessage(msg);
    });

    await this._syncSeatsToWasm();
    this.cb.onStatus?.(`Room ${this.roomCode} ready — share the invite link!`);
    this._broadcastLobby();
    return this.roomCode;
  }

  _handleHostMessage(msg) {
    const cid = String(msg.clientId || "");
    if (!cid) return;

    if (msg.type === "hello") {
      this._enqueueHost(async () => {
        const guestName = sanitizeName(msg.name, "Friend");
        let seat = this.seats.findIndex((s) => s.seat > 0 && s.is_human && s.clientId === cid);
        if (seat === -1) {
          seat = this.seats.findIndex((s) => s.seat > 0 && !s.is_human);
        }
        if (seat === -1) {
          seat = this.seats.findIndex((s) => s.seat > 0 && s.is_human && !s.connected);
        }
        if (seat === -1) {
          this._pub(this._topicGuest(cid), {
            type: "error",
            message: "Room is full (all 4 seats are human players).",
          });
          return;
        }

        const prevBotKey = this.seats[seat]?.bot_key || this.botKey;
        const prevBotName = this.seats[seat]?.bot_name || null;
        this.seats[seat] = {
          seat,
          is_human: true,
          name: guestName,
          bot_name: prevBotName,
          clientId: cid,
          connected: true,
          bot_key: prevBotKey,
        };
        // Avoid colliding with any existing bot's name if a friend shares it
        const used = new Set(
          this.seats.flatMap((s) => [s.name, s.is_human ? null : s.bot_name]).filter(Boolean).map((n) => n.toLowerCase())
        );
        for (const s of this.seats) {
          if (!s.is_human && s.bot_name && s.bot_name.toLowerCase() === guestName.toLowerCase()) {
            s.bot_name = pickUniqueBotName(used);
          }
        }

        await this._syncSeatsToWasm();
        this._pub(this._topicGuest(cid), {
          type: "welcome",
          seat,
          roomCode: this.roomCode,
          started: this.started,
          seats: this._seatSummary(),
        });
        this._broadcastLobby();
        if (this.started) {
          await this._broadcastState(false);
        }
      });
    } else if (msg.type === "bye") {
      this._enqueueHost(async () => {
        const seat = this.seats.findIndex((s) => s.seat > 0 && s.is_human && s.clientId === cid);
        if (seat > 0) {
          this.seats[seat].connected = false;
          this._broadcastLobby();
          if (this.started) {
            await this._broadcastState(false);
          }
        }
      });
    } else if (msg.type === "pass") {
      this._enqueueHost(async () => {
        const seat = this.seats.findIndex((s) => s.seat > 0 && s.is_human && s.clientId === cid);
        if (seat <= 0 || !this.started || !Array.isArray(msg.cards) || msg.cards.length !== 3) return;
        await this.cb.api("/api/pass_for", { seat, cards: msg.cards });
        const snap = await this._broadcastState(false);
        if (snap.phase === "play") {
          const tok = ++this.botLoopToken;
          await this._runBotLoop(tok);
        }
      });
    } else if (msg.type === "play") {
      this._enqueueHost(async () => {
        const seat = this.seats.findIndex((s) => s.seat > 0 && s.is_human && s.clientId === cid);
        if (seat <= 0 || !this.started || typeof msg.card !== "number") return;
        const res = await this.cb.api("/api/play_for", { seat, card: msg.card });
        const snap = await this._broadcastState(Boolean(res.trick_just_finished));
        if (snap.trick_just_finished) {
          await new Promise((r) => setTimeout(r, 1080));
          if (snap.done) return;
        }
        const tok = ++this.botLoopToken;
        await this._runBotLoop(tok);
      });
    }
  }

  async setBotDifficulty(botKey) {
    this.botKey = botKey;
    for (const s of this.seats) {
      if (!s.is_human) s.bot_key = botKey;
    }
    if (this.mode === "host") {
      await this._enqueueHost(async () => {
        await this._syncSeatsToWasm();
        this._broadcastLobby();
        if (this.started) {
          await this._broadcastState(false);
        }
      });
    }
  }

  async setSeatBot(seat, botKey) {
    if (this.mode !== "host" || seat <= 0 || seat >= 4) return;
    await this._enqueueHost(async () => {
      if (this.seats[seat].is_human) return;
      this.seats[seat].bot_key = botKey;
      await this._syncSeatsToWasm();
      this._broadcastLobby();
      if (this.started) {
        await this._broadcastState(false);
      }
    });
  }

  async swapSeats(seatA, seatB) {
    if (this.mode !== "host" || this.started) return;
    if (seatA <= 0 || seatA >= 4 || seatB <= 0 || seatB >= 4 || seatA === seatB) return;
    await this._enqueueHost(async () => {
      const a = { ...this.seats[seatA], seat: seatB };
      const b = { ...this.seats[seatB], seat: seatA };
      this.seats[seatA] = b;
      this.seats[seatB] = a;
      await this._syncSeatsToWasm();
      for (let s = 1; s < 4; s++) {
        const cfg = this.seats[s];
        if (cfg.is_human && cfg.connected && cfg.clientId) {
          this._pub(this._topicGuest(cfg.clientId), {
            type: "seat_updated",
            seat: s,
            seats: this._seatSummary(),
          });
        }
      }
      this._broadcastLobby();
    });
  }

  async replaceSeatWithBot(seat) {
    if (this.mode !== "host" || seat <= 0 || seat >= 4) return;
    await this._enqueueHost(async () => {
      const oldCid = this.seats[seat]?.clientId;
      const botKey = this.seats[seat]?.bot_key || this.botKey;
      const used = new Set(
        this.seats.flatMap((s) => [s.name, s.bot_name]).filter(Boolean).map((n) => n.toLowerCase())
      );
      const botName = this.seats[seat]?.bot_name && !used.has(this.seats[seat].bot_name.toLowerCase())
        ? this.seats[seat].bot_name
        : pickUniqueBotName(used);
      this.seats[seat] = {
        seat,
        is_human: false,
        name: null,
        bot_name: botName,
        clientId: null,
        connected: false,
        bot_key: botKey,
      };
      if (oldCid) {
        this._pub(this._topicGuest(oldCid), {
          type: "error",
          message: "Host replaced your seat with an AI bot.",
        });
      }
      await this._syncSeatsToWasm();
      this._broadcastLobby();
      if (this.started) {
        const snap = await this._broadcastState(false);
        if (snap.phase === "play" && !snap.done) {
          const tok = ++this.botLoopToken;
          await this._runBotLoop(tok);
        }
      }
    });
  }

  async startOrDealHand(resetMatch = false) {
    if (this.mode !== "host") return;
    await this._enqueueHost(async () => {
      this.started = true;
      this.botLoopToken++;
      await this._syncSeatsToWasm();
      await this.cb.api("/api/new", { keep_seat_bots: true, reset_match: resetMatch });
      this._broadcastLobby();
      const snap = await this._broadcastState(false);
      if (snap.phase === "play") {
        const tok = ++this.botLoopToken;
        await this._runBotLoop(tok);
      }
    });
  }

  async submitPass(cards) {
    if (this.mode === "host") {
      await this._enqueueHost(async () => {
        await this.cb.api("/api/pass_for", { seat: 0, cards });
        const snap = await this._broadcastState(false);
        if (snap.phase === "play") {
          const tok = ++this.botLoopToken;
          await this._runBotLoop(tok);
        }
      });
    } else if (this.mode === "guest") {
      this._pub(this._topicHost(), { type: "pass", clientId: this.clientId, cards });
    }
  }

  async playCard(card) {
    if (this.mode === "host") {
      await this._enqueueHost(async () => {
        const res = await this.cb.api("/api/play_for", { seat: 0, card });
        const snap = await this._broadcastState(Boolean(res.trick_just_finished));
        if (snap.trick_just_finished) {
          await new Promise((r) => setTimeout(r, 1080));
          if (snap.done) return;
        }
        const tok = ++this.botLoopToken;
        await this._runBotLoop(tok);
      });
    } else if (this.mode === "guest") {
      this._pub(this._topicHost(), { type: "play", clientId: this.clientId, card });
    }
  }

  async joinRoom(rawCode, guestName, brokerIdx = 0) {
    this.leave();
    const code = String(rawCode || "").trim().toUpperCase().replace(/[^A-Z0-9]/g, "");
    if (!code) throw new Error("Please enter a valid room code.");

    this.cb.onStatus?.(`Connecting to room ${code}...`);
    const mqtt = await loadMqtt();
    this.mode = "guest";
    this.roomCode = code;
    this.brokerIdx = (brokerIdx >= 0 && brokerIdx < BROKERS.length) ? brokerIdx : 0;
    this.started = false;
    const cleanName = sanitizeName(guestName, "Friend");

    const will = {
      topic: this._topicHost(),
      payload: JSON.stringify({ type: "bye", clientId: this.clientId }),
      qos: 1,
      retain: false,
    };

    const client = await connectBroker(mqtt, BROKERS[this.brokerIdx], this.clientId, will);
    this.client = client;

    await new Promise((resolve, reject) => {
      client.subscribe([this._topicGuest(this.clientId), this._topicBroadcast()], { qos: 1 }, (err) => {
        if (err) reject(err);
        else resolve();
      });
    });

    return new Promise((resolve, reject) => {
      let settled = false;
      let retryCount = 0;

      const sendHello = () => {
        this._pub(this._topicHost(), {
          type: "hello",
          clientId: this.clientId,
          name: cleanName,
        });
      };

      const retryTimer = setInterval(() => {
        if (settled || this.mode !== "guest") {
          clearInterval(retryTimer);
          return;
        }
        retryCount++;
        if (retryCount >= 5) {
          clearInterval(retryTimer);
          settled = true;
          reject(new Error(`Room ${code} did not respond. Ask the Host to check that their room is open.`));
          return;
        }
        sendHello();
      }, 2500);

      client.on("message", (_topic, payloadBuf) => {
        let msg;
        try {
          msg = JSON.parse(payloadBuf.toString());
        } catch {
          return;
        }
        if (!msg || typeof msg !== "object") return;

        if (msg.type === "welcome") {
          clearInterval(retryTimer);
          this.mySeat = msg.seat;
          this.started = Boolean(msg.started);
          this.seats = msg.seats || this.seats;
          this.cb.onStatus?.(`Connected to room ${code} (Seat ${msg.seat + 1})`);
          this.cb.onLobbyChange?.({
            roomCode: code,
            started: this.started,
            seats: this.seats,
            mySeat: msg.seat,
          });
          if (!settled) {
            settled = true;
            resolve(msg);
          }
        } else if (msg.type === "seat_updated") {
          this.mySeat = msg.seat;
          this.seats = msg.seats || this.seats;
          this.cb.onStatus?.(`Moved to Seat ${msg.seat + 1}`);
          this.cb.onLobbyChange?.({
            roomCode: code,
            started: this.started,
            seats: this.seats,
            mySeat: msg.seat,
          });
        } else if (msg.type === "lobby") {
          this.started = Boolean(msg.started);
          this.seats = msg.seats || this.seats;
          this.cb.onLobbyChange?.({
            roomCode: code,
            started: this.started,
            seats: this.seats,
            mySeat: this.mySeat,
          });
        } else if (msg.type === "state" && msg.snap) {
          this.started = true;
          if (typeof msg.seat === "number") this.mySeat = msg.seat;
          this.cb.onSnapshot(msg.snap);
        } else if (msg.type === "host_closed") {
          this.cb.onError?.("Host closed the room.");
        } else if (msg.type === "error") {
          clearInterval(retryTimer);
          const em = msg.message || "Room rejected connection.";
          this.cb.onError?.(em);
          if (!settled) {
            settled = true;
            reject(new Error(em));
          }
        }
      });

      sendHello();
    });
  }

  leave() {
    this.botLoopToken++;
    if (this.client) {
      try {
        if (this.mode === "host") {
          this._pub(this._topicBroadcast(), { type: "host_closed" });
        } else if (this.mode === "guest") {
          this._pub(this._topicHost(), { type: "bye", clientId: this.clientId });
        }
        this.client.end(false);
      } catch {
        // ignore
      }
      this.client = null;
    }
    this.mode = "solo";
    this.roomCode = "";
    this.started = false;
    this.mySeat = 0;
    this.seats = [0, 1, 2, 3].map((i) => ({
      seat: i,
      is_human: i === 0,
      name: i === 0 ? "You" : null,
      clientId: i === 0 ? "HOST" : null,
      connected: i === 0,
      bot_key: this.botKey,
    }));
  }
}
