/* Peer-to-Peer WebRTC Multiplayer (Host-Authoritative via PeerJS)
 *
 * - Loaded lazily ONLY when the user clicks "Play With Friends" or opens ?room=XXXXXX.
 * - Host runs the Wasm engine + AI bots locally and sends every guest ONLY their
 *   own rotated, privacy-filtered seat snapshot (no opponent cards ever cross the wire).
 * - Supports 1–4 human players with bots automatically filling any remaining seats.
 */

const PEER_PREFIX = "hearts-ai-room-";
const CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const ICE_SERVERS = [
  { urls: "stun:stun.l.google.com:19302" },
  { urls: "stun:stun1.l.google.com:19302" },
  { urls: "stun:stun.cloudflare.com:3478" },
];

let peerJsPromise = null;

async function loadPeerClass() {
  if (!peerJsPromise) {
    peerJsPromise = (async () => {
      try {
        const mod = await import("https://esm.sh/peerjs@1.5.5");
        return mod.Peer || mod.default?.Peer || mod.default;
      } catch {
        const mod = await import("https://cdn.jsdelivr.net/npm/peerjs@1.5.5/+esm");
        return mod.Peer || mod.default?.Peer || mod.default;
      }
    })();
  }
  return peerJsPromise;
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

export class HeartsMultiplayer {
  constructor(callbacks) {
    this.cb = callbacks; // { api, onSnapshot, onLobbyChange, onStatus, onError }
    this.mode = "solo"; // "solo" | "host" | "guest"
    this.peer = null;
    this.roomCode = "";
    this.mySeat = 0;
    this.started = false;
    this.clientId = getOrCreateClientId();
    this.guestConn = null;
    this.hostConns = new Map(); // seat -> DataConnection
    this.hostQueue = Promise.resolve();
    this.botLoopToken = 0;
    this.botKey = "v2c_boss";
    this.seats = [0, 1, 2, 3].map((i) => ({
      seat: i,
      is_human: i === 0,
      name: i === 0 ? "You" : null,
      clientId: i === 0 ? "HOST" : null,
      connected: i === 0,
      bot_key: "v2c_boss",
    }));
  }

  getInviteUrl() {
    const url = new URL(window.location.href);
    url.searchParams.set("room", this.roomCode);
    return url.toString();
  }

  _seatSummary() {
    return this.seats.map((s) => ({
      seat: s.seat,
      is_human: s.is_human,
      name: s.name,
      connected: s.connected,
      bot_key: s.bot_key,
    }));
  }

  _overlayNames(snap, viewerSeat) {
    const relSeatNames = ["You", "West", "North", "East"];
    const names = [...snap.names];
    for (let rel = 0; rel < 4; rel++) {
      const absSeat = (viewerSeat + rel) & 3;
      const cfg = this.seats[absSeat];
      if (!cfg) continue;
      if (rel === 0) {
        names[0] = cfg.name ? `${cfg.name} (You)` : "You";
      } else if (cfg.is_human) {
        const tag = cfg.connected ? "" : " · offline";
        names[rel] = `${relSeatNames[rel]} (${cfg.name || "Friend"}${tag})`;
      }
    }
    snap.names = names;
    if (snap.passed_to !== null && snap.passed_to !== undefined) {
      const targetAbs = (viewerSeat + snap.passed_to) & 3;
      const targetCfg = this.seats[targetAbs];
      if (targetCfg && targetCfg.is_human && targetCfg.name) {
        snap.passed_to_name = `${relSeatNames[snap.passed_to]} (${targetCfg.name})`;
      }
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
      const conn = this.hostConns.get(seat);
      if (conn && conn.open && this.seats[seat].is_human) {
        const guestSnap = this._overlayNames(
          await this.cb.api("/api/state_for", { seat, trick_just_finished: trickJustFinished }),
          seat
        );
        conn.send({ type: "state", snap: guestSnap });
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
    for (const conn of this.hostConns.values()) {
      if (conn.open) conn.send(payload);
    }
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

  async createRoom(hostName, botKey = "v2c_boss") {
    this.leave();
    this.cb.onStatus?.("Connecting to WebRTC signaling server...");
    const Peer = await loadPeerClass();
    this.mode = "host";
    this.mySeat = 0;
    this.started = false;
    this.botKey = botKey;
    this.roomCode = generateRoomCode(6);
    const cleanHost = sanitizeName(hostName, "Host");

    this.seats = [0, 1, 2, 3].map((i) => ({
      seat: i,
      is_human: i === 0,
      name: i === 0 ? cleanHost : null,
      clientId: i === 0 ? "HOST" : null,
      connected: i === 0,
      bot_key: botKey,
    }));

    return new Promise((resolve, reject) => {
      const peer = new Peer(PEER_PREFIX + this.roomCode, {
        config: { iceServers: ICE_SERVERS },
      });
      this.peer = peer;
      let settled = false;

      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          reject(new Error("Timed out reaching PeerJS signaling server."));
        }
      }, 15000);

      peer.on("open", () => {
        clearTimeout(timer);
        if (!settled) {
          settled = true;
          this.cb.onStatus?.(`Room ${this.roomCode} ready — share the invite link!`);
          this._broadcastLobby();
          resolve(this.roomCode);
        }
      });

      peer.on("connection", (conn) => {
        this._attachHostConnection(conn);
      });

      peer.on("error", (err) => {
        clearTimeout(timer);
        const msg = err?.type === "unavailable-id"
          ? "Room code collision — please try creating a room again."
          : (err?.message || "WebRTC connection error");
        this.cb.onError?.(msg);
        if (!settled) {
          settled = true;
          reject(new Error(msg));
        }
      });
    });
  }

  _attachHostConnection(conn) {
    let assignedSeat = -1;

    conn.on("data", (msg) => {
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "hello") {
        this._enqueueHost(async () => {
          const guestName = sanitizeName(msg.name, "Friend");
          const cid = String(msg.clientId || "");

          // 1. Reclaim existing seat if same clientId reconnected
          let seat = this.seats.findIndex((s) => s.seat > 0 && s.is_human && s.clientId === cid);
          // 2. Otherwise claim first bot seat
          if (seat === -1) {
            seat = this.seats.findIndex((s) => s.seat > 0 && !s.is_human);
          }
          // 3. Otherwise claim any disconnected human seat
          if (seat === -1) {
            seat = this.seats.findIndex((s) => s.seat > 0 && s.is_human && !s.connected);
          }
          if (seat === -1) {
            conn.send({ type: "error", message: "Room is full (all 4 seats are human players)." });
            setTimeout(() => conn.close(), 200);
            return;
          }

          const oldConn = this.hostConns.get(seat);
          if (oldConn && oldConn !== conn && oldConn.open) {
            try { oldConn.close(); } catch { /* ignore */ }
          }

          assignedSeat = seat;
          this.hostConns.set(seat, conn);
          this.seats[seat] = {
            seat,
            is_human: true,
            name: guestName,
            clientId: cid,
            connected: true,
            bot_key: this.botKey,
          };

          await this._syncSeatsToWasm();
          conn.send({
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
      } else if (msg.type === "pass" && assignedSeat > 0) {
        this._enqueueHost(async () => {
          if (!this.started || !Array.isArray(msg.cards) || msg.cards.length !== 3) return;
          await this.cb.api("/api/pass_for", { seat: assignedSeat, cards: msg.cards });
          const snap = await this._broadcastState(false);
          if (snap.phase === "play") {
            const tok = ++this.botLoopToken;
            await this._runBotLoop(tok);
          }
        });
      } else if (msg.type === "play" && assignedSeat > 0) {
        this._enqueueHost(async () => {
          if (!this.started || typeof msg.card !== "number") return;
          const res = await this.cb.api("/api/play_for", { seat: assignedSeat, card: msg.card });
          const snap = await this._broadcastState(Boolean(res.trick_just_finished));
          if (snap.trick_just_finished) {
            await new Promise((r) => setTimeout(r, 1080));
            if (snap.done) return;
          }
          const tok = ++this.botLoopToken;
          await this._runBotLoop(tok);
        });
      }
    });

    const onDrop = () => {
      if (assignedSeat > 0 && this.hostConns.get(assignedSeat) === conn) {
        this.hostConns.delete(assignedSeat);
        if (this.seats[assignedSeat]) {
          this.seats[assignedSeat].connected = false;
        }
        this._broadcastLobby();
        if (this.started) {
          this._enqueueHost(() => this._broadcastState(false));
        }
      }
    };
    conn.on("close", onDrop);
    conn.on("error", onDrop);
  }

  async setBotDifficulty(botKey) {
    this.botKey = botKey;
    for (const s of this.seats) s.bot_key = botKey;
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

  async replaceSeatWithBot(seat) {
    if (this.mode !== "host" || seat <= 0 || seat >= 4) return;
    await this._enqueueHost(async () => {
      const conn = this.hostConns.get(seat);
      if (conn) {
        this.hostConns.delete(seat);
        try { conn.close(); } catch { /* ignore */ }
      }
      this.seats[seat] = {
        seat,
        is_human: false,
        name: null,
        clientId: null,
        connected: false,
        bot_key: this.botKey,
      };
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
      await this.cb.api("/api/new", { opponent: this.botKey, reset_match: resetMatch });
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
    } else if (this.mode === "guest" && this.guestConn?.open) {
      this.guestConn.send({ type: "pass", cards });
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
    } else if (this.mode === "guest" && this.guestConn?.open) {
      this.guestConn.send({ type: "play", card });
    }
  }

  async joinRoom(rawCode, guestName) {
    this.leave();
    const code = String(rawCode || "").trim().toUpperCase().replace(/[^A-Z0-9]/g, "");
    if (!code) throw new Error("Please enter a valid room code.");

    this.cb.onStatus?.(`Connecting to room ${code}...`);
    const Peer = await loadPeerClass();
    this.mode = "guest";
    this.roomCode = code;
    this.started = false;
    const cleanName = sanitizeName(guestName, "Friend");

    return new Promise((resolve, reject) => {
      const peer = new Peer(undefined, { config: { iceServers: ICE_SERVERS } });
      this.peer = peer;
      let settled = false;

      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          reject(
            new Error(
              "Connection timed out. Check the room code — or if one of you is on a strict VPN/campus Wi-Fi, WebRTC P2P may be blocked by NAT."
            )
          );
        }
      }, 15000);

      peer.on("open", () => {
        const conn = peer.connect(PEER_PREFIX + code, { reliable: true });
        this.guestConn = conn;

        conn.on("open", () => {
          conn.send({ type: "hello", name: cleanName, clientId: this.clientId });
        });

        conn.on("data", (msg) => {
          if (!msg || typeof msg !== "object") return;
          if (msg.type === "welcome") {
            clearTimeout(timer);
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
            this.cb.onSnapshot(msg.snap);
          } else if (msg.type === "error") {
            clearTimeout(timer);
            const em = msg.message || "Room rejected connection.";
            this.cb.onError?.(em);
            if (!settled) {
              settled = true;
              reject(new Error(em));
            }
          }
        });

        conn.on("close", () => {
          this.cb.onError?.("Disconnected from Host (Host tab may have closed).");
        });
        conn.on("error", (err) => {
          this.cb.onError?.(err?.message || "WebRTC connection lost.");
        });
      });

      peer.on("error", (err) => {
        clearTimeout(timer);
        const msg = err?.type === "peer-unavailable"
          ? `Room ${code} was not found. Ask the Host to keep their tab open.`
          : (err?.message || "Could not connect to PeerJS signaling server.");
        this.cb.onError?.(msg);
        if (!settled) {
          settled = true;
          reject(new Error(msg));
        }
      });
    });
  }

  leave() {
    this.botLoopToken++;
    for (const conn of this.hostConns.values()) {
      try { conn.close(); } catch { /* ignore */ }
    }
    this.hostConns.clear();
    if (this.guestConn) {
      try { this.guestConn.close(); } catch { /* ignore */ }
      this.guestConn = null;
    }
    if (this.peer) {
      try { this.peer.destroy(); } catch { /* ignore */ }
      this.peer = null;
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
