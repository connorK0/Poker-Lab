// Poker-Lab play page. Vanilla JS, no external requests: everything goes to this server's /api.
"use strict";

const $ = (id) => document.getElementById(id);
const fill = (el, ...kids) => el.replaceChildren(...kids.flat().filter((k) => k !== null && k !== undefined));
let options = null;   // /api/options
let state = null;     // last /api/state
let shownToken = null; // turn token whose controls are on screen
let busy = false;
let pollTimer = null;
let pollGeneration = 0;
const launchToken = new URLSearchParams(location.hash.slice(1)).get("token");
let showSetup = false; // after a session ends: report first, setup on request
let showAllHands = false;
let savedSessions = [];
let archivedSession = null;
let archivedHands = [];

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "style") for (const d of v.split(";")) { const [p, val] = d.split(":"); if (val !== undefined) el.style.setProperty(p.trim(), val.trim()); }
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined) el.append(kid);
  return el;
}

const SUITS = { s: ["♠", "b", "spades"], h: ["♥", "r", "hearts"], d: ["♦", "r", "diamonds"], c: ["♣", "b", "clubs"] };
const RANKS = { T: "10", J: "J", Q: "Q", K: "K", A: "A" };
function card(c, small) {
  if (!c) return h("span", { class: "card back" + (small ? " small" : ""), "aria-label": "hidden card" });
  const [sym, color, name] = SUITS[c[1]];
  const rank = RANKS[c[0]] || c[0];
  return h("span", { class: `card ${color}` + (small ? " small" : ""), "aria-label": `${rank} of ${name}` }, rank, h("span", { "aria-hidden": "true", text: sym }));
}
const bbOf = (chips, big) => Math.round((chips / big) * 100) / 100;
const fmtBB = (x) => `${x > 0 ? "+" : ""}${Number(x).toFixed(2)} bb`;
const pct = (x) => `${(100 * x).toFixed(0)}%`;
const signed = (x, d = 3) => `${x > 0 ? "+" : ""}${Number(x).toFixed(d)}`;
const cls = (x) => (x > 0 ? "pos" : x < 0 ? "neg" : "");

async function api(path, body) {
  const init = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  if (launchToken) init.headers = { ...init.headers, "X-Play-Token": launchToken };
  const res = await fetch(path, init);
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function setStatus(text, error) {
  const el = $("status");
  el.textContent = text || "";
  el.classList.toggle("error", !!error);
}

// ---------------------------------------------------------------- setup
function mode() { return document.querySelector("input[name=mode]:checked").value; }
function syncSetup() {
  const game = mode();
  for (const el of document.querySelectorAll(".opts")) el.hidden = !el.dataset.for.split(" ").includes(game);
  const stack = $("stack");
  stack.disabled = game === "holdem";
  const limits = game === "minraise" ? options?.min_raise_stack : options?.stack;
  if (limits && (Number(stack.min) !== limits[0] || Number(stack.max) !== limits[1])) {
    stack.min = limits[0]; stack.max = limits[1];
    if (stack.valueAsNumber < limits[0] || stack.valueAsNumber > limits[1]) {
      stack.value = Math.min(limits[1], Math.max(limits[0], stack.valueAsNumber));
    }
  }
  $("fresh-row").hidden = game === "minraise";
  const matchSupported = Boolean(options?.heads_up_match);
  $("match-option").hidden = $("match-option").disabled = !matchSupported;
  const headsUp = $("players").value !== "6";
  $("model-option").hidden = $("model-option").disabled = !matchSupported || !headsUp;
  $("network-option").hidden = $("network-option").disabled = !matchSupported || !headsUp;
  if (["model", "network"].includes($("opponents").value) && $("model-option").disabled) $("opponents").value = "bots";
  $("match-desc").hidden = $("players").value !== "match";
  $("model-desc").hidden = $("opponents").value !== "model";
  $("network-desc").hidden = $("opponents").value !== "network";
  const adv = $("opponents").value === "advisor";
  $("engine-row").hidden = !adv;
  $("engine-desc").hidden = !adv;
  const e = options && options.engines.find((x) => x.name === $("engine").value);
  if (e) $("engine-desc").textContent = `${e.kind === "heuristic" ? "Heuristic: " : ""}${e.description}`;
}
async function start(ev) {
  if (ev) ev.preventDefault();
  const s = { mode: mode(), fresh: !$("fresh-row").hidden && $("fresh").checked };
  if (s.mode !== "holdem") s.stack_bb = parseInt($("stack").value, 10);
  else {
    const table = $("players").value;
    s.players = table === "match" ? 2 : Number(table);
    if (table === "match") s.match = true;
    s.opponents = $("opponents").value;
    if (s.opponents === "advisor") s.engine = $("engine").value;
  }
  if ($("seed").value !== "") s.seed = parseInt($("seed").value, 10);
  await newSession(s);
}

async function newSession(settings) {
  shownToken = null; showSetup = false;
  showAllHands = false;
  archivedSession = null;
  await mutate("/api/new", settings);
}

// ---------------------------------------------------------------- actions
async function mutate(path, body) {
  if (busy) return;
  busy = true;
  ++pollGeneration;
  clearTimeout(pollTimer);
  try {
    const snapshot = await api(path, body);
    if (path === "/api/delete-hand" && archivedSession) await loadArchive(archivedSession);
    if (options?.delete_hands && (path === "/api/new" || path === "/api/end")) {
      savedSessions = (await api("/api/hands")).sessions || [];
    }
    render(await withFullHistory(snapshot));
  }
  catch (e) { setStatus(e.message, true); }
  finally { busy = false; schedule(); }
}
async function send(action, amount) {
  const t = state && state.turn;
  if (!t || busy) return;
  const body = { token: t.token, action };
  if (amount !== undefined) body.amount = amount;
  await mutate("/api/act", body);
}
function sendRaise() {
  const t = state && state.turn; if (!t) return;
  const big = t.big_blind, v = parseFloat($("raise-amount").value);
  const chips = Math.round(v * big);
  if (!isFinite(v) || chips < t.legal.min_raise_to || chips > t.legal.max_raise_to) {
    setStatus(`Raise to between ${bbOf(t.legal.min_raise_to, big)} and ${bbOf(t.legal.max_raise_to, big)} bb.`, true);
    $("raise-amount").focus();
    return;
  }
  send("raise", chips);
}
async function nextHand() {
  if (!state || !state.session || state.session.status !== "hand_over") return;
  await mutate("/api/next", {});
}
let endArmed = 0;
async function endSession() {
  if (!state || !state.session || state.session.status === "ended") return;
  if (Date.now() - endArmed > 4000) {  // two presses: no blocking dialog, still no accidents
    endArmed = Date.now();
    $("end-btn").firstChild.textContent = "Press again to end ";
    setTimeout(() => { $("end-btn").firstChild.textContent = "End session "; }, 4000);
    return;
  }
  endArmed = 0;
  $("end-btn").firstChild.textContent = "End session ";
  await mutate("/api/end", {});
}
async function toggleRead(on) {
  if (!state || !state.session) return;
  await mutate("/api/read", { on });
}

async function withFullHistory(snapshot) {
  if (!showAllHands || !snapshot.session || snapshot.results.hands <= snapshot.log.length) return snapshot;
  const full = await api("/api/hands");
  if (full.session_id === snapshot.session.id) snapshot.log = full.log;
  return snapshot;
}

async function loadArchive(sessionId) {
  const saved = await api("/api/hands?session_id=" + encodeURIComponent(sessionId));
  savedSessions = saved.sessions;
  archivedSession = saved.session_id;
  archivedHands = saved.log;
}

async function deleteHand(sessionId, hand) {
  if (!window.confirm(`Delete hand ${hand.number} from this session? A local recovery copy is kept.`)) return;
  await mutate("/api/delete-hand", { session_id: sessionId, hand_id: hand.hand_id });
}

// ---------------------------------------------------------------- render
function render(s) {
  state = s;
  const sess = s.session;
  const ended = !sess || sess.status === "ended";
  const wonMatch = s.match?.winner != null;
  $("setup").hidden = !(!sess || (ended && (showSetup || !s.report)));
  $("game").hidden = !sess || (ended && (!wonMatch || showSetup));
  $("results").hidden = !sess || !s.results || (s.results.hands === 0 && !s.match);
  $("report").hidden = !s.report || showSetup;
  $("rematch-btn").hidden = !wonMatch;
  $("read-toggle").disabled = !sess || ended || sess.mode === "minraise";
  $("read-toggle").checked = !!(sess && sess.read_on);
  $("end-btn").disabled = !sess || ended;
  $("read").hidden = !s.read || ended;
  renderHistory(s.log, sess, s.results?.hands ?? 0);
  if (!sess) { setStatus(""); schedule(); return; }

  const msg = { preparing: sess.message || "Preparing", playing: "", ready: "", hand_over: "", error: `Error: ${sess.error}`, ended: wonMatch ? matchOutcome(s.match) : "Session ended." }[sess.status];
  setStatus(s.turn ? "Your move." : msg, sess.status === "error");
  renderTable(s);
  renderResults(s.results, sess, s.match);
  if (s.read && !ended) renderRead($("read-body"), s.read, sess.mode);
  if (s.report) renderReport(s.report);
  schedule();
}

const STREETS = ["preflop", "flop", "turn", "river"];
const STREET_NAMES = ["Preflop", "Flop", "Turn", "River"];
const POSITIONS = {
  BTN: "Button", SB: "Small blind", BB: "Big blind", UTG: "Under the gun",
  HJ: "Hijack", CO: "Cutoff",
};
const ACTION_LABELS = {
  post_ante: "Ante", post_small_blind: "Posts SB", post_big_blind: "Posts BB",
  post_straddle: "Straddles", fold: "Folds", check: "Checks",
  call: "Calls", bet: "Bets", raise: "Raises to",
};
let tableSnapshot = null;

const isAggression = (a) => a.kind === "bet" || a.kind === "raise";
const seatPosition = (seat, headsUp) => headsUp && seat.button ? "BTN / SB" : seat.position;
const fullPosition = (seat, headsUp) => headsUp && seat.button
  ? "Button / small blind" : POSITIONS[seat.position] || seat.position;
const chipsAsBB = (chips, big) => bbOf(chips, big) + " bb";

function actionText(a, big) {
  return ACTION_LABELS[a.kind] + (a.amount ? " " + chipsAsBB(a.amount, big) : "");
}

function actionBadge(a, big) {
  return h("span", { class: "action-badge"
      + (isAggression(a) ? " aggressive" : "") + (a.kind === "fold" ? " fold" : "") },
    actionText(a, big), a.all_in ? h("span", { class: "all-in", text: "All-in" }) : null);
}

function renderSeat(seat, slot, headsUp, src, recent, aggression, active, over, match) {
  const last = recent.get(seat.seat);
  const cards = seat.you ? src.your_cards : seat.cards;
  const activeSeat = active && seat.actor;
  return h("li", {
    class: ["table-seat", "seat-" + slot, seat.you && "you", seat.folded && "folded",
      activeSeat && "actor", aggression?.seat === seat.seat && "aggressor"].filter(Boolean).join(" "),
  },
  h("div", { class: "seat-heading" },
    h("span", { class: "seat-name", text: seat.player }),
    h("span", { class: "seat-position", title: fullPosition(seat, headsUp), text: seatPosition(seat, headsUp) }),
    seat.button ? h("span", { class: "dealer", title: "Dealer button", "aria-label": "Dealer button", text: "D" }) : null),
  h("div", { class: "seat-stack " + (over && !match ? cls(seat.net) : ""),
    text: over && !match ? fmtBB(bbOf(seat.net, src.big_blind)) : chipsAsBB(seat.stack, src.big_blind) }),
  !over && seat.bet ? h("span", { class: "seat-committed",
    text: chipsAsBB(seat.bet, src.big_blind) + " in" }) : null,
  cards ? h("div", { class: "cards seat-cards", "aria-label": seat.you ? "Your cards" : "Shown cards" },
    ...cards.map((c) => card(c, !seat.you))) : null,
  seat.paid ? h("span", { class: "action-badge paid", text: "Collects " + chipsAsBB(seat.paid, src.big_blind) })
    : seat.folded ? h("span", { class: "action-badge fold", text: "Folded" })
    : last ? actionBadge(last, src.big_blind)
    : seat.stack === 0 ? h("span", { class: "action-badge all-in", text: "All-in" }) : null);
}

function renderActionHistory(src, bySeat) {
  const groups = STREETS.map((street, index) => {
    const actions = src.events.filter((a) => a.street === street);
    if (actions.length === 0) return null;
    return h("section", { class: "street-log", "aria-label": STREET_NAMES[index] },
      h("h4", { text: STREET_NAMES[index] }),
      h("ol", {}, ...actions.map((a) => {
        const seat = bySeat.get(a.seat);
        return h("li", { class: isAggression(a) ? "aggressive" : "" },
          h("span", { class: "log-player" }, h("strong", { text: seat.player }),
            h("span", { class: "log-position", text: seatPosition(seat, bySeat.size === 2) })),
          actionBadge(a, src.big_blind));
      })));
  }).reverse();
  fill($("action-log"), groups);
  $("action-history").hidden = src.events.length === 0;
}

function renderTable(s) {
  const t = s.turn, sess = s.session;
  const wonMatch = s.match?.winner != null;
  const over = !t && (sess.status === "hand_over" || wonMatch) && s.last_hand;
  if (t) tableSnapshot = { session: sess.id, turn: t };
  else if (over || tableSnapshot?.session !== sess.id || sess.status !== "playing") tableSnapshot = null;
  const src = t || over || tableSnapshot?.turn;
  const gameName = { pushfold: "Push / fold", minraise: "Restricted preflop", holdem: "No-limit hold’em" }[sess.mode];
  const players = sess.mode === "holdem" ? sess.settings.players : 2;
  $("table-h").textContent = gameName;
  const handNumber = over ? src.number : (s.next_hand_number ?? ((s.results?.hands || 0) + 1));
  $("table-meta").textContent = (s.match ? "Heads-up match" : players === 2 ? "Heads-up" : "6-max") + " · Hand " + handNumber;
  $("table-stage").hidden = !src;
  $("decision-bar").hidden = !src || !!over;
  $("action-history").hidden = !src;
  $("hand-over").hidden = sess.status !== "hand_over" && !wonMatch;
  $("next-btn").hidden = wonMatch;

  if (src) {
    const streetIndex = src.street ? STREETS.indexOf(src.street) : Math.max(0, src.board.length - 2);
    fill($("streets"), STREET_NAMES.map((name, index) => h("li", {
      class: index === streetIndex ? "current" : index < streetIndex ? "seen" : "",
      "aria-current": index === streetIndex ? "step" : null, text: name,
    })));
    const seats = [...src.seats].sort((a, b) => a.seat - b.seat);
    const heroIndex = seats.findIndex((seat) => seat.you);
    const clockwise = [...seats.slice(heroIndex), ...seats.slice(0, heroIndex)];
    const hero = clockwise[0];
    const headsUp = seats.length === 2;
    $("table-stage").classList.toggle("heads-up", headsUp);
    const bySeat = new Map(seats.map((seat) => [seat.seat, seat]));
    const street = STREETS[streetIndex];
    const currentEvents = src.events.filter((a) => a.street === street);
    const recent = new Map(currentEvents.map((a) => [a.seat, a]));
    const aggression = currentEvents.findLast(isAggression);
    fill($("seats"), clockwise.map((seat, i) => renderSeat(
      over && s.match ? { ...seat, stack: s.match.stacks.find((row) => row.seat === seat.seat).chips } : seat,
      headsUp && i === 1 ? 3 : i, headsUp, src, recent, aggression, !!t, !!over, !!s.match)));
    fill($("board"), Array.from({ length: 5 }, (_, i) => src.board[i] ? card(src.board[i])
      : h("span", { class: "board-slot", "aria-hidden": "true" })));
    $("pot-label").textContent = over ? "Pot awarded" : "Pot";
    $("pot").textContent = chipsAsBB(src.pot, src.big_blind);
    $("position-name").textContent = "You · " + fullPosition(hero, headsUp);
    const aggressor = aggression && bySeat.get(aggression.seat);
    const toCall = t && t.legal.call_amount;
    const latest = aggressor && (aggressor.player + " (" + seatPosition(aggressor, headsUp) + ") "
      + actionText(aggression, src.big_blind).replace(/^./, (c) => c.toLowerCase())
      + (aggression.all_in ? " · all-in" : ""));
    $("decision-context").textContent = !t ? "Waiting for the next action…"
      : toCall ? chipsAsBB(toCall, src.big_blind) + " to call" + (latest ? " · " + latest : "")
      : latest ? "You can check · " + latest : "You can check";
    renderActionHistory(src, bySeat);
  } else {
    fill($("streets"));
  }

  if (t) {
    if (shownToken !== t.token) { shownToken = t.token; renderControls(t, sess.mode); }
  } else { shownToken = null; fill($("actions")); $("raise-box").hidden = true; }
  if (over) {
    const r = over;
    fill($("hand-result"),
      h("strong", { class: cls(r.net), text: "Hand " + r.number + " · " + fmtBB(bbOf(r.net, r.big_blind)) }),
      r.adjusted ? h("span", { class: "note", text: "All-in EV " + fmtBB(bbOf(r.ev, r.big_blind))
        + " (equity " + pct(r.equity) + ", " + (r.method === "exact" ? "exact" : "Monte Carlo") + ")" }) : null);
    const nb = $("next-btn");
    if (!wonMatch && (document.activeElement === document.body || document.activeElement === null)) nb.focus({ preventScroll: true });
  } else if (sess.status === "hand_over" || wonMatch) {
    fill($("hand-result"));
  }
}

const NUMBER_KEY = { allin: "1", fold: "2" };  // and 3 for the next hand

function renderControls(t, gameMode) {
  const big = t.big_blind, L = t.legal;
  const btns = t.buttons.map((b) => {
    let label, key, act = () => send(b.action);
    if (b.action === "fold") { label = "Fold"; key = "F"; }
    else if (b.action === "check") { label = "Check"; key = "C"; }
    else if (b.action === "call") { label = `Call ${bbOf(b.amount, big)} bb`; key = "C"; }
    else if (b.action === "allin") { label = `${b.label || "All-in"} ${bbOf(L.max_raise_to, big)} bb`; key = gameMode === "pushfold" ? "P" : "A"; }
    else if (b.action === "raise" && b.amount != null) {
      label = `${b.label} to ${bbOf(b.amount, big)} bb`; key = "R"; act = () => send("raise", b.amount);
    }
    else { label = b.label || "Raise"; key = "R"; act = () => { $("raise-box").hidden = false; $("raise-amount").focus(); $("raise-amount").select(); }; }
    // Number keys first (1 push or all-in, 2 fold); the letter keys still work.
    const shown = NUMBER_KEY[b.action] || key;
    return h("button", { class: b.action === "allin" || b.action === "call" ? "primary" : "", "data-key": key, "data-action": b.action, onclick: act }, label, h("kbd", { text: shown }));
  });
  $("actions").replaceChildren(...btns);
  const box = $("raise-box");
  box.hidden = true;
  if (L.can_raise && gameMode === "holdem") {
    const inp = $("raise-amount");
    inp.min = bbOf(L.min_raise_to, big); inp.max = bbOf(L.max_raise_to, big);
    inp.step = big === 2 ? 0.5 : 0.01;
    inp.value = bbOf(L.min_raise_to, big);
    $("raise-range").textContent = `${inp.min}–${inp.max} bb`;
    const pot = t.pot, call = L.call_amount;
    const sized = (f) => Math.min(L.max_raise_to, Math.max(L.min_raise_to, Math.round(L.street_bet + call + f * (pot + call))));
    $("presets").replaceChildren(...[["Min", L.min_raise_to], ["½ pot", sized(0.5)], ["¾ pot", sized(0.75)], ["Pot", sized(1)]].map(([n, v]) =>
      h("button", { type: "button", onclick: () => { inp.value = bbOf(v, big); inp.focus(); } }, n)));
  }
  const first = $("actions").querySelector("button");
  if (first && !$("actions").contains(document.activeElement)) first.focus({ preventScroll: true });
}

function matchOutcome(match) {
  return match.winner === 0 ? "You win the match" : "The opponent wins the match";
}

function renderResults(r, sess, match) {
  if (!r) return;
  $("results-h").textContent = match ? "Match" : "Session";
  const items = [["Hands", r.hands], ["Won", fmtBB(r.bb)], ["All-in EV", fmtBB(r.allin_ev_bb)],
    ["Per hand", r.hands ? `${signed(r.bb_per_hand)} bb` : "—"],
    ["All-in EV per hand", r.hands ? `${signed(r.allin_ev_bb_per_hand)} bb` : "—"], ["All-in hands adjusted", r.adjusted_hands]];
  if (match) {
    items.unshift(...match.stacks.map((seat) => [seat.seat === 0 ? "Your stack" : "Opponent stack", chipsAsBB(seat.chips, match.big_blind)]));
    if (match.dealt !== r.hands) items.unshift(["Deals played", match.dealt]);
  }
  $("results-dl").replaceChildren(...items.map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", { text: String(v) }))));
  $("results-dl").title = `Seed ${sess.seed}`;
}

function renderHistory(log, sess, hands) {
  const supported = Boolean(options?.delete_hands);
  const archived = Boolean(archivedSession);
  const canDelete = archived ? !sess || sess.status === "ended"
    : sess?.status === "hand_over" || sess?.status === "ended";
  const history = archived ? archivedHands : (log || []);
  const archivedIds = savedSessions.filter((id) => id !== sess?.id);
  const sessionId = archivedSession || sess?.id;
  $("history").hidden = history.length === 0 && !(supported && archivedIds.length);
  $("history-session-row").hidden = !supported || !archivedIds.length;
  const picker = $("history-session");
  const sessionOptions = sess ? ["", ...archivedIds] : archivedIds;
  if (JSON.stringify(sessionOptions) !== JSON.stringify([...picker.options].map((x) => x.value))) {
    fill(picker, sessionOptions.map((id) => h("option", { value: id, text: id ? sessionLabel(id) : "Current session" })));
  }
  picker.value = archivedSession || "";
  $("history-empty").hidden = history.length > 0;
  $("history-actions").hidden = !supported;
  $("history-toggle").hidden = !supported || archived || hands <= 40;
  $("history-toggle").textContent = showAllHands ? "Show recent hands" : "Show all hands";
  $("history-body").replaceChildren(...history.slice().reverse().map((x) => h("tr", {},
    h("td", { text: x.number }), h("td", {}, h("span", { class: "cards" }, ...(x.your_cards || []).map((c) => card(c, true)))),
    h("td", { class: cls(x.net_bb), text: fmtBB(x.net_bb) }), h("td", { class: cls(x.ev_bb), text: x.adjusted ? fmtBB(x.ev_bb) : "—" }),
    supported ? h("td", {}, h("button", { type: "button", class: "ghost", text: "Delete",
      disabled: !canDelete, "aria-label": `Delete hand ${x.number}`,
      title: canDelete ? "Delete this hand" : archived ? "End the current session first" : "Delete hands between deals",
      onclick: () => deleteHand(sessionId, x),
    })) : null)));
}

function sessionLabel(id) {
  const [mode, date, time] = id.split("-");
  const label = { pf: "Push/fold", mr: "Restricted preflop", nl: "Hold’em" }[mode];
  return `${label} · ${date.slice(4, 6)}/${date.slice(6)}/${date.slice(0, 4)} ${time.slice(0, 2)}:${time.slice(2, 4)}:${time.slice(4)}`;
}

// ---------------------------------------------------------------- the read
function grid(title, probs, eq, cap) {
  const idx = Object.fromEntries(options.classes.map((c, i) => [c, i]));
  const R = "AKQJT98765432";
  const cells = [];
  for (let i = 0; i < 13; i++) for (let j = 0; j < 13; j++) {
    const name = i === j ? R[i] + R[j] : i < j ? R[i] + R[j] + "s" : R[j] + R[i] + "o";
    const k = idx[name], p = probs[k];
    cells.push(h("span", { style: `--a:${(0.08 + 0.85 * p).toFixed(2)}`, class: eq[k] > 0.5 ? "eq" : "", title: `${name}: ${pct(p)}${eq[k] > 0.5 ? " (equilibrium plays it)" : ""}`, text: name }));
  }
  return h("div", {}, h("div", { class: "label", text: title }), h("div", { class: "grid13", role: "img", "aria-label": `${title}, 13 by 13 hand grid` }, cells), h("p", { class: "note", text: cap }));
}
function iv(x, d = 3) { return `${signed(x.mean, d)} [${signed(x.lower, d)}, ${signed(x.upper, d)}]`; }
function dl(items) { return h("dl", { class: "stats" }, items.map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", { text: String(v) })))); }

function renderRead(el, r, gameMode) {
  if (gameMode === "pushfold") return renderPushFoldRead(el, r);
  return renderHoldemRead(el, r);
}
function renderPushFoldRead(el, r) {
  const a = r.advised;
  const fit = r.fit ? h("table", {}, h("thead", {}, h("tr", {}, ["Check", "p-value", "Threshold", "Data", ""].map((x) => h("th", { text: x })))),
    h("tbody", {}, r.fit.map((c) => h("tr", {}, h("td", { text: c.name.replace("_", " ") }), h("td", { text: c.p_value.toFixed(3) }),
      h("td", { text: c.threshold === null ? "—" : c.threshold.toFixed(3) }), h("td", { text: c.n }),
      h("td", {}, h("span", { class: `badge ${c.failed ? "fail" : "ok"}`, text: c.failed ? "failed" : "passed" }))))))
    : h("p", { class: "note", text: r.checks_calibrated ? "No decisions of yours yet, so no fit checks." : "Fit checks not calibrated." });
  fill(el, 
    h("p", {}, `From ${r.hands} hand${r.hands === 1 ? "" : "s"} at ${r.stack} bb` + (r.earlier_hands ? ` (${r.earlier_hands} from earlier sessions)` : "") +
      `: you pushed ${r.pushes} of ${r.sb_decisions} small blinds and called ${r.calls} of ${r.bb_decisions} pushes.`),
    dl([["Your push range (est.)", `${pct(r.push_share.mean)} [${pct(r.push_share.lower)}, ${pct(r.push_share.upper)}]`],
      ["Equilibrium pushes", pct(r.eq_push_share)],
      ["Your call range (est.)", `${pct(r.call_share.mean)} [${pct(r.call_share.lower)}, ${pct(r.call_share.upper)}]`],
      ["Equilibrium calls", pct(r.eq_call_share)]]),
    h("h3", { text: "What the model plays" }),
    dl([["Choice", `${a.label} (rank ${a.rank} of ${r.ranking.length})`], [`Gain over equilibrium, ${Math.round(100 * r.level)}% interval`, `${iv(a.gain)} bb/hand`],
      ["P(gain > 0)", pct(a.prob_gain)], ["Fell back to equilibrium", r.falls_back ? "yes (stability check failed)" : "no"],
      ["Its value against your estimated play", `${signed(r.value_vs_you)} bb/hand`], ["Equilibrium's value against it", `${signed(r.eq_value_vs_you)} bb/hand`],
      ["Its exploitability", `${a.exploitability.toFixed(3)} bb/hand`], ["Your estimated exploitability", `${r.your_exploitability.toFixed(3)} bb/hand`]]),
    h("h3", { text: "Model-fit checks" }), fit,
    h("div", { class: "grids" }, grid("Your push range (estimated)", r.your_push, r.eq_push, "Shade: estimated push probability. Outlined: the equilibrium pushes it."),
      grid("Your call range (estimated)", r.your_call, r.eq_call, "Shade: estimated call probability facing a push. Outlined: the equilibrium calls.")),
    h("details", {}, h("summary", { text: "The model's explanation and full ranking" }), h("p", { class: "explain", text: r.explanation }),
      h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["#", "Response", "Gain (bb/hand)", "P(gain>0)", "Exploitability"].map((x) => h("th", { text: x })))),
        h("tbody", {}, r.ranking.map((x, i) => h("tr", {}, h("td", { text: i + 1 }), h("td", { text: x.label }), h("td", { text: iv(x.gain) }), h("td", { text: pct(x.prob_gain) }), h("td", { text: x.exploitability.toFixed(3) }))))))),
    h("p", { class: "note", text: "Estimates assume you play like the model's family: a range ordered by equity, with some noise. The fit checks test that assumption." }));
}
function renderHoldemRead(el, r) {
  const ex = r.exploit;
  fill(el, 
    h("p", { text: `Profile from ${r.hands} completed hand${r.hands === 1 ? "" : "s"}, including ${r.earlier_hands || 0} from earlier sessions at matching tables. Only public information enters the profile.` }),
    h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["Stat", "Estimate", "95% interval", "Chances"].map((x) => h("th", { text: x })))),
      h("tbody", {}, r.stats.map((s) => h("tr", {}, h("td", { text: s.label }), h("td", { text: s.rate ? pct(s.value) : s.value.toFixed(2) }),
        h("td", { text: s.interval ? `${pct(s.interval[0])}–${pct(s.interval[1])}` : "—" }), h("td", { text: s.opportunities ?? "—" })))))),
    h("h3", { text: "Closest bot archetype" }),
    h("div", {}, r.archetypes.map((a) => h("div", { class: "arch" }, h("span", { text: a.name.replace("_", " ") }), h("div", { class: "bar" }, h("i", { style: `width:${(100 * a.probability).toFixed(1)}%` })), h("span", { text: pct(a.probability) })))),
    h("p", { class: "note", text: r.caveat }),
    ex ? h("div", {}, h("h3", {}, "Exploit slot: ", ex.engine.replaceAll("_", " "), " ", h("span", { class: `badge ${ex.kind}`, text: ex.kind })),
      h("p", { class: "note", text: ex.description }),
      dl([["Advisor decisions", ex.decisions], ["Adjusted by the slot", ex.adjusted], ["Mean shift (total variation)", ex.mean_shift.toFixed(3)]]),
      ex.examples.length ? h("ul", { class: "lines" }, ex.examples.map((x) => h("li", { text: x }))) : null) : null);
}

function renderReport(rep) {
  const r = rep.results;
  const kids = [
    h("p", { text: `${rep.mode === "holdem" ? `No-limit hold'em, ${rep.settings.players} players, ${rep.settings.opponents}` : `${rep.mode === "minraise" ? "Restricted preflop" : "Push/fold"} at ${rep.settings.stack_bb} bb`} · ${r.hands} hands · seed ${rep.seed}` }),
    dl([["Won", fmtBB(r.bb)], ["All-in EV", fmtBB(r.allin_ev_bb)], ["Per hand", r.hands ? `${signed(r.bb_per_hand)} bb` : "—"], ["All-in EV per hand", r.hands ? `${signed(r.allin_ev_bb_per_hand)} bb` : "—"]])];
  if (rep.match?.winner != null) kids.unshift(h("h3", { text: matchOutcome(rep.match) }));
  if (rep.model) { const box = h("div", {}); renderRead(box, rep.model, rep.mode); kids.push(h("h3", { text: "The model's read at the end" }), box); }
  if (rep.model_choices) kids.push(h("p", { class: "note", text: `The model's choices over the session: ${Object.entries(rep.model_choices).map(([k, v]) => `${k.replaceAll("_", " ")} ×${v}`).join(", ")}; fallbacks: ${rep.fallbacks}.` }));
  if (rep.network) {
    const n = rep.network, c = Object.entries(n.choices).map(([k, v]) => `${k.replaceAll("_", " ")} ×${v}`).join(", ");
    kids.push(h("p", { class: "note", text: `The network decided ${n.network} of ${n.decisions} actions (${c || "none"}); pot odds played ${n.no_raise} where no raise was legal${n.errors ? `, and ${n.errors} after an error` : ""}. Decision time: median ${n.ms_median.toFixed(1)} ms, 95th percentile ${n.ms_p95.toFixed(1)} ms.` }));
  }
  if (rep.opponents) kids.push(h("h3", { text: "Your opponents" }), h("ul", {}, rep.opponents.map((o) => h("li", { text: `${o.player}: ${o.archetype ? o.archetype.replaceAll("_", " ") : `${o.engine.replaceAll("_", " ")} (${o.kind})`}, ${fmtBB(o.net_bb)}${o.fallback ? ` (${o.fallback})` : ""}` }))));
  kids.push(h("ul", { class: "note" }, rep.notes.map((n) => h("li", { text: n }))));
  if (rep.report_file) kids.push(h("p", { class: "note" }, "Saved: ", h("code", { text: rep.report_file }), h("br"), "Hands: ", h("code", { text: rep.hands_file })));
  $("report-body").replaceChildren(...kids);
}

// ---------------------------------------------------------------- polling and keys
function reportTable(label, headings, rows) {
  return h("div", { class: "analysis-scroll", tabindex: 0, role: "region", "aria-label": label },
    h("table", { class: "log analysis-table" },
      h("thead", {}, h("tr", {}, headings.map((text) => h("th", { scope: "col", text })))),
      h("tbody", {}, rows.map(([first, ...cells]) => h("tr", {},
        h("th", { scope: "row", text: String(first) }),
        cells.map((text) => h("td", { text: String(text) })))))));
}

const coachCost = (cost) => cost == null ? "—" : Number(cost).toFixed(3);
function coachSummary(label, row) {
  return [label, row.hands, row.decisions, coachCost(row.equilibrium_bb), coachCost(row.model_bb),
    coachCost(row.equilibrium_per_100), coachCost(row.model_per_100),
    row.model_scored + "/" + row.decisions];
}

function coachGrid(role, grid, metric) {
  const max = Math.max(...grid.flat().map((cell) => cell[metric] ?? 0));
  const label = role + " cost by hand class";
  return h("div", { class: "analysis-scroll", tabindex: 0, role: "region", "aria-label": label },
    h("table", { class: "coach-grid", "aria-label": label },
      h("tbody", {}, grid.map((row) => h("tr", {}, row.map((cell) => {
        const cost = cell[metric];
        const style = max && cost ? "--cell-intensity:" + (0.1 + 0.45 * cost / max) : null;
        return h("td", { style }, h("strong", { text: cell.class }), coachCost(cost));
      }))))));
}

function renderCoach(report, game) {
  const body = $("coach-body");
  if (!report.hands) {
    fill(body, h("p", { text: "No saved " + game + " hands yet." }));
    return;
  }
  const headings = ["Sample", "Hands", "Decisions", "Equilibrium bb", "Played model bb",
    "Equilibrium bb/100", "Played model bb/100", "Model coverage"];
  const scoreHeadings = ["Hand class", "Decisions", "Equilibrium bb", "Played model bb"];
  const results = h("div", { class: "coach-breakdowns" });
  for (const role of Object.keys(report.grids)) {
    const grid = h("div");
    const metric = h("select", {},
      h("option", { value: "equilibrium_bb", text: "Equilibrium" }),
      h("option", { value: "model_bb", text: "Played model" }));
    const update = () => fill(grid, coachGrid(role, report.grids[role], metric.value));
    metric.addEventListener("change", update);
    update();
    results.append(h("section", {},
      h("h3", { text: role + " decisions" }),
      h("p", { class: "note", text: "Costliest classes against equilibrium" }),
      report.leaks[role].length ? reportTable(role + " costliest classes", scoreHeadings,
        report.leaks[role].map((r) => [r.class, r.decisions,
          coachCost(r.equilibrium_bb), coachCost(r.model_bb)]))
        : h("p", { text: "No positive equilibrium cost recorded." }),
      h("label", { class: "analysis-field" }, role + " cost grid", metric), grid));
  }
  const individual = h("details", {}, h("summary", { text: "Individual decisions" }));
  individual.addEventListener("toggle", () => {
    if (!individual.open || individual.children.length > 1) return;
    individual.append(reportTable("Individual decisions",
      ["Session", "Hand", "Spot", "Class", "Action", "Equilibrium bb", "Played model bb"],
      report.rows.map((r) => [sessionLabel(r.session_id), r.number, r.role, r.class, r.action,
        coachCost(r.equilibrium_bb), coachCost(r.model_bb)])));
  });
  fill(body,
    h("p", { class: "note", text: "Model coverage counts decisions scored from a range saved with the hand. The model’s bb/100 appears when every decision in the sample can be scored. A dash means unavailable." }),
    reportTable("Overall and by session", headings, [
      coachSummary("All saved hands", report),
      ...report.sessions.map((r) => coachSummary(sessionLabel(r.session_id), r)),
    ]),
    h("h3", { text: "Cost over time" }),
    h("p", { class: "note", text: "Consecutive blocks of up to 100 hands, oldest first." }),
    reportTable("Cost over time", headings, report.trend.map((r) =>
      coachSummary("Through hand " + r.through_hand, r))),
    results, individual);
}

let coachRequest = 0;
async function loadCoach() {
  const refresh = $("coach-refresh");
  const selection = $("coach-mode");
  const generation = ++coachRequest;
  refresh.disabled = true;
  $("coach-status").textContent = "Scoring saved hands…";
  try {
    const report = await api("/api/coach?mode=" + encodeURIComponent(selection.value));
    if (generation !== coachRequest) return;
    renderCoach(report, selection.selectedOptions[0].textContent.toLowerCase());
    $("coach-status").textContent = "Coach updated.";
  } catch (e) {
    if (generation === coachRequest) $("coach-status").textContent = e.message;
  } finally {
    if (generation === coachRequest) refresh.disabled = false;
  }
}

$("coach").addEventListener("toggle", (event) => { if (event.target.open) loadCoach(); });
$("coach-refresh").addEventListener("click", loadCoach);
$("coach-mode").addEventListener("change", loadCoach);

const reviewFields = ["session", "mode", "stack", "result", "allin"];
const reviewPageSize = 25;
const reviewSelected = new Map();
let reviewRows = [], reviewPage = 0, reviewFrame = 0, reviewReplay = null;
let reviewRequest = 0;

function reviewOptions(field, label, values) {
  const select = $("review-" + field);
  const current = select.value;
  fill(select, h("option", { value: "", text: label }), values.map(([value, text]) =>
    h("option", { value, text, selected: current === String(value) })));
}

function reviewSelection() {
  $("review-export").disabled = reviewSelected.size === 0;
  $("review-export").textContent = reviewSelected.size
    ? "Export selected PHH (" + reviewSelected.size + ")" : "Export selected PHH";
  $("review-export-session").disabled = !$("review-session").value;
}

function reviewKey(row) { return JSON.stringify([row.session_id, row.hand_id]); }

function renderReview() {
  const [session, modeFilter, stack, result, allin] = reviewFields.map((f) => $("review-" + f).value);
  const rows = reviewRows.filter((row) =>
    (!session || row.session_id === session) &&
    (!modeFilter || row.mode === modeFilter) &&
    (!stack || String(row.stack) === stack) &&
    (!result || (row.net_bb > 0 ? "win" : row.net_bb < 0 ? "loss" : "tie") === result) &&
    (!allin || String(row.all_in) === allin));
  const first = reviewPage * reviewPageSize;
  const group = rows.slice(first, first + reviewPageSize);
  $("review-pages").hidden = rows.length <= reviewPageSize;
  $("review-prev-page").disabled = first === 0;
  $("review-next-page").disabled = first + reviewPageSize >= rows.length;
  reviewSelection();
  $("review-status").textContent = rows.length
    ? "Showing " + (first + 1) + "–" + (first + group.length) + " of " + rows.length + " hands."
    : "No saved hands match these filters.";
  const cols = ["Select", "Session", "Hand", "Cards", "Mode", "Stack", "Result", "All-in"];
  fill($("review-list"), rows.length ? h("div", { class: "analysis-scroll", tabindex: 0,
    role: "region", "aria-label": "Saved hands" }, h("table", { class: "log analysis-table" },
    h("thead", {}, h("tr", {}, cols.map((text) => h("th", { scope: "col", text })))),
    h("tbody", {}, group.map((row) => h("tr", {},
      h("td", {}, h("input", { type: "checkbox", checked: reviewSelected.has(reviewKey(row)),
        "aria-label": "Select hand " + row.number + " from " + sessionLabel(row.session_id),
        onchange: (e) => {
          if (e.target.checked) reviewSelected.set(reviewKey(row), [row.session_id, row.hand_id]);
          else reviewSelected.delete(reviewKey(row));
          reviewSelection();
        } })),
      h("td", { text: sessionLabel(row.session_id) }),
      h("th", { scope: "row" }, h("button", { type: "button", class: "ghost",
        "aria-label": "Replay hand " + row.number + " from " + sessionLabel(row.session_id),
        onclick: () => openReplay(row), text: "#" + row.number })),
      h("td", {}, row.your_cards.map((c) => card(c, true))),
      h("td", { text: row.mode }), h("td", { text: row.stack + " bb" }),
      h("td", { text: fmtBB(row.net_bb) }), h("td", { text: row.all_in ? "Yes" : "No" })
    ))))) : null);
}

async function loadReview() {
  const refresh = $("review-refresh");
  if (refresh.disabled) return;
  refresh.disabled = true;
  $("review-status").textContent = "Loading saved hands…";
  try {
    const data = await api("/api/review");
    reviewRows = data.hands;
    const keys = new Set(reviewRows.map(reviewKey));
    for (const key of reviewSelected.keys()) {
      if (!keys.has(key)) reviewSelected.delete(key);
    }
    reviewOptions("session", "All saved sessions", data.sessions.map((id) => [id, sessionLabel(id)]));
    reviewOptions("mode", "All modes", [...new Set(reviewRows.map((r) => r.mode))].map((m) => [m, m]));
    const stacks = [...new Set(reviewRows.map((r) => r.stack))].sort((a, b) => a - b);
    reviewOptions("stack", "All stacks", stacks.map((s) => [s, s + " bb"]));
    reviewPage = 0;
    renderReview();
  } catch (e) { $("review-status").textContent = e.message; }
  finally { refresh.disabled = false; }
}

async function openReplay(hand) {
  const generation = ++reviewRequest;
  try {
    const query = new URLSearchParams({ session_id: hand.session_id, hand_id: hand.hand_id });
    const replay = await api("/api/review-hand?" + query);
    if (generation !== reviewRequest) return;
    reviewReplay = replay;
    reviewFrame = 0;
    $("review-replay").hidden = false;
    $("review-heading").textContent = sessionLabel(hand.session_id) + " · Hand " + hand.number;
    renderReplayFrame();
    $("review-heading").focus();
  } catch (e) {
    if (generation === reviewRequest) $("review-status").textContent = e.message;
  }
}

function renderReplayFrame() {
  const r = reviewReplay;
  const frame = r.frames[reviewFrame];
  const result = reviewFrame === r.frames.length - 1;
  $("review-prev-street").disabled = reviewFrame === 0;
  $("review-next-street").disabled = result;
  const seats = h("ul", { class: "review-seats" }, frame.seats.map((s) =>
    h("li", {}, h("strong", { text: s.player + " (" + s.position + ")" }),
      h("span", { text: (s.stack / r.big_blind) + " bb" + (s.folded ? " · Folded" : "") }),
      h("div", { class: "cards" }, (s.cards || [null, null]).map((c) => card(c, true))))));
  const stats = [["Result", fmtBB(r.actual_bb)], ["All-in EV", fmtBB(r.ev_bb)],
    ["Adjustment", r.adjusted ? fmtBB(r.ev_bb - r.actual_bb) : "None"]];
  if (r.adjusted) stats.push(["Equity", pct(r.equity) + (r.method === "exact" ? " (exact)" : " (sampled)")]);
  fill($("review-frame"),
    h("h4", { text: frame.name, "aria-live": "polite" }),
    h("p", { text: "Pot " + (frame.pot / r.big_blind) + " bb" }),
    h("div", { class: "cards", "aria-label": "Board" }, frame.board.map((c) => card(c, true))),
    seats,
    frame.actions.length
      ? h("ol", {}, frame.actions.map((text) => h("li", { text })))
      : h("p", { class: "note", text: "No betting actions." }),
    result ? dl(stats) : null);
}

async function exportReview(wholeSession) {
  try {
    const body = wholeSession ? { session_id: $("review-session").value }
      : { hands: [...reviewSelected.values()] };
    const download = await api("/api/export-hands", body);
    const url = URL.createObjectURL(new Blob([download.phh], { type: "text/plain;charset=utf-8" }));
    h("a", { href: url, download: download.filename }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    $("review-status").textContent = "Exported " + download.filename + ".";
  } catch (e) { $("review-status").textContent = e.message; }
}

$("hand-review").addEventListener("toggle", (e) => { if (e.target.open) loadReview(); });
$("review-refresh").addEventListener("click", loadReview);
$("review-export").addEventListener("click", () => exportReview(false));
$("review-export-session").addEventListener("click", () => exportReview(true));
for (const field of reviewFields) $("review-" + field).addEventListener("change", () => {
  reviewPage = 0;
  renderReview();
});
for (const [direction, offset] of [["prev", -1], ["next", 1]]) {
  $("review-" + direction + "-page").addEventListener("click", () => { reviewPage += offset; renderReview(); });
  $("review-" + direction + "-street").addEventListener("click", () => { reviewFrame += offset; renderReplayFrame(); });
}

let dashboard = null;
const dashboardHeaders = ["Sample", "Hands", "Adjusted hands", "Actual bb/100 (95%)", "All-in EV bb/100 (95%)"];

function dashboardRate(rate) {
  if (rate.mean == null) return "—";
  const estimate = signed(rate.mean, 2);
  if (rate.half_width == null) return estimate + " · interval unavailable";
  return estimate + " ± " + rate.half_width.toFixed(2) +
    " [" + signed(rate.lower, 2) + ", " + signed(rate.upper, 2) + "]";
}

function dashboardRow(label, row) {
  return [label, row.hands, row.adjusted, dashboardRate(row.actual), dashboardRate(row.ev)];
}

function drawDashboard() {
  if (!dashboard || !$("session-dashboard").open || !dashboard.hands) return;
  const session = $("dashboard-session").value;
  const chips = $("dashboard-unit").value === "chips";
  const rows = session ? dashboard.series.filter((r) => r.session_id === session) : dashboard.series;
  const canvas = $("dashboard-chart");
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (width < 1 || height < 1) return;
  const resolution = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * resolution);
  canvas.height = Math.round(height * resolution);
  const ctx = canvas.getContext("2d");
  ctx.scale(resolution, resolution);
  const colors = getComputedStyle(canvas);
  const labelColor = colors.getPropertyValue("--muted");
  const lines = [{ points: [0], color: colors.getPropertyValue("--accent"), dashed: [] },
    { points: [0], color: colors.getPropertyValue("--focus"), dashed: [6, 4] }];
  let min = 0, max = 0;
  for (const r of rows) {
    const actual = lines[0].points.at(-1) + (chips ? r.chips : r.actual);
    const ev = lines[1].points.at(-1) + (chips ? r.ev_chips : r.ev);
    lines[0].points.push(actual);
    lines[1].points.push(ev);
    min = Math.min(min, actual, ev);
    max = Math.max(max, actual, ev);
  }
  if (min === max) { min -= 1; max += 1; }
  const number = new Intl.NumberFormat(undefined, { maximumFractionDigits: chips ? 0 : 1 });
  ctx.font = "12px system-ui";
  const gutter = Math.max(38, ctx.measureText(number.format(min)).width + 12,
    ctx.measureText(number.format(max)).width + 12);
  const plotWidth = width - gutter - 14, plotHeight = height - 38;
  const x = (i) => gutter + i / rows.length * plotWidth;
  const y = (v) => 12 + (max - v) / (max - min) * plotHeight;
  ctx.fillStyle = labelColor;
  ctx.strokeStyle = colors.getPropertyValue("--line");
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; ++i) {
    const v = min + i * (max - min) / 4;
    ctx.beginPath();
    ctx.moveTo(gutter, y(v));
    ctx.lineTo(x(rows.length), y(v));
    ctx.stroke();
    ctx.fillText(number.format(v), gutter - 7, y(v));
  }
  ctx.fillText("0", gutter, height - 12);
  ctx.fillText(rows.length + " hands", x(rows.length), height - 12);
  for (const line of lines) {
    ctx.strokeStyle = line.color;
    ctx.setLineDash(line.dashed);
    ctx.lineWidth = 2;
    ctx.beginPath();
    line.points.forEach((value, i) => { if (i === 0) ctx.moveTo(x(i), y(value)); else ctx.lineTo(x(i), y(value)); });
    ctx.stroke();
  }
  const units = chips ? " chips" : " bb";
  $("dashboard-chart-total").textContent = rows.length + " hands · Actual " +
    number.format(lines[0].points.at(-1)) + units + " · All-in EV " +
    number.format(lines[1].points.at(-1)) + units;
}

function dashboardGroups() {
  if (!dashboard?.hands) return;
  const dimension = $("dashboard-group").value;
  fill($("dashboard-groups"), reportTable("Win rates by " + dimension, dashboardHeaders,
    dashboard.groups[dimension].map((r) => dashboardRow(
      dimension === "stack" ? r.label + " bb" : r.label, r))));
}

async function loadDashboard() {
  const refresh = $("dashboard-refresh");
  if (refresh.disabled) return;
  refresh.disabled = true;
  $("dashboard-status").textContent = "Adding up saved hands…";
  try {
    dashboard = await api("/api/dashboard");
    $("dashboard-body").hidden = !dashboard.hands;
    $("dashboard-status").textContent = dashboard.hands ? "Dashboard updated." : "No saved hands yet.";
    if (!dashboard.hands) return;
    fill($("dashboard-summary"), reportTable("Overall results", dashboardHeaders,
      [dashboardRow("All saved hands", dashboard)]));
    fill($("dashboard-sessions"), reportTable("Saved sessions",
      [...dashboardHeaders, "Actual chips", "All-in EV chips"],
      dashboard.sessions.map((row) => [
        ...dashboardRow(sessionLabel(row.session_id), row), row.chips, row.ev_chips.toFixed(2),
      ])));
    const session = $("dashboard-session").value;
    fill($("dashboard-session"), h("option", { value: "", text: "All saved sessions" }),
      dashboard.sessions.map((r) => h("option", { value: r.session_id,
        text: sessionLabel(r.session_id), selected: r.session_id === session })));
    dashboardGroups();
    drawDashboard();
  } catch (e) { $("dashboard-status").textContent = e.message; }
  finally { refresh.disabled = false; }
}
$("session-dashboard").addEventListener("toggle", (e) => { if (e.target.open) loadDashboard(); });
$("dashboard-refresh").addEventListener("click", loadDashboard);
$("dashboard-session").addEventListener("change", drawDashboard);
$("dashboard-unit").addEventListener("change", drawDashboard);
$("dashboard-group").addEventListener("change", dashboardGroups);
new ResizeObserver(drawDashboard).observe($("dashboard-chart"));

let riverReport = null;
const riverNumber = (value) => value == null ? "—" : Number(value).toLocaleString(undefined, { maximumFractionDigits: 4 });
const riverAction = (action) => action.amount == null ? action.label :
  action.label + " to " + riverNumber(action.amount);

function renderRiverNode() {
  const spot = riverReport.decisions[$("river-decision").value];
  fill($("river-action"), spot.actions.map((action, i) =>
    h("option", { value: i, text: riverAction(action) })));
  const classes = [...new Set(spot.combos.map((row) => riverReport.combos[row.combo].class))].sort();
  fill($("river-class"), classes.map((name) => h("option", { value: name, text: name })));
  renderRiverGrid();
  renderRiverCombos();
}

function renderRiverGrid() {
  const spot = riverReport.decisions[$("river-decision").value];
  const action = $("river-action").value;
  const buckets = new Map();
  for (const row of spot.combos) {
    const combo = riverReport.combos[row.combo];
    let totals = buckets.get(combo.class);
    if (!totals) {
      totals = { probability: 0, weight: 0 };
      buckets.set(combo.class, totals);
    }
    const weight = combo.weight[spot.actor];
    totals.probability += weight * row.probabilities[action];
    totals.weight += weight;
  }
  const ranks = [..."AKQJT98765432"];
  const cells = ranks.map((a, i) => h("tr", {}, ranks.map((b, j) => {
    const name = i === j ? a + a : i < j ? a + b + "s" : b + a + "o";
    const totals = buckets.get(name);
    const probability = totals ? totals.probability / totals.weight : null;
    const style = probability ? "--cell-intensity:" + (0.06 + 0.5 * probability) : null;
    return h("td", { style }, h("strong", { text: name }), probability == null ? "—" : pct(probability));
  })));
  fill($("river-grid"), h("div", { class: "analysis-scroll", tabindex: 0, role: "region",
    "aria-label": "River strategy grid" },
    h("table", { class: "coach-grid", "aria-label": riverAction(spot.actions[action]) + " by class" },
      h("tbody", {}, cells))));
}

function renderRiverCombos() {
  const spot = riverReport.decisions[$("river-decision").value];
  const selected = $("river-class").value;
  const rows = [];
  for (const row of spot.combos) {
    const combo = riverReport.combos[row.combo];
    if (combo.class !== selected) continue;
    rows.push([combo.cards.join(" "), riverNumber(combo.ev[spot.actor]),
      ...row.probabilities.map((probability, i) => pct(probability) + " / " + riverNumber(row.ev[i]))]);
  }
  fill($("river-combos"), reportTable("Combo frequencies and EV",
    ["Combo", "EV before river action", ...spot.actions.map((a) => riverAction(a) + " (% / EV)")], rows));
}

async function runRiver(event) {
  event.preventDefault();
  const button = $("river-run");
  if (button.disabled) return;
  button.disabled = true;
  $("river-status").textContent = "Solving river…";
  try {
    const text = (name) => $("river-" + name).value;
    const number = (name) => $("river-" + name).valueAsNumber;
    riverReport = await api("/api/river", { board: text("board"), oop: text("oop"), ip: text("ip"),
      pot: number("pot"), oop_stack: number("oop-stack"), ip_stack: number("ip-stack"),
      iterations: number("iterations") });
    const r = riverReport;
    fill($("river-spot-summary"), h("div", { class: "cards", "aria-label": "Board" },
      r.board.map((c) => card(c, true))), dl([["Pot", riverNumber(r.pot)],
      ["Effective stack", riverNumber(r.effective_stack)], ["First player EV", riverNumber(r.oop_value)],
      ["Second player EV", riverNumber(r.ip_value)], ["Exploitability", riverNumber(r.exploitability)]]));
    fill($("river-decision"), r.decisions.map((d, i) => {
      const player = d.actor === 0 ? "First player" : "Second player";
      const history = d.history.length ? d.history.join(" → ") : "Opening decision";
      return h("option", { value: i, text: player + " · " + history });
    }));
    renderRiverNode();
    $("river-results").hidden = false;
    $("river-status").textContent = "Strategy estimate ready after " + r.iterations + " iterations.";
  } catch (e) { $("river-status").textContent = e.message; }
  finally { button.disabled = false; }
}

$("river-form").addEventListener("submit", runRiver);
$("river-decision").addEventListener("change", renderRiverNode);
$("river-action").addEventListener("change", renderRiverGrid);
$("river-class").addEventListener("change", renderRiverCombos);

function schedule() {
  clearTimeout(pollTimer);
  const s = state && state.session;
  if (!s || s.status === "ended" || s.status === "error") return;
  const waiting = state.turn || s.status === "hand_over";
  pollTimer = setTimeout(poll, waiting ? 2000 : 300);
}
async function poll() {
  if (busy) return;
  const generation = ++pollGeneration;
  try {
    const snapshot = await withFullHistory(await api("/api/state"));
    if (generation === pollGeneration) render(snapshot);
  } catch (e) {
    if (generation !== pollGeneration) return;
    setStatus(`Lost the server: ${e.message}`, true);
    pollTimer = setTimeout(poll, 3000);
  }
}

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const inInput = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName);
  const k = e.key.toLowerCase();
  if (inInput) {
    if (document.activeElement === $("raise-amount")) {
      if (e.key === "Enter") { e.preventDefault(); sendRaise(); }
      else if (e.key === "Escape") { $("raise-box").hidden = true; $("actions").querySelector("button")?.focus(); }
    }
    return;
  }
  const s = state && state.session;
  if (k === "m" && s && !$("read-toggle").disabled) { e.preventDefault(); toggleRead(!s.read_on); return; }
  if (k === "e" && s) { e.preventDefault(); endSession(); return; }
  if (k === "n" || k === "3") { e.preventDefault(); nextHand(); return; }
  if (state && state.turn && (k === "1" || k === "2")) {
    const b = $("actions").querySelector(`button[data-action="${k === "1" ? "allin" : "fold"}"]`);
    if (b) { e.preventDefault(); b.click(); }
    return;
  }
  if (state && state.turn) {
    const b = $("actions").querySelector(`button[data-key="${k.toUpperCase()}"]`);
    if (b) { e.preventDefault(); b.click(); }
  }
});

$("setup-form").addEventListener("submit", start);
$("setup-form").addEventListener("change", syncSetup);
$("raise-go").addEventListener("click", sendRaise);
$("next-btn").addEventListener("click", nextHand);
$("end-btn").addEventListener("click", endSession);
$("rematch-btn").addEventListener("click", () => {
  if (!busy && state?.match?.winner != null) {
    const settings = { ...state.session.settings };
    delete settings.seed;
    newSession(settings);
  }
});
$("again-btn").addEventListener("click", () => { showSetup = true; render(state); document.querySelector("input[name=mode]:checked").focus(); });
$("read-toggle").addEventListener("change", (e) => toggleRead(e.target.checked));
$("history-toggle").addEventListener("click", () => { if (!busy) { showAllHands = !showAllHands; poll(); } });
$("history-session").addEventListener("change", async (event) => {
  if (busy) return;
  busy = true;
  ++pollGeneration;
  clearTimeout(pollTimer);
  try {
    if (event.target.value) await loadArchive(event.target.value);
    else archivedSession = null;
    render(state);
  } catch (e) { setStatus(e.message, true); }
  finally { busy = false; schedule(); }
});

(async function init() {
  try {
    options = await api("/api/options");
    $("data-dir").textContent = options.data_dir;
    $("stack").min = options.stack[0]; $("stack").max = options.stack[1];
    if (options.river_iterations) {
      $("river-iterations").value = options.river_iterations[0];
      $("river-iterations").max = options.river_iterations[1];
    }
    $("engine").replaceChildren(...options.engines.map((e) => h("option", { value: e.name, selected: e.name === options.default_engine }, `${e.name.replaceAll("_", " ")} (${e.kind})`)));
    syncSetup();
    if (options.delete_hands) {
      const past = await api("/api/hands");
      savedSessions = past.sessions || [];
      if (!past.session_id && savedSessions.length) await loadArchive(savedSessions[0]);
    }
    await poll();
  } catch (e) { setStatus(e.message, true); }
})();
