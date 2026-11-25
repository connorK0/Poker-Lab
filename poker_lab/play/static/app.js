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
  for (const el of document.querySelectorAll(".opts")) el.hidden = el.dataset.for !== mode();
  const matchSupported = Boolean(options?.heads_up_match);
  $("match-option").hidden = $("match-option").disabled = !matchSupported;
  const headsUp = $("players").value !== "6";
  $("model-option").hidden = $("model-option").disabled = !matchSupported || !headsUp;
  if ($("model-option").disabled && $("opponents").value === "model") $("opponents").value = "bots";
  $("match-desc").hidden = $("players").value !== "match";
  $("model-desc").hidden = $("opponents").value !== "model";
  const adv = $("opponents").value === "advisor";
  $("engine-row").hidden = !adv;
  $("engine-desc").hidden = !adv;
  const e = options && options.engines.find((x) => x.name === $("engine").value);
  if (e) $("engine-desc").textContent = `${e.kind === "heuristic" ? "Heuristic: " : ""}${e.description}`;
}
async function start(ev) {
  if (ev) ev.preventDefault();
  const s = { mode: mode(), fresh: $("fresh").checked };
  if (s.mode === "pushfold") s.stack_bb = parseInt($("stack").value, 10);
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
  $("read-toggle").disabled = !sess || ended;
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
  const gameName = sess.mode === "pushfold" ? "Push / fold" : "No-limit hold’em";
  const players = sess.mode === "pushfold" ? 2 : sess.settings.players;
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
    else if (b.action === "allin") { label = b.label === "Push" ? `Push ${bbOf(L.max_raise_to, big)} bb` : `All-in ${bbOf(L.max_raise_to, big)} bb`; key = gameMode === "pushfold" ? "P" : "A"; }
    else { label = b.label || "Raise"; key = "R"; act = () => { $("raise-box").hidden = false; $("raise-amount").focus(); $("raise-amount").select(); }; }
    // Number keys first (1 push or all-in, 2 fold); the letter keys still work.
    const shown = NUMBER_KEY[b.action] || key;
    return h("button", { class: b.action === "allin" || b.action === "call" ? "primary" : "", "data-key": key, "data-action": b.action, onclick: act }, label, h("kbd", { text: shown }));
  });
  $("actions").replaceChildren(...btns);
  const box = $("raise-box");
  box.hidden = true;
  if (L.can_raise && gameMode !== "pushfold") {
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
  return `${mode === "nl" ? "Hold’em" : "Push/fold"} · ${date.slice(4, 6)}/${date.slice(6)}/${date.slice(0, 4)} ${time.slice(0, 2)}:${time.slice(2, 4)}:${time.slice(4)}`;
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
    h("p", { text: `${rep.mode === "pushfold" ? `Push/fold at ${rep.settings.stack_bb} bb` : `No-limit hold'em, ${rep.settings.players} players, ${rep.settings.opponents}`} · ${r.hands} hands · seed ${rep.seed}` }),
    dl([["Won", fmtBB(r.bb)], ["All-in EV", fmtBB(r.allin_ev_bb)], ["Per hand", r.hands ? `${signed(r.bb_per_hand)} bb` : "—"], ["All-in EV per hand", r.hands ? `${signed(r.allin_ev_bb_per_hand)} bb` : "—"]])];
  if (rep.match?.winner != null) kids.unshift(h("h3", { text: matchOutcome(rep.match) }));
  if (rep.model) { const box = h("div", {}); renderRead(box, rep.model, rep.mode); kids.push(h("h3", { text: "The model's read at the end" }), box); }
  if (rep.model_choices) kids.push(h("p", { class: "note", text: `The model's choices over the session: ${Object.entries(rep.model_choices).map(([k, v]) => `${k.replaceAll("_", " ")} ×${v}`).join(", ")}; fallbacks: ${rep.fallbacks}.` }));
  if (rep.opponents) kids.push(h("h3", { text: "Your opponents" }), h("ul", {}, rep.opponents.map((o) => h("li", { text: `${o.player}: ${o.archetype ? o.archetype.replaceAll("_", " ") : `${o.engine.replaceAll("_", " ")} (${o.kind})`}, ${fmtBB(o.net_bb)}` }))));
  kids.push(h("ul", { class: "note" }, rep.notes.map((n) => h("li", { text: n }))));
  if (rep.report_file) kids.push(h("p", { class: "note" }, "Saved: ", h("code", { text: rep.report_file }), h("br"), "Hands: ", h("code", { text: rep.hands_file })));
  $("report-body").replaceChildren(...kids);
}

// ---------------------------------------------------------------- polling and keys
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
  if (k === "m" && s && s.status !== "ended") { e.preventDefault(); toggleRead(!s.read_on); return; }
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
