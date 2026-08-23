/**
 * Chat analytics: the headline counts, the daily trend, and the log of
 * exchanges underneath them.
 *
 * The whole page reads one window, chosen once in the page head. Changing it
 * refetches everything, so the counts, the charts and the table can never be
 * describing three different periods at the same time.
 *
 * Everything a user or the model wrote goes in with textContent. A question is
 * whatever somebody typed into WhatsApp, which may well be markup, and this
 * page shows it to an administrator.
 */

import { ApiError, analyticsMessages, analyticsStats, analyticsThread } from "./api.js";
import { drawChart } from "./chart.js";
import { loadAdmin, wireReloadServer, wireSignOut } from "./session.js";

const banner = document.getElementById("banner");
const daysSelect = document.getElementById("days");
const coverageNote = document.getElementById("coverage-note");

const msgFilters = document.getElementById("msg-filters");
const msgQ = document.getElementById("msg-q");
const msgChannel = document.getElementById("msg-channel");
const msgOnlyInquiries = document.getElementById("msg-only-inquiries");
const msgRows = document.getElementById("msg-rows");
const msgTemplate = document.getElementById("tpl-msg");
const turnTemplate = document.getElementById("tpl-turn");

const pagerStatus = document.getElementById("pager-status");
const prevButton = document.getElementById("page-prev");
const nextButton = document.getElementById("page-next");

const dialog = document.getElementById("thread-dialog");
const threadTitle = document.getElementById("thread-title");
const threadMeta = document.getElementById("thread-meta");
const threadBody = document.getElementById("thread-body");

// Validated in the dataviz palette checker against this panel's white surface:
// adjacent CVD separation 20.8 (protan), normal-vision 29.9, both well over the
// floor, and both inside the lightness band with enough chroma to read as data
// rather than as ink. The navy in the brand palette fails both -- it is a text
// colour, and as a fill it reads as a shadow.
const INQUIRY_COLOR = "#c4162e";
const TICKET_COLOR = "#2b6cb0";

const PAGE_SIZE = 50;

// How each channel is spelled for a reader. The stored values are lowercase
// identifiers written by application code, and "whatsapp" in a table of proper
// nouns reads as a typo.
//
// A lookup with a fallback rather than a capitalise() helper: "WhatsApp" has a
// capital in the middle, and any rule general enough to get that right would
// also mangle the next channel someone adds. An unrecognised name is shown
// exactly as stored, which is the honest thing to do with a value that came out
// of the database.
const CHANNEL_LABELS = {
  web: "Web",
  whatsapp: "WhatsApp",
  messenger: "Messenger",
  email: "Email",
  voice: "Voice",
  unknown: "Unknown",
};

function channelLabel(name) {
  return CHANNEL_LABELS[name] || name;
}

// One page's worth of filter state. Kept here rather than read out of the DOM
// at fetch time so that a half-typed search box cannot change what "Next" asks
// for mid-page.
const state = { days: 30, offset: 0, q: "", channel: "", onlyInquiries: false, total: 0 };

let latestDaily = [];

// --- Banner ----------------------------------------------------------------

function showBanner(message, tone, action = null) {
  banner.replaceChildren(document.createTextNode(message));
  banner.dataset.tone = tone;
  banner.hidden = false;

  if (!action) return;

  const button = document.createElement("button");
  button.type = "button";
  button.className = "btn btn-quiet";
  button.textContent = action.label;
  button.addEventListener("click", action.onClick);
  banner.append(button);
}

function hideBanner() {
  banner.hidden = true;
  banner.replaceChildren();
}

// --- Formatting ------------------------------------------------------------

const WHEN = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});

function formatWhen(iso) {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : WHEN.format(date);
}

function truncate(text, limit) {
  const flat = (text || "").replace(/\s+/g, " ").trim();
  return flat.length > limit ? `${flat.slice(0, limit - 1)}…` : flat;
}

// Both tolerate a missing element on purpose. These run inside renderStats,
// so without the guard removing one stat card from the HTML throws a
// TypeError mid-render and the whole page reports "Could not load the
// analytics" -- a deleted card should cost that card, not the page.
function setNumber(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = Number(value).toLocaleString();
}

function setNote(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

function percent(part, whole) {
  if (!whole) return null;
  return Math.round((part / whole) * 100);
}

// --- Stats -----------------------------------------------------------------

function renderStats(data) {
  setNumber("stat-messages", data.messages);
  setNumber("stat-inquiries", data.inquiries);
  setNumber("stat-other", data.other_messages);
  setNumber("stat-tickets", data.tickets);

  // Messages is the only total here, and the two tables behind it are added
  // together to get it. Saying so under the number stops it being read as
  // "questions", which is the card immediately next to it.
  setNote("stat-messages-note", "every turn on every channel");

  const inquiryShare = percent(data.inquiries, data.messages);
  setNote(
    "stat-inquiries-note",
    inquiryShare === null ? "no traffic in this period" : `${inquiryShare}% of all messages needed the knowledge base`,
  );

  // Broken into its two halves. They are measured differently -- the ticket
  // flow is stored rows, the greetings are a tally with no text -- and a reader
  // deciding whether to trust the split should be able to see it.
  setNote(
    "stat-other-note",
    `${data.ticket_turns.toLocaleString()} ticket flow · ${data.smalltalk.toLocaleString()} greetings`,
  );

  // Conversations as well as tickets: one conversation filing three tickets
  // usually means the first one missed what the person wanted, and that is
  // invisible in the raw count.
  const threads = data.ticket_threads;
  setNote(
    "stat-tickets-note",
    `from ${threads.toLocaleString()} conversation${threads === 1 ? "" : "s"}`,
  );

  // Said out loud rather than folded into the totals. These are rows written
  // before the channels classified their own turns; they are counted in
  // "other messages" for want of anywhere honest to put them, and the page says
  // so rather than letting them pass as ticket-flow turns.
  if (data.unclassified > 0) {
    coverageNote.hidden = false;
    coverageNote.textContent =
      `${data.unclassified.toLocaleString()} exchange${data.unclassified === 1 ? " was" : "s were"} never classified ` +
      `and count under "other messages" rather than as inquiries.`;
  } else {
    coverageNote.hidden = true;
  }

  // The label is for reading, the value is the API filter and must stay the
  // raw stored name. Every known channel is listed even at zero, so the filter
  // shows the same options whatever the period holds.
  const channels = data.channels || [];
  const current = msgChannel.value;
  msgChannel.replaceChildren(new Option("All channels", ""));
  for (const row of channels) {
    const label = `${channelLabel(row.channel)} (${row.messages.toLocaleString()})`;
    msgChannel.append(new Option(label, row.channel));
  }
  msgChannel.value = current;

  renderChannels(channels);
}

/**
 * The same four numbers as the cards, split by where the traffic arrived.
 *
 * Channel names come from the database and are written with textContent like
 * everything else on this page, even though today they are one of five fixed
 * strings set in application code.
 */
function renderChannels(channels) {
  const body = document.getElementById("channel-rows");
  body.replaceChildren();

  if (channels.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "table-empty";
    td.textContent = "No traffic on any channel in this period.";
    tr.append(td);
    body.append(tr);
    return;
  }

  for (const row of channels) {
    const tr = document.createElement("tr");
    // Dimmed rather than hidden when a channel carried nothing. A surface that
    // is live but silent and one that was never wired up look identical if the
    // row simply is not drawn, and they need very different responses.
    if (row.messages === 0) tr.dataset.quiet = "true";

    const cells = [channelLabel(row.channel), row.messages, row.inquiries, row.other, row.tickets];
    for (const value of cells) {
      const td = document.createElement("td");
      td.textContent = typeof value === "number" ? value.toLocaleString() : value;
      tr.append(td);
    }
    body.append(tr);
  }
}

function renderCharts(daily) {
  latestDaily = daily;

  drawChart(
    document.getElementById("chart-inquiries"),
    daily.map((d) => ({ day: d.day, value: d.inquiries })),
    { color: INQUIRY_COLOR, label: "inquiries" },
  );
  drawChart(
    document.getElementById("chart-tickets"),
    daily.map((d) => ({ day: d.day, value: d.tickets })),
    { color: TICKET_COLOR, label: "tickets" },
  );

  const body = document.getElementById("daily-table");
  body.replaceChildren();
  for (const row of daily) {
    const tr = document.createElement("tr");
    for (const value of [row.day, row.messages, row.inquiries, row.other, row.tickets]) {
      const td = document.createElement("td");
      td.textContent = typeof value === "number" ? value.toLocaleString() : value;
      tr.append(td);
    }
    body.append(tr);
  }
}

// --- The exchange log ------------------------------------------------------

/**
 * How one turn ended, in a word.
 *
 * "Answered" here is the same estimate the headline number uses, and it is
 * shown as a quiet chip rather than a tick so it does not read as a verdict.
 */
function outcomeOf(row) {
  if (row.escalated) return { text: "Ticket opened", tone: "warn" };
  if (row.is_inquiry === null) return { text: "Not classified", tone: "muted" };
  // Not "small talk". Greetings never reach this table at all, so a stored turn
  // that needed no knowledge base is the ticket flow: an ID, a phone number, a
  // confirmation.
  if (row.is_inquiry === false) return { text: "Ticket flow", tone: "muted" };
  if (row.chunks_found === null) return { text: "No lookup", tone: "muted" };
  if (row.chunks_found === 0) return { text: "Nothing retrieved", tone: "error" };
  return { text: "Answered", tone: "ok" };
}

function renderMessages(payload) {
  msgRows.replaceChildren();

  if (payload.items.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "table-empty";
    td.textContent = "No exchanges match these filters.";
    tr.append(td);
    msgRows.append(tr);
  }

  for (const row of payload.items) {
    const tr = msgTemplate.content.firstElementChild.cloneNode(true);

    const when = tr.querySelector("[data-when]");
    when.dateTime = row.asked_at;
    when.textContent = formatWhen(row.asked_at);

    const question = tr.querySelector("[data-question]");
    question.textContent = truncate(row.question, 110);
    question.addEventListener("click", () => openThread(row.thread_id));

    tr.querySelector("[data-answer]").textContent = truncate(row.answer, 110);
    tr.querySelector("[data-channel]").textContent = channelLabel(row.channel || "unknown");

    const outcome = outcomeOf(row);
    const cell = tr.querySelector("[data-outcome]");
    const chip = document.createElement("span");
    chip.className = "outcome";
    chip.dataset.tone = outcome.tone;
    chip.textContent = outcome.text;
    cell.append(chip);

    if (row.tools_used && row.tools_used.length) {
      const tools = document.createElement("span");
      tools.className = "outcome-tools";
      tools.textContent = row.tools_used.join(", ");
      cell.append(tools);
    }

    msgRows.append(tr);
  }

  state.total = payload.total;

  const first = payload.total === 0 ? 0 : state.offset + 1;
  const last = state.offset + payload.count;
  pagerStatus.textContent =
    payload.total === 0 ? "" : `Showing ${first.toLocaleString()}–${last.toLocaleString()} of ${payload.total.toLocaleString()}`;

  prevButton.disabled = state.offset === 0;
  nextButton.disabled = last >= payload.total;
}

// --- Conversation drill-down -----------------------------------------------

async function openThread(threadId) {
  threadTitle.textContent = "Conversation";
  threadMeta.textContent = threadId;
  threadBody.replaceChildren(Object.assign(document.createElement("p"), {
    className: "hint",
    textContent: "Loading…",
  }));
  dialog.showModal();

  let data;
  try {
    data = await analyticsThread(threadId);
  } catch (error) {
    const message = error instanceof ApiError ? error.message : "Could not load that conversation.";
    if (!(error instanceof ApiError)) console.error(error);
    threadBody.replaceChildren(Object.assign(document.createElement("p"), {
      className: "banner",
      textContent: message,
    }));
    return;
  }

  // A count now, not a list of ticket records. The ticket ids lived in
  // `ticket_events`, which is gone; the turns that opened them are in the
  // transcript below, chipped "Ticket opened".
  const tickets = data.tickets;
  threadMeta.textContent =
    `${threadId} · ${data.count} exchange${data.count === 1 ? "" : "s"}` +
    (tickets ? ` · ${tickets} ticket${tickets === 1 ? "" : "s"} opened` : "");

  threadBody.replaceChildren();
  for (const row of data.items) {
    const turn = turnTemplate.content.firstElementChild.cloneNode(true);
    turn.querySelector("[data-q]").textContent = row.question;
    turn.querySelector("[data-a]").textContent = row.answer;

    const outcome = outcomeOf(row);
    const bits = [formatWhen(row.asked_at), outcome.text];
    if (row.chunks_found !== null) bits.push(`${row.chunks_found} chunk${row.chunks_found === 1 ? "" : "s"} retrieved`);
    if (row.tools_used && row.tools_used.length) bits.push(`tools: ${row.tools_used.join(", ")}`);
    turn.querySelector("[data-meta]").textContent = bits.join(" · ");

    threadBody.append(turn);
  }
}

// --- Loading ---------------------------------------------------------------

async function loadMessages() {
  const payload = await analyticsMessages({
    limit: PAGE_SIZE,
    offset: state.offset,
    q: state.q,
    channel: state.channel,
    onlyInquiries: state.onlyInquiries,
    days: state.days,
  });
  renderMessages(payload);
}

async function load() {
  hideBanner();

  try {
    const [stats] = await Promise.all([analyticsStats(state.days), loadAdmin()]);
    renderStats(stats);
    renderCharts(stats.daily || []);
    await loadMessages();
  } catch (error) {
    const message = error instanceof ApiError ? error.message : "Could not load the analytics.";
    if (!(error instanceof ApiError)) console.error(error);
    showBanner(message, "error", { label: "Retry", onClick: load });
  }
}

async function reloadMessages() {
  try {
    await loadMessages();
  } catch (error) {
    const message = error instanceof ApiError ? error.message : "Could not load the exchanges.";
    if (!(error instanceof ApiError)) console.error(error);
    showBanner(message, "error", { label: "Retry", onClick: reloadMessages });
  }
}

// --- Wiring ----------------------------------------------------------------

daysSelect.addEventListener("change", () => {
  state.days = Number(daysSelect.value);
  state.offset = 0;
  load();
});

msgFilters.addEventListener("submit", (event) => {
  event.preventDefault();
  state.q = msgQ.value.trim();
  state.channel = msgChannel.value;
  state.onlyInquiries = msgOnlyInquiries.checked;
  state.offset = 0;
  reloadMessages();
});

prevButton.addEventListener("click", () => {
  state.offset = Math.max(0, state.offset - PAGE_SIZE);
  reloadMessages();
});

nextButton.addEventListener("click", () => {
  state.offset += PAGE_SIZE;
  reloadMessages();
});

document.getElementById("thread-close").addEventListener("click", () => dialog.close());

// Redraw on resize: the SVG is built at the container's real pixel width, so it
// does not stretch on its own. Debounced, because a drag fires this constantly
// and each redraw rebuilds both charts.
let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => latestDaily.length && renderCharts(latestDaily), 150);
});

wireSignOut();
wireReloadServer();
load();
