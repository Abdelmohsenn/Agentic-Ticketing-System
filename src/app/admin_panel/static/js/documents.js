/**
 * Knowledge documents: one accordion of scopes, one Import button per track.
 *
 * Uploading is not the end of the work. The server accepts the PDF, answers
 * straight away, and then extracts it and rewrites the knowledge base in the
 * background -- so every upload is followed by polling that track's job until
 * it settles. A row therefore shows one of four things: no document, a stored
 * document, work in progress, or how the last attempt ended.
 *
 * The track list comes from the server rather than a table in here. Adding a
 * track to the knowledge base is then enough to make it appear, which is the
 * same reason kb_writer.list_tracks() exists.
 */

import {
  addTrack,
  ApiError,
  deleteTrack,
  listTracks,
  reingestJob,
  reingestKnowledgeBase,
  renameTrack,
  trackJob,
  uploadTrackDocument,
} from "./api.js";
import { loadAdmin, wireReloadServer, wireSignOut } from "./session.js";

const scopesEl = document.getElementById("scopes");
const banner = document.getElementById("banner");
const scopeTemplate = document.getElementById("tpl-scope");
const trackTemplate = document.getElementById("tpl-track");
const reingestBtn = document.getElementById("reingest-btn");

// Mirrors track_documents.MAX_UPLOAD_BYTES. Checked here as well as on the
// server so a 30 MB file is refused instantly instead of after the upload.
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

// How often to ask whether a background extraction has finished. Extraction
// runs an LLM over the whole brochure, so it takes seconds, not milliseconds --
// polling faster would only add load.
const POLL_INTERVAL_MS = 2000;
// Roughly five minutes. A job still running after that has almost certainly
// died in a way that never wrote its result, and saying so beats a spinner
// that turns forever.
const MAX_POLLS = 150;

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

function formatSize(bytes) {
  if (!Number.isFinite(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * What this row should say, and how it should look.
 *
 * A running job outranks the stored document: the file on disk is already the
 * new one, and reporting it as settled while it is still being processed would
 * claim the knowledge base had changed when it has not.
 */
function describeState(row) {
  const job = row.job;
  const doc = row.document;

  if (job && job.state === "running") {
    return { text: "Processing the uploaded document...", tone: "busy" };
  }
  if (job && job.state === "failed") {
    // A failed extraction still leaves the PDF on the server, and that file is
    // exactly what someone needs to look at to work out why it failed.
    return { text: job.message || "The last upload failed.", tone: "error", viewable: Boolean(doc) };
  }
  if (doc) {
    const parts = [doc.filename, formatSize(doc.size_bytes)].filter(Boolean);
    const tone = doc.status === "failed" ? "error" : "ok";
    return { text: parts.join(" - "), tone, viewable: true };
  }
  return { text: "No document", tone: "muted" };
}

/**
 * A link that opens the stored PDF.
 *
 * The URL is versioned by the upload time so that replacing a document does not
 * leave the browser showing the previous one out of its cache -- the path never
 * changes, only the file behind it.
 */
function viewLink(row, label) {
  const stamp = (row.document && row.document.uploaded_at) || row.uploadedAt || "";
  const link = document.createElement("a");
  link.className = "track-view";
  link.href = `/admin/tracks/${row.track_id}/document${stamp ? `?v=${encodeURIComponent(stamp)}` : ""}`;
  link.target = "_blank";
  // Without this the new tab keeps a handle on this one via window.opener.
  link.rel = "noopener noreferrer";
  link.textContent = label;
  link.title = "Open the uploaded PDF in a new tab";
  return link;
}

// --- Rendering -------------------------------------------------------------

/** Groups the flat server list into scopes, keeping the file's order. */
function groupByScope(rows) {
  const scopes = new Map();
  for (const row of rows) {
    if (!scopes.has(row.category)) scopes.set(row.category, []);
    scopes.get(row.category).push(row);
  }
  return scopes;
}

function paintTrack(trackEl, row) {
  const { text, tone, viewable } = describeState(row);
  const docEl = trackEl.querySelector("[data-track-doc]");
  docEl.dataset.tone = tone;

  // Built as nodes rather than markup: the filename comes from whoever uploaded
  // it, and putting it through innerHTML would run whatever they named it.
  //
  // The link sits beside the status rather than wrapping it. Turning the text
  // itself into a link works for a filename but not for "The document had no
  // readable text.", which is a sentence, not the name of something to open.
  docEl.replaceChildren(document.createTextNode(text));
  if (viewable) {
    docEl.append(" ", viewLink(row, "View PDF"));
  }

  const busy = Boolean(row.job && row.job.state === "running");
  const label = trackEl.querySelector("[data-import-label]");
  const input = trackEl.querySelector("[data-track-file]");

  label.textContent = busy ? "Working..." : row.document ? "Replace" : "Import";
  input.disabled = busy;
  trackEl.querySelector(".track-import").classList.toggle("is-disabled", busy);
}

/** Swap the name for an editable field, or back again. */
function setRenaming(trackEl, on) {
  const nameEl = trackEl.querySelector("[data-track-name]");
  const input = trackEl.querySelector("[data-track-rename]");
  const button = trackEl.querySelector("[data-track-edit]");

  nameEl.hidden = on;
  input.hidden = !on;
  button.hidden = on;

  if (on) {
    input.value = nameEl.textContent;
    input.focus();
    input.select();
  }
}

async function commitRename(row, trackEl) {
  const input = trackEl.querySelector("[data-track-rename]");
  const name = input.value.trim();

  if (!name || name === row.track) {
    setRenaming(trackEl, false);
    return;
  }

  input.disabled = true;
  try {
    const result = await renameTrack(row.track_id, name);

    // The row object is the source of truth for every later paint, so it has
    // to move with the server rather than only the text on screen.
    row.track = result.new_name;
    trackEl.querySelector("[data-track-name]").textContent = result.new_name;

    // Not "saved": the knowledge base has the new name but the vector store
    // still answers under the old one, and an admin who is not told that will
    // read the next stale answer as a bug.
    showBanner(result.applies || `Renamed to "${result.new_name}".`, "warn");
  } catch (error) {
    const message =
      error instanceof ApiError ? error.message : "Could not rename this track.";
    showBanner(message, "error");
  } finally {
    input.disabled = false;
    setRenaming(trackEl, false);
  }
}

/** Re-count a scope's tracks and word the heading as buildScope does. */
function updateScopeCount(scopeEl) {
  const section = scopeEl.closest(".scope");
  if (!section) return;

  const remaining = section.querySelectorAll(".track").length;
  const countEl = section.querySelector("[data-scope-count]");
  // Worded as buildScope words it, or the heading reads "5" where every other
  // scope reads "5 tracks".
  if (countEl) {
    countEl.textContent = `${remaining} track${remaining === 1 ? "" : "s"}`;
  }
}

async function confirmDelete(row, trackEl) {
  // A confirm() rather than a quiet delete: this removes a track's whole
  // description and its uploaded document, and the panel offers no way back --
  // recovery means a file in data/kb_backups and someone at a terminal.
  const ok = window.confirm(
    `Delete "${row.track}"?\n\n` +
      "This removes the track from the knowledge base along with any document " +
      "uploaded for it. It cannot be undone from here."
  );
  if (!ok) return;

  const button = trackEl.querySelector("[data-track-delete]");
  button.disabled = true;

  try {
    const result = await deleteTrack(row.track_id);

    // Drop the row in place. Re-fetching the whole list would collapse every
    // open scope and lose the admin's place in it.
    //
    // An emptied scope stays on the page, because its add form is the only way
    // to put a track back into it -- removing the section would make deleting
    // a scope's last track a one-way door.
    const scopeEl = trackEl.closest("[data-scope-body]");
    trackEl.remove();
    if (scopeEl) updateScopeCount(scopeEl);

    showBanner(
      result.applies || `Deleted "${result.track}".`,
      "warn"
    );
  } catch (error) {
    button.disabled = false;
    const message =
      error instanceof ApiError ? error.message : "Could not delete this track.";
    showBanner(message, "error");
  }
}

function buildTrack(row) {
  const trackEl = trackTemplate.content.firstElementChild.cloneNode(true);

  trackEl.querySelector("[data-track-name]").textContent = row.track;
  // trackEl.querySelector("[data-track-id]").textContent = `#${row.track_id}`;

  const input = trackEl.querySelector("[data-track-file]");
  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    // Reset immediately, so choosing the same file twice still fires a change
    // event -- otherwise a retry after a failure looks like a dead button.
    input.value = "";
    if (file) startUpload(row, trackEl, file);
  });

  trackEl
    .querySelector("[data-track-edit]")
    .addEventListener("click", () => setRenaming(trackEl, true));

  trackEl
    .querySelector("[data-track-delete]")
    .addEventListener("click", () => confirmDelete(row, trackEl));

  const renameInput = trackEl.querySelector("[data-track-rename]");
  renameInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      commitRename(row, trackEl);
    } else if (event.key === "Escape") {
      setRenaming(trackEl, false);
    }
  });
  // Clicking away commits too. Leaving the field open after the admin has
  // moved on would let a second click land on a different row's pencil while
  // this one still looks editable.
  renameInput.addEventListener("blur", () => {
    if (!renameInput.hidden) commitRename(row, trackEl);
  });

  paintTrack(trackEl, row);
  return trackEl;
}

async function submitNewTrack(scopeName, scopeEl) {
  const input = scopeEl.querySelector("[data-add-name]");
  const button = scopeEl.querySelector("[data-add-submit]");
  const name = input.value.trim();
  if (!name) return;

  input.disabled = true;
  button.disabled = true;

  try {
    const result = await addTrack(name, scopeName);

    // Appended rather than re-fetched, for the same reason delete removes its
    // row in place: reloading would collapse every open scope and lose where
    // the admin was. The row is built from the server's answer, so its
    // track_id is the one the server allocated.
    const list = scopeEl.querySelector("[data-tracks]");
    list.append(
      buildTrack({
        track_id: result.track_id,
        track: result.track,
        category: result.category,
        document: null,
        job: null,
      })
    );
    updateScopeCount(scopeEl);

    input.value = "";
    showBanner(result.applies || `Added "${result.track}".`, "warn");
  } catch (error) {
    const message =
      error instanceof ApiError ? error.message : "Could not add this track.";
    showBanner(message, "error");
  } finally {
    input.disabled = false;
    button.disabled = false;
    input.focus();
  }
}

function buildScope(name, rows, index) {
  const scopeEl = scopeTemplate.content.firstElementChild.cloneNode(true);

  scopeEl.querySelector("[data-scope-name]").textContent = name;
  scopeEl.querySelector("[data-scope-count]").textContent =
    `${rows.length} track${rows.length === 1 ? "" : "s"}`;

  const list = scopeEl.querySelector("[data-tracks]");
  for (const row of rows) list.append(buildTrack(row));

  scopeEl.querySelector("[data-add-form]").addEventListener("submit", (event) => {
    // The form exists for the Enter key and the required-field check; the
    // page never navigates, so the default submit has to be stopped.
    event.preventDefault();
    submitNewTrack(name, scopeEl);
  });

  const toggle = scopeEl.querySelector(".scope-toggle");
  toggle.addEventListener("click", () => {
    setOpen(scopeEl, toggle.getAttribute("aria-expanded") !== "true");
  });

  // The first scope starts open, so the page never opens on a wall of closed
  // bars with nothing to look at.
  setOpen(scopeEl, index === 0);
  return scopeEl;
}

/** Opens one scope and closes the rest -- the reference behaves this way. */
function setOpen(scopeEl, open) {
  if (open) {
    for (const other of scopesEl.querySelectorAll(".scope")) {
      if (other !== scopeEl) setOpen(other, false);
    }
  }
  scopeEl.classList.toggle("is-open", open);
  scopeEl.querySelector(".scope-toggle").setAttribute("aria-expanded", String(open));
  scopeEl.querySelector("[data-scope-body]").hidden = !open;
}

function render(rows) {
  scopesEl.replaceChildren();
  let index = 0;
  for (const [name, tracks] of groupByScope(rows)) {
    scopesEl.append(buildScope(name, tracks, index));
    index += 1;
  }
}

// --- Uploading -------------------------------------------------------------

function rejectFile(file) {
  if (file.size === 0) return "That file is empty.";
  if (file.size > MAX_UPLOAD_BYTES) {
    return `That file is ${formatSize(file.size)}. The limit is 10 MB.`;
  }
  // The extension is a hint, not proof -- the server reads the first bytes and
  // is the one that decides. This only saves an obviously wrong upload.
  if (!/\.pdf$/i.test(file.name)) return "Only PDF files can be uploaded.";
  return null;
}

async function startUpload(row, trackEl, file) {
  hideBanner();

  const problem = rejectFile(file);
  if (problem) {
    row.job = { state: "failed", message: problem };
    paintTrack(trackEl, row);
    return;
  }

  row.job = { state: "running", message: "" };
  paintTrack(trackEl, row);

  try {
    await uploadTrackDocument(row.track_id, file);
  } catch (error) {
    const message =
      error instanceof ApiError ? error.message : "The upload could not be sent.";
    if (!(error instanceof ApiError)) console.error(error);
    row.job = { state: "failed", message };
    paintTrack(trackEl, row);
    return;
  }

  // Accepted. The file is stored; what happens to it now is the job's business.
  row.document = { filename: file.name, size_bytes: file.size };
  // Versions the view link, so opening it shows the file just uploaded rather
  // than the one the browser cached under the same URL a moment ago.
  row.uploadedAt = String(Date.now());
  await followJob(row, trackEl);
}

/** Polls until the background extraction settles, repainting as it goes. */
async function followJob(row, trackEl) {
  for (let attempt = 0; attempt < MAX_POLLS; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));

    let job;
    try {
      job = await trackJob(row.track_id);
    } catch (error) {
      // A single failed poll says nothing about the job, which is still running
      // on the server. Keep asking; only give up when the attempts run out.
      console.error(`Could not read the job for track ${row.track_id}`, error);
      continue;
    }

    row.job = job;
    paintTrack(trackEl, row);

    if (job.state !== "running") {
      if (job.state === "succeeded") {
        showBanner(
          `${row.track}: ${job.message || "the knowledge base was updated."}`,
          "warn",
        );
      }
      return;
    }
  }

  row.job = {
    state: "failed",
    message: "Still processing after several minutes. Reload to check again.",
  };
  paintTrack(trackEl, row);
}

// --- Re-ingest ---------------------------------------------------------

/** Polls the whole-KB job the same way followJob() polls a track's. */
async function followReingestJob() {
  for (let attempt = 0; attempt < MAX_POLLS; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));

    let job;
    try {
      job = await reingestJob();
    } catch (error) {
      console.error("Could not read the re-ingest job", error);
      continue;
    }

    if (job.state !== "running") {
      reingestBtn.disabled = false;
      reingestBtn.textContent = "Re-ingest knowledge base";
      if (job.state === "succeeded") {
        showBanner(job.message || "The knowledge base was re-ingested.", "warn");
      } else {
        showBanner(job.message || "Re-ingest failed.", "error");
      }
      return;
    }
  }

  reingestBtn.disabled = false;
  reingestBtn.textContent = "Re-ingest knowledge base";
  showBanner("Still processing after several minutes. Reload to check again.", "error");
}

async function startReingest() {
  hideBanner();
  reingestBtn.disabled = true;
  reingestBtn.textContent = "Re-ingesting…";

  try {
    await reingestKnowledgeBase();
  } catch (error) {
    const message =
      error instanceof ApiError ? error.message : "Could not start the re-ingest.";
    if (!(error instanceof ApiError)) console.error(error);
    reingestBtn.disabled = false;
    reingestBtn.textContent = "Re-ingest knowledge base";
    showBanner(message, "error");
    return;
  }

  await followReingestJob();
}

reingestBtn.addEventListener("click", startReingest);

// --- Boot ------------------------------------------------------------------

async function load() {
  hideBanner();

  try {
    const [{ tracks }] = await Promise.all([listTracks(), loadAdmin()]);
    render(tracks || []);
  } catch (error) {
    const message =
      error instanceof ApiError ? error.message : "Could not load the track list.";
    if (!(error instanceof ApiError)) console.error(error);

    scopesEl.replaceChildren();
    showBanner(message, "error", { label: "Retry", onClick: load });
  }
}

wireSignOut();
wireReloadServer();
load();
