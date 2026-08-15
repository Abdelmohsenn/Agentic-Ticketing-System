/**
 * Wiring: load the facts, track what changed, save only that.
 */

import { ApiError, getInfo, getPreview, saveInfo } from "./api.js";
import { createControllers } from "./fields.js";
import { diff, mergeIntoPristine, setPristine } from "./state.js";
import { CHANGE_EVENT } from "./widgets.js";

const form = document.getElementById("info-form");
const saveButton = document.getElementById("save");
const dirtyState = document.getElementById("dirty-state");
const banner = document.getElementById("banner");
const preview = document.getElementById("preview");

const SAVE_LABEL = saveButton.textContent;

const controllers = createControllers(form);
let dirty = false;

// --- Rendering -------------------------------------------------------------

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

function renderPreview(text) {
  const empty = !text || !text.trim();
  preview.textContent = empty ? "Nothing set yet, so the assistant is told nothing about ITI." : text;
  preview.toggleAttribute("data-empty", empty);
}

// --- Reading and writing the form -----------------------------------------

function readAll() {
  const values = {};
  for (const [name, controller] of controllers) {
    values[name] = controller.read();
  }
  return values;
}

function writeAll(info) {
  for (const [name, controller] of controllers) {
    controller.write(info[name]);
  }
}

function clearAllErrors() {
  for (const controller of controllers.values()) {
    controller.clearError();
  }
}

function updateDirty() {
  dirty = Object.keys(diff(readAll())).length > 0;
  saveButton.disabled = !dirty;
  dirtyState.textContent = dirty ? "Unsaved changes" : "";
  dirtyState.dataset.state = dirty ? "dirty" : "clean";
}

// --- Saving ----------------------------------------------------------------

function setSaving(saving) {
  saveButton.disabled = saving || !dirty;
  saveButton.textContent = saving ? "Saving..." : SAVE_LABEL;
}

function showFieldErrors(error) {
  let firstBad = null;

  for (const [name, message] of Object.entries(error.fieldErrors || {})) {
    const controller = controllers.get(name);
    if (!controller) continue;
    controller.setError(message);
    firstBad = firstBad || controller;
  }

  // The user should land on the problem, not hunt for it.
  if (firstBad) firstBad.focus();
}

async function onSubmit(event) {
  event.preventDefault();
  clearAllErrors();
  hideBanner();

  const invalid = [];
  for (const controller of controllers.values()) {
    const message = controller.validate();
    if (message) {
      controller.setError(message);
      invalid.push(controller);
    }
  }

  if (invalid.length > 0) {
    showBanner("Fix the highlighted fields, then save again.", "error");
    invalid[0].focus();
    return;
  }

  const payload = diff(readAll());
  if (Object.keys(payload).length === 0) return;

  setSaving(true);

  try {
    const result = await saveInfo(payload);

    // Mirror the server's merge rather than re-fetching: it applied exactly
    // this payload on top of exactly this baseline.
    mergeIntoPristine(payload);
    renderPreview(result.preview);
    updateDirty();

    const count = (result.updated || Object.keys(payload)).length;
    showBanner(
      `Saved ${count} field${count === 1 ? "" : "s"}. The assistant keeps answering with its old text until the chat app restarts.`,
      "warn",
    );
  } catch (error) {
    if (error instanceof ApiError) {
      showBanner(error.message, "error");
      showFieldErrors(error);
    } else {
      console.error("Unexpected failure while saving", error);
      showBanner("Something went wrong while saving. Please try again.", "error");
    }
  } finally {
    setSaving(false);
  }
}

// --- Boot ------------------------------------------------------------------

async function load() {
  hideBanner();

  try {
    // Independent reads, so do not make one wait for the other.
    const [info, previewResult] = await Promise.all([getInfo(), getPreview()]);

    writeAll(info);
    // Baseline from the populated form, not the raw response: read() trims and
    // normalises, and a freshly loaded form must register as clean.
    setPristine(readAll());
    renderPreview(previewResult.preview);
    updateDirty();
  } catch (error) {
    const message =
      error instanceof ApiError
        ? error.message
        : "Could not load the current settings.";
    if (!(error instanceof ApiError)) console.error(error);

    showBanner(message, "error", { label: "Retry", onClick: load });
    preview.textContent = "";
  }
}

form.addEventListener("submit", onSubmit);
form.addEventListener("input", updateDirty);
form.addEventListener(CHANGE_EVENT, updateDirty);

window.addEventListener("beforeunload", (event) => {
  if (!dirty) return;
  event.preventDefault();
  event.returnValue = "";
});

load();
