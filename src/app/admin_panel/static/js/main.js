/**
 * Wiring: load the facts, track what changed, save only that.
 */

import { ApiError, getCurrentAdmin, getInfo, logout, saveInfo } from "./api.js";
import { createControllers } from "./fields.js";
import { diff, mergeIntoPristine, setPristine } from "./state.js";
import { CHANGE_EVENT } from "./widgets.js";

const form = document.getElementById("info-form");
const saveButton = document.getElementById("save");
const dirtyState = document.getElementById("dirty-state");
const banner = document.getElementById("banner");
const who = document.getElementById("who");
const signOutButton = document.getElementById("signout");

const SAVE_LABEL = saveButton.textContent;

// Bumped whenever these files change, so a stale browser is obvious in the
// console rather than looking like one broken feature.
const BUILD = "2026-08-15.3";
console.info(`ITI admin panel, build ${BUILD}`);

let controllers;
try {
  controllers = createControllers(form);
} catch (error) {
  console.error(error);
  const notice = document.getElementById("banner");
  notice.textContent =
    "This page is out of date: your browser is running an older copy of it. " +
    "Reload with Ctrl+Shift+R (Cmd+Shift+R on a Mac).";
  notice.dataset.tone = "error";
  notice.hidden = false;
  throw error;
}

let dirty = false;
// Until the current values are safely in hand, saving would post a form full of
// blanks over real data. Nothing is savable before a successful load.
let loaded = false;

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

/** Lets fields that depend on another field catch up (branch editor on branches). */
function syncAll(values) {
  for (const controller of controllers.values()) {
    if (controller.sync) controller.sync(values);
  }
}

function updateDirty() {
  const values = readAll();
  syncAll(values);

  dirty = loaded && Object.keys(diff(values)).length > 0;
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
    updateDirty();

    const count = (result.updated || Object.keys(payload)).length;
    showBanner(
      `Saved ${count} change${count === 1 ? "" : "s"}. The assistant keeps giving out the old information until the chat app is restarted.`,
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
    // Independent reads, so neither waits on the other.
    const [info, admin] = await Promise.all([getInfo(), getCurrentAdmin()]);

    who.replaceChildren();
    who.append("Signed in as ", Object.assign(document.createElement("strong"), {
      textContent: admin.name || admin.email,
    }));

    writeAll(info);
    // Baseline from the populated form, not the raw response: read() trims and
    // normalises, and a freshly loaded form must register as clean.
    setPristine(readAll());
    loaded = true;
    updateDirty();
  } catch (error) {
    const message =
      error instanceof ApiError ? error.message : "Could not load the current settings.";
    if (!(error instanceof ApiError)) console.error(error);

    loaded = false;
    updateDirty();
    showBanner(`${message} Nothing can be saved until this loads.`, "error", {
      label: "Retry",
      onClick: load,
    });
  }
}

signOutButton.addEventListener("click", async () => {
  if (dirty && !window.confirm("You have unsaved changes. Sign out anyway?")) return;

  signOutButton.disabled = true;
  try {
    await logout();
  } catch (error) {
    // Signing out locally still beats leaving them stuck on the page.
    console.error("Sign-out request failed", error);
  }
  // Past this point nothing should warn about losing edits.
  dirty = false;
  location.replace("/login");
});

form.addEventListener("submit", onSubmit);
form.addEventListener("input", updateDirty);
form.addEventListener("change", updateDirty);
form.addEventListener(CHANGE_EVENT, updateDirty);

window.addEventListener("beforeunload", (event) => {
  if (!dirty) return;
  event.preventDefault();
  event.returnValue = "";
});

load();
