/**
 * The bits of the topbar that every page shares: who is signed in, and the
 * button that signs them out.
 *
 * Split out when the second page arrived. Both pages carry the same #who and
 * #signout markup, and neither should own the other's copy of this.
 */

import { getCurrentAdmin, logout, reloadServers, serverStatuses } from "./api.js";

/** Fills the "Signed in as ..." slot. */
export function showAdmin(admin) {
  const who = document.getElementById("who");
  if (!who) return;

  who.replaceChildren();
  who.append("Signed in as ", Object.assign(document.createElement("strong"), {
    textContent: admin.name || admin.email,
  }));
}

/** Loads the current admin and shows them. */
export async function loadAdmin() {
  const admin = await getCurrentAdmin();
  showAdmin(admin);
  return admin;
}

/**
 * Wires the sign-out button.
 *
 * `confirmLeave` runs first and returning false cancels -- that is how the
 * information page warns about unsaved edits. A page with nothing to lose
 * leaves it out.
 */
export function wireSignOut(confirmLeave = () => true) {
  const button = document.getElementById("signout");
  if (!button) return;

  button.addEventListener("click", async () => {
    if (!confirmLeave()) return;

    button.disabled = true;
    try {
      await logout();
    } catch (error) {
      // Signing out locally still beats leaving them stuck on the page.
      console.error("Sign-out request failed", error);
    }
    location.replace("/login");
  });
}

/**
 * The servers dialog: one row per server, each with its own state and its own
 * restart button.
 *
 * Per-server rather than one "restart everything" button, because these are
 * separate processes serving separate channels. Restarting WhatsApp should not
 * drop a voice call that happens to be in progress.
 *
 * A native <dialog>, so focus trapping, Escape-to-close and the backdrop come
 * from the browser instead of being reimplemented here.
 */

const _LABELS = {
  whatsapp: "WhatsApp",
  messenger: "Messenger",
  voice: "Voice",
  email: "Email",
  streamlit: "Test UI",
};

/** running + healthy -> what to show. Kept apart from the rendering so the
 *  three-state logic reads in one place: a process that is up but not
 *  answering is the case worth seeing, and it is neither "up" nor "down". */
function _state(server) {
  if (!server.running) return { text: "Stopped", cls: "is-stopped" };
  if (server.healthy === false) return { text: "Not responding", cls: "is-unhealthy" };
  // healthy === null means the server has no endpoint to ask (email is a poll
  // loop), so the process table is all the evidence there is.
  return server.healthy === null
    ? { text: "Running", cls: "is-running" }
    : { text: "Healthy", cls: "is-running" };
}

function _row(server, onRestart) {
  const { text, cls } = _state(server);

  const row = document.createElement("div");
  row.className = "server-row";

  const name = document.createElement("span");
  name.className = "server-name";
  name.textContent = _LABELS[server.name] || server.name;

  const status = document.createElement("span");
  status.className = `server-state ${cls}`;
  status.textContent = text;

  const button = document.createElement("button");
  button.type = "button";
  button.className = "btn btn-quiet btn-small";
  button.textContent = server.running ? "Restart" : "Start";
  button.addEventListener("click", () => onRestart(server.name, button));

  row.append(name, status, button);
  return row;
}

export function wireReloadServer(confirmLeave = () => true) {
  const button = document.getElementById("reload-server");
  const dialog = document.getElementById("servers-dialog");
  if (!button || !dialog) return;

  const list = dialog.querySelector("#servers-list");
  const note = dialog.querySelector("#servers-note");

  async function refresh() {
    note.textContent = "";
    list.replaceChildren(Object.assign(document.createElement("p"), {
      className: "servers-loading",
      textContent: "Checking...",
    }));

    try {
      const { servers } = await serverStatuses();
      list.replaceChildren(...servers.map((s) => _row(s, restart)));
    } catch (error) {
      list.replaceChildren();
      note.textContent = error.message;
    }
  }

  async function restart(name, rowButton) {
    if (!window.confirm(`Restart ${_LABELS[name] || name}? Anyone using it right now is disconnected.`)) {
      return;
    }

    // Every button, not just this one: a restart takes tens of seconds and a
    // second one starting mid-way would fight it for the port.
    const buttons = [...list.querySelectorAll("button")];
    buttons.forEach((b) => (b.disabled = true));
    const label = rowButton.textContent;
    rowButton.textContent = "Working...";
    note.textContent = "";

    try {
      const result = await reloadServers(name);
      const server = result.servers[0];
      note.textContent = server ? `${_LABELS[name] || name}: ${server.detail}` : "";
    } catch (error) {
      note.textContent = error.message;
    } finally {
      rowButton.textContent = label;
      buttons.forEach((b) => (b.disabled = false));
      // Re-read rather than trust the result: the restart reports what it did,
      // and this reports what is actually true afterwards.
      await refresh();
    }
  }

  button.addEventListener("click", () => {
    // The information page uses this to warn about unsaved edits -- a reload
    // re-reads the YAML from disk and would miss them.
    if (!confirmLeave()) return;
    dialog.showModal();
    refresh();
  });

  dialog.querySelector("#servers-close").addEventListener("click", () => dialog.close());
}
