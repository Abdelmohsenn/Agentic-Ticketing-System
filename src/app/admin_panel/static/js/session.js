/**
 * The bits of the topbar that every page shares: who is signed in, and the
 * button that signs them out.
 *
 * Split out when the second page arrived. Both pages carry the same #who and
 * #signout markup, and neither should own the other's copy of this.
 */

import { getCurrentAdmin, logout, reloadServers } from "./api.js";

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
 * Wires the "Reload server" button.
 *
 * Confirmed rather than immediate: this restarts the assistant behind every
 * channel -- WhatsApp, Messenger, email, voice and the web widget -- not just
 * this panel. A misclick beside "Sign out" must not do that silently.
 *
 * `confirmLeave` composes as it does for sign-out -- unsaved edits matter here
 * too, since a reload re-reads the YAML from disk and would miss them.
 */
export function wireReloadServer(confirmLeave = () => true) {
  const button = document.getElementById("reload-server");
  if (!button) return;

  button.addEventListener("click", async () => {
    if (!confirmLeave()) return;
    if (!window.confirm("Reload every channel? WhatsApp, Messenger, email, voice and the web chat all restart.")) return;

    // Disabled for the whole sweep: the servers are stopped and started one at
    // a time and each is waited on, so this takes tens of seconds. A live
    // button would let an impatient second click restart everything again
    // mid-restart.
    button.disabled = true;
    const label = button.title;
    button.title = "Restarting servers...";

    try {
      const result = await reloadServers();
      const failed = result.servers.filter((s) => !s.ok);

      window.alert(
        failed.length
          ? `Restarted ${result.servers.length - failed.length}/${result.servers.length}.\n\n` +
            failed.map((s) => `${s.name}: ${s.detail}`).join("\n")
          : `All ${result.servers.length} servers restarted.`,
      );
    } catch (error) {
      window.alert(error.message);
    } finally {
      button.disabled = false;
      button.title = label;
    }
  });
}
