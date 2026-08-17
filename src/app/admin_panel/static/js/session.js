/**
 * The bits of the topbar that every page shares: who is signed in, and the
 * button that signs them out.
 *
 * Split out when the second page arrived. Both pages carry the same #who and
 * #signout markup, and neither should own the other's copy of this.
 */

import { getCurrentAdmin, logout } from "./api.js";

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
