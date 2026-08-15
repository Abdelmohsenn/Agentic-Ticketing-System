/**
 * Widget primitives shared by several fields. They live here rather than in
 * fields.js so the branch and program editors can use them without those
 * modules importing each other.
 */

/** Fired when a widget changes structurally (chip added, row removed). */
export const CHANGE_EVENT = "panel:change";

export function notifyChange(element) {
  element.dispatchEvent(new CustomEvent(CHANGE_EVENT, { bubbles: true }));
}

/**
 * Finds an element the widget cannot work without, naming it if it is absent.
 * A missing hook means the script and the markup are different versions.
 */
export function mustFind(root, selector) {
  const element = root.querySelector(selector);
  if (!element) throw new Error(`markup is missing ${selector}`);
  return element;
}

/** Error display, identical for every widget. */
export function errorSlot(fieldEl) {
  const slot = fieldEl.querySelector("[data-error]");

  return {
    setError(message) {
      slot.textContent = message;
      slot.hidden = false;
      fieldEl.setAttribute("data-invalid", "");
    },
    clearError() {
      slot.textContent = "";
      slot.hidden = true;
      fieldEl.removeAttribute("data-invalid");
    },
  };
}

/**
 * A removable list of values rendered as chips.
 *
 * Only the display and removal live here; what feeds it differs per field (a
 * dropdown for branches, a dropdown plus free text for tracks, a text box for
 * social links), so each field wires its own source and calls add().
 *
 * `onChange` fires on add and remove, never on write() -- switching which
 * branch is on screen repaints the chips but changes no data.
 */
export function chipBox(listEl, onChange) {
  const template = document.getElementById("tpl-chip");

  function values() {
    return Array.from(listEl.querySelectorAll("[data-chip-text]"), (el) => el.textContent);
  }

  function append(text) {
    const chip = template.content.firstElementChild.cloneNode(true);
    chip.querySelector("[data-chip-text]").textContent = text;
    chip.querySelector("[data-chip-remove]").setAttribute("aria-label", `Remove ${text}`);
    listEl.append(chip);
  }

  listEl.addEventListener("click", (event) => {
    const remove = event.target.closest("[data-chip-remove]");
    if (!remove) return;
    remove.closest(".chip").remove();
    onChange();
  });

  return {
    values,

    /** Returns false when the value was blank or already present. */
    add(text) {
      const value = (text || "").trim();
      if (!value || values().includes(value)) return false;
      append(value);
      onChange();
      return true;
    },

    write(items) {
      listEl.replaceChildren();
      for (const item of items || []) append(item);
    },
  };
}
