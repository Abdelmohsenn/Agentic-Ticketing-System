/**
 * Widget primitives shared by the plain list fields and by the nested branch
 * editor. They live here rather than in fields.js so branch-tracks.js can use
 * them without the two modules importing each other.
 */

/** Fired when a widget changes structurally (chip added, branch removed). */
export const CHANGE_EVENT = "panel:change";

export function notifyChange(element) {
  element.dispatchEvent(new CustomEvent(CHANGE_EVENT, { bubbles: true }));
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
 * The add/remove chip behaviour, shared by the standalone list fields and by
 * the track list inside each branch row.
 *
 * `root` must contain [data-chips], [data-chip-input] and [data-chip-add].
 */
export function chipList(root) {
  const list = root.querySelector("[data-chips]");
  const input = root.querySelector("[data-chip-input]");
  const addButton = root.querySelector("[data-chip-add]");
  const template = document.getElementById("tpl-chip");

  function values() {
    return Array.from(list.querySelectorAll("[data-chip-text]"), (el) => el.textContent);
  }

  function append(text) {
    const chip = template.content.firstElementChild.cloneNode(true);
    chip.querySelector("[data-chip-text]").textContent = text;
    chip.querySelector("[data-chip-remove]").setAttribute("aria-label", `Remove ${text}`);
    list.append(chip);
  }

  function addFromInput() {
    const text = input.value.trim();
    if (!text) return;

    // Silently ignoring a duplicate beats adding a second identical chip the
    // user then has to hunt down and remove.
    if (!values().includes(text)) {
      append(text);
      notifyChange(root);
    }

    input.value = "";
    input.focus();
  }

  addButton.addEventListener("click", addFromInput);

  input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    // Without this the Enter submits the whole form instead of adding a chip.
    event.preventDefault();
    addFromInput();
  });

  list.addEventListener("click", (event) => {
    const remove = event.target.closest("[data-chip-remove]");
    if (!remove) return;
    remove.closest(".chip").remove();
    notifyChange(root);
  });

  return {
    read: values,
    write(items) {
      list.replaceChildren();
      for (const item of items || []) append(item);
    },
    focus: () => input.focus(),
  };
}
