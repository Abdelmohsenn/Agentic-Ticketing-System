/**
 * Programs: a name and the delivery mode for that specific program.
 *
 * Delivery mode used to be one value for the whole institute, which could not
 * say that one program runs online while another is on-site. It now belongs to
 * the program it describes.
 */

import { DELIVERY_MODES, fillSelect } from "./reference.js";
import { errorSlot, notifyChange } from "./widgets.js";

export function programsField(fieldEl, name) {
  const container = fieldEl.querySelector("[data-programs]");
  const addButton = fieldEl.querySelector("[data-add-program]");
  const template = document.getElementById("tpl-program");

  function addRow({ name: programName = "", delivery_mode = null } = {}) {
    const row = template.content.firstElementChild.cloneNode(true);

    row.querySelector("[data-program-name]").value = programName;

    fillSelect(row.querySelector("[data-program-mode]"), [{ group: "", options: DELIVERY_MODES }], {
      placeholder: "Delivery mode",
      keep: delivery_mode || "",
    });

    row.querySelector("[data-remove-program]").addEventListener("click", () => {
      row.remove();
      notifyChange(fieldEl);
    });

    container.append(row);
    return row;
  }

  function rows() {
    return Array.from(container.children);
  }

  function readRow(row) {
    return {
      name: row.querySelector("[data-program-name]").value.trim(),
      delivery_mode: row.querySelector("[data-program-mode]").value || null,
    };
  }

  addButton.addEventListener("click", () => {
    const row = addRow();
    row.querySelector("[data-program-name]").focus();
    notifyChange(fieldEl);
  });

  return {
    name,
    element: fieldEl,
    ...errorSlot(fieldEl),

    /**
     * A row with neither a name nor a mode is someone who clicked "Add program"
     * and thought better of it, so it is dropped. A row with a mode but no name
     * is kept for validate() to complain about rather than silently discarded.
     */
    read() {
      return rows()
        .map(readRow)
        .filter((program) => program.name || program.delivery_mode);
    },

    write(programs) {
      container.replaceChildren();
      for (const program of programs || []) addRow(program);
    },

    validate() {
      const unnamed = rows().map(readRow).some((program) => !program.name && program.delivery_mode);
      return unnamed ? "Every program needs a name before it can be saved." : null;
    },

    focus() {
      const first = container.querySelector("[data-program-name]");
      if (first) first.focus();
      else addButton.focus();
    },
  };
}
