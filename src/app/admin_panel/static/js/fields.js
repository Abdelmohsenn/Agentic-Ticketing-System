/**
 * Field controllers.
 *
 * Every widget in the form exposes the same small interface, so main.js can
 * treat eighteen different-looking fields as one list:
 *
 *   { name, read(), write(value), validate(), setError(), clearError(), focus() }
 *
 * A widget may also expose sync(allValues) if it depends on another field --
 * only the branch editor does, which follows the Branches list.
 *
 * The markup is hand-written in index.html; these only bring it to life. A
 * field opts in with data-field="<schema name>" and data-widget="<kind>".
 */

import { branchTracksField } from "./branch-tracks.js";
import { programsField } from "./programs.js";
import { BRANCH_OPTIONS, fillSelect } from "./reference.js";
import { chipBox, errorSlot, notifyChange } from "./widgets.js";

function textField(fieldEl, name) {
  const input = fieldEl.querySelector("input, textarea");

  return {
    name,
    element: fieldEl,
    ...errorSlot(fieldEl),
    // "" means the user emptied the box, which is a deliberate clear -- the API
    // wants that as null. A field nobody touched keeps its stored value, and
    // the diff is what drops it from the payload.
    read: () => input.value.trim() || null,
    write: (value) => {
      input.value = value ?? "";
    },
    validate: () => null,
    focus: () => input.focus(),
  };
}

/** Free-text chips, for values with no fixed list (social links). */
function listField(fieldEl, name) {
  const input = fieldEl.querySelector("[data-chip-input]");
  const addButton = fieldEl.querySelector("[data-chip-add]");
  const chips = chipBox(fieldEl.querySelector("[data-chips]"), () => notifyChange(fieldEl));

  function addFromInput() {
    if (chips.add(input.value)) input.value = "";
    input.focus();
  }

  addButton.addEventListener("click", addFromInput);

  input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    // Otherwise Enter submits the whole form instead of adding the chip.
    event.preventDefault();
    addFromInput();
  });

  return {
    name,
    element: fieldEl,
    ...errorSlot(fieldEl),
    read: chips.values,
    write: chips.write,
    validate: () => null,
    focus: () => input.focus(),
  };
}

/** Chips chosen from a fixed list, for branches. */
function selectListField(fieldEl, name) {
  const select = fieldEl.querySelector("[data-chip-select]");
  const addButton = fieldEl.querySelector("[data-chip-add]");

  const chips = chipBox(fieldEl.querySelector("[data-chips]"), () => {
    refresh();
    notifyChange(fieldEl);
  });

  function refresh() {
    // Already-added locations leave the dropdown, so the same branch cannot be
    // added twice. A stored value that is not in the list stays as a chip and
    // can still be removed -- it just cannot be re-added once gone.
    fillSelect(select, BRANCH_OPTIONS, {
      placeholder: "Choose a location",
      taken: chips.values(),
    });
    addButton.disabled = !select.value;
  }

  select.addEventListener("change", () => {
    addButton.disabled = !select.value;
  });

  addButton.addEventListener("click", () => {
    if (select.value) chips.add(select.value);
  });

  return {
    name,
    element: fieldEl,
    ...errorSlot(fieldEl),
    read: chips.values,
    write(items) {
      chips.write(items);
      refresh();
    },
    validate: () => null,
    focus: () => select.focus(),
  };
}

const WIDGETS = {
  text: textField,
  list: listField,
  "select-list": selectListField,
  programs: programsField,
  "branch-tracks": branchTracksField,
};

/**
 * Builds a controller per [data-field] in the form, keyed by schema name.
 *
 * A widget that cannot find the elements it needs fails here rather than
 * halfway through loading. That happens when the browser is running a cached
 * mix of old and new files -- the markup and the script disagree about which
 * hooks exist -- which otherwise shows up as one silently dead field.
 */
export function createControllers(form) {
  const controllers = new Map();
  const broken = [];

  for (const fieldEl of form.querySelectorAll("[data-field]")) {
    const name = fieldEl.dataset.field;
    const build = WIDGETS[fieldEl.dataset.widget];

    if (!build) {
      broken.push(`${name}: no widget named "${fieldEl.dataset.widget}"`);
      continue;
    }

    try {
      controllers.set(name, build(fieldEl, name));
    } catch (cause) {
      broken.push(`${name}: ${cause.message}`);
    }
  }

  if (broken.length > 0) {
    throw new Error(`Could not build: ${broken.join("; ")}`);
  }

  return controllers;
}
