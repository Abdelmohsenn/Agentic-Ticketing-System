/**
 * Field controllers.
 *
 * Every widget in the form exposes the same small interface, so main.js can
 * treat nineteen different-looking fields as one list:
 *
 *   { name, read(), write(value), validate(), setError(msg), clearError(), focus() }
 *
 * The markup is hand-written in index.html; these only bring it to life. A
 * field opts in with data-field="<schema name>" and data-widget="<kind>".
 */

import { branchTracksField } from "./branch-tracks.js";
import { chipList, errorSlot } from "./widgets.js";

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

function listField(fieldEl, name) {
  const chips = chipList(fieldEl);

  return {
    name,
    element: fieldEl,
    ...errorSlot(fieldEl),
    read: chips.read,
    write: chips.write,
    validate: () => null,
    focus: chips.focus,
  };
}

const WIDGETS = {
  text: textField,
  list: listField,
  "branch-tracks": branchTracksField,
};

/** Builds a controller per [data-field] in the form, keyed by schema name. */
export function createControllers(form) {
  const controllers = new Map();

  for (const fieldEl of form.querySelectorAll("[data-field]")) {
    const name = fieldEl.dataset.field;
    const build = WIDGETS[fieldEl.dataset.widget];

    if (!build) {
      console.error(`No widget registered for "${fieldEl.dataset.widget}" (field ${name})`);
      continue;
    }

    controllers.set(name, build(fieldEl, name));
  }

  return controllers;
}
