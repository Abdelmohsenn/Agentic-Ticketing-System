/**
 * The branch_tracks editor: a list of branches, each with its own list of
 * tracks. Two levels of add and remove, which is the one part of this form a
 * plain HTML control cannot express.
 *
 * State lives in the DOM, not beside it. read() walks the rows at the moment it
 * is called, so there is no second copy to fall out of sync with what the user
 * can see.
 */

import { chipList, errorSlot, notifyChange } from "./widgets.js";

export function branchTracksField(fieldEl, name) {
  const container = fieldEl.querySelector("[data-branches]");
  const addButton = fieldEl.querySelector("[data-add-branch]");
  const template = document.getElementById("tpl-branch");

  // Each row's track list, keyed by the row element. A WeakMap so a removed row
  // takes its entry with it.
  const trackLists = new WeakMap();

  function addRow({ branch = "", tracks = [] } = {}) {
    const row = template.content.firstElementChild.cloneNode(true);
    const nameInput = row.querySelector("[data-branch-name]");

    nameInput.value = branch;

    const tracksList = chipList(row);
    tracksList.write(tracks);
    trackLists.set(row, tracksList);

    row.querySelector("[data-remove-branch]").addEventListener("click", () => {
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
      branch: row.querySelector("[data-branch-name]").value.trim(),
      tracks: trackLists.get(row).read(),
    };
  }

  addButton.addEventListener("click", () => {
    const row = addRow();
    row.querySelector("[data-branch-name]").focus();
    notifyChange(fieldEl);
  });

  return {
    name,
    element: fieldEl,
    ...errorSlot(fieldEl),

    /**
     * Rows left completely blank are dropped -- clicking "Add branch" and then
     * thinking better of it should not save an empty entry. A row with tracks
     * but no name is kept so validate() can complain about it rather than
     * silently discarding the tracks the user typed.
     */
    read() {
      return rows()
        .map(readRow)
        .filter((entry) => entry.branch || entry.tracks.length > 0);
    },

    write(entries) {
      container.replaceChildren();
      for (const entry of entries || []) addRow(entry);
    },

    validate() {
      const unnamed = rows().map(readRow).some((entry) => !entry.branch && entry.tracks.length > 0);
      return unnamed ? "Every branch needs a name before it can be saved." : null;
    },

    focus() {
      const first = container.querySelector("[data-branch-name]");
      if (first) first.focus();
      else addButton.focus();
    },
  };
}
