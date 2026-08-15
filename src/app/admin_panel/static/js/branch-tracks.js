/**
 * Tracks by branch: pick one branch, see and edit only that branch's tracks.
 *
 * The branch list comes from the Branches field above, so the two can never
 * disagree about which locations exist. Tracks are picked from the known list,
 * with a way in for anything not on it.
 *
 * All of it still saves as the same list of {branch, tracks} the API already
 * takes -- this is a different way of editing the data, not different data.
 */

import { TRACK_OPTIONS, fillSelect } from "./reference.js";
import { chipBox, errorSlot, mustFind, notifyChange } from "./widgets.js";

export function branchTracksField(fieldEl, name) {
  const branchSelect = mustFind(fieldEl, "[data-branch-select]");
  const panel = mustFind(fieldEl, "[data-track-panel]");
  const emptyHint = mustFind(fieldEl, "[data-empty-hint]");
  const currentLabel = mustFind(fieldEl, "[data-current-branch]");
  const noTracks = mustFind(fieldEl, "[data-no-tracks]");

  const trackSelect = mustFind(fieldEl, "[data-track-select]");
  const trackAdd = mustFind(fieldEl, "[data-track-add]");
  const customInput = mustFind(fieldEl, "[data-custom-track]");
  const customAdd = mustFind(fieldEl, "[data-custom-add]");

  /** branch -> tracks. A Map so the saved order stays the order it was built. */
  let tracksByBranch = new Map();
  /** Branch names taken from the Branches field. */
  let branchNames = [];
  let selected = "";
  /** What the dropdown currently offers, so it is only rebuilt when that changes. */
  let renderedOptions = "";

  const chips = chipBox(fieldEl.querySelector("[data-chips]"), () => {
    if (selected) tracksByBranch.set(selected, chips.values());
    refreshTrackPicker();
    refreshEmptyStates();
    notifyChange(fieldEl);
  });

  // --- Rendering ----------------------------------------------------------

  function orphanBranches() {
    // Branches that still hold tracks but are no longer in the Branches list.
    // They stay selectable, otherwise their tracks would be saved forever with
    // no way to see or remove them.
    return [...tracksByBranch.keys()].filter(
      (branch) => !branchNames.includes(branch) && (tracksByBranch.get(branch) || []).length > 0,
    );
  }

  function refreshBranchPicker() {
    const orphans = orphanBranches();
    const groups = [];

    if (branchNames.length > 0) groups.push({ group: "Branches", options: branchNames });
    if (orphans.length > 0) groups.push({ group: "No longer in the Branches list", options: orphans });

    const available = groups.flatMap((group) => group.options);
    if (!available.includes(selected)) selected = "";

    // Rebuilding the options resets the dropdown's value, and this runs on
    // every keystroke anywhere in the form. A <select> fires `input` before
    // `change`, so a blind rebuild lands between the two and throws away the
    // branch the user just picked. Only touch it when the choices differ.
    const signature = groups.map((group) => `${group.group}=${group.options.join(",")}`).join("|");
    if (signature !== renderedOptions) {
      fillSelect(branchSelect, groups, { placeholder: "Choose a branch", keep: selected });
      renderedOptions = signature;
    }

    const hasAny = available.length > 0;
    branchSelect.hidden = !hasAny;
    emptyHint.hidden = hasAny;
  }

  function refreshTrackPicker() {
    fillSelect(trackSelect, TRACK_OPTIONS, {
      placeholder: "Choose a track",
      taken: chips.values(),
    });
    trackAdd.disabled = !trackSelect.value;
  }

  function refreshEmptyStates() {
    noTracks.hidden = chips.values().length > 0;
  }

  function showBranch(branch) {
    selected = branch;
    panel.hidden = !branch;
    if (!branch) return;

    currentLabel.textContent = branch;
    chips.write(tracksByBranch.get(branch) || []);
    refreshTrackPicker();
    refreshEmptyStates();
  }

  // --- Events -------------------------------------------------------------

  // Both events: `input` arrives first, so this records the choice before any
  // listener further up the form reacts to it.
  const onPickBranch = () => showBranch(branchSelect.value);
  branchSelect.addEventListener("input", onPickBranch);
  branchSelect.addEventListener("change", onPickBranch);

  trackSelect.addEventListener("change", () => {
    trackAdd.disabled = !trackSelect.value;
  });

  trackAdd.addEventListener("click", () => {
    if (trackSelect.value) chips.add(trackSelect.value);
  });

  function addCustomTrack() {
    if (chips.add(customInput.value)) customInput.value = "";
    customInput.focus();
  }

  customAdd.addEventListener("click", addCustomTrack);

  customInput.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    // Otherwise Enter submits the whole form instead of adding the track.
    event.preventDefault();
    addCustomTrack();
  });

  // --- Controller ---------------------------------------------------------

  return {
    name,
    element: fieldEl,
    ...errorSlot(fieldEl),

    /** Branches with no tracks are not saved -- there is nothing to say about them. */
    read() {
      return [...tracksByBranch]
        .map(([branch, tracks]) => ({ branch, tracks }))
        .filter((entry) => entry.tracks.length > 0);
    },

    write(entries) {
      tracksByBranch = new Map((entries || []).map((entry) => [entry.branch, [...entry.tracks]]));
      selected = "";
      // The data underneath changed, so the dropdown must be rebuilt even if it
      // happens to offer the same names.
      renderedOptions = "";
      refreshBranchPicker();
      showBranch("");
    },

    /** Follows the Branches field, so this dropdown always offers what exists. */
    sync(values) {
      branchNames = values.branches || [];

      const previous = selected;
      refreshBranchPicker();
      // Only when the branch went away -- e.g. removed from the Branches list
      // with no tracks left to keep it selectable.
      if (selected !== previous) showBranch(selected);
    },

    validate: () => null,
    focus: () => branchSelect.focus(),
  };
}
