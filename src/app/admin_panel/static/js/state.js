/**
 * The saved snapshot, and the diff against it.
 *
 * The API takes partial updates: a field left out of the body keeps its stored
 * value, while a field sent as null is cleared. That distinction is the whole
 * contract, so the UI must never post a field the user did not touch -- posting
 * the entire form would turn every empty input into a deliberate erasure.
 *
 * Hence: keep what the server last gave us, and send only what differs.
 */

let pristine = {};

/** Records the server's version of the facts as the new baseline. */
export function setPristine(info) {
  pristine = structuredClone(info);
}

export function getPristine() {
  return structuredClone(pristine);
}

/**
 * Structural comparison. JSON.stringify would be shorter but compares key
 * order too, so two equal branch_tracks entries built in a different order
 * would read as a change.
 */
export function equal(a, b) {
  if (a === b) return true;
  if (a === null || b === null || a === undefined || b === undefined) return false;

  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    return a.every((item, index) => equal(item, b[index]));
  }

  if (typeof a === "object" && typeof b === "object") {
    const keysA = Object.keys(a);
    const keysB = Object.keys(b);
    if (keysA.length !== keysB.length) return false;
    return keysA.every((key) => key in b && equal(a[key], b[key]));
  }

  return false;
}

/**
 * The fields that changed, in the shape the POST body expects.
 *
 * A cleared text field arrives here as null and is included -- that is a real
 * edit. An untouched field is absent, which is what keeps it stored.
 */
export function diff(current) {
  const changed = {};

  for (const [field, value] of Object.entries(current)) {
    if (!equal(value, pristine[field])) {
      changed[field] = value;
    }
  }

  return changed;
}

/** Folds a saved payload into the baseline, mirroring the server's merge. */
export function mergeIntoPristine(payload) {
  pristine = structuredClone({ ...pristine, ...payload });
}
