/**
 * Every call to the admin API, and the one place its two error shapes get
 * turned into something the UI can render.
 *
 * The server answers a failed POST in two different ways: `detail` is a plain
 * string for app-level refusals ("No fields supplied."), and an array of
 * {type, loc, msg, input} objects when pydantic rejects the body. Callers
 * should not have to know that, so both become an ApiError carrying a
 * user-facing message plus, when the server told us, which field is at fault.
 */

export class ApiError extends Error {
  /**
   * @param {string} message   shown to the user
   * @param {Record<string,string>} fieldErrors  field name -> message
   */
  constructor(message, fieldErrors = {}) {
    super(message);
    this.name = "ApiError";
    this.fieldErrors = fieldErrors;
  }
}

function toApiError(status, body) {
  const detail = body && body.detail;

  if (typeof detail === "string") {
    return new ApiError(detail);
  }

  if (Array.isArray(detail)) {
    const fieldErrors = {};
    for (const item of detail) {
      // loc is ["body", "<field>", ...] -- index 1 is the field we render.
      const field = item && Array.isArray(item.loc) ? item.loc[1] : null;
      if (typeof field === "string" && !(field in fieldErrors)) {
        fieldErrors[field] = item.msg || "This value was rejected.";
      }
    }

    const count = Object.keys(fieldErrors).length;
    if (count > 0) {
      return new ApiError(
        `${count} field${count === 1 ? "" : "s"} could not be saved. See the message${count === 1 ? "" : "s"} below.`,
        fieldErrors,
      );
    }
  }

  return new ApiError(`The server rejected the request (HTTP ${status}).`);
}

async function request(path, options = {}) {
  let response;

  try {
    response = await fetch(path, options);
  } catch (cause) {
    console.error(`Request to ${path} failed`, cause);
    throw new ApiError("Could not reach the admin server. Check that it is still running, then retry.");
  }

  let body = null;
  try {
    body = await response.json();
  } catch {
    // A body-less or non-JSON response is only a problem if it also failed;
    // toApiError falls back to the status code in that case.
  }

  // The session ended, so there is nothing useful to show on this page and no
  // error worth rendering -- send them to sign in and come back here after.
  if (response.status === 401) {
    location.replace(`/login?next=${encodeURIComponent(location.pathname)}`);
    // Never settles: the navigation is already underway, and resolving would
    // let the caller paint an error over a page that is leaving.
    return new Promise(() => {});
  }

  if (!response.ok) {
    throw toApiError(response.status, body);
  }

  return body;
}

export function getInfo() {
  return request("/admin/info");
}

export function getCurrentAdmin() {
  return request("/auth/me");
}

export function logout() {
  return request("/auth/logout", { method: "POST" });
}

export function saveInfo(payload) {
  return request("/admin/info", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

/** Every track in the knowledge base, with its current document and job. */
export function listTracks() {
  return request("/admin/tracks");
}

/**
 * Send a brochure for one track. Returns as soon as the server has accepted
 * the file -- extracting it and rewriting the knowledge base happen afterwards,
 * which is what trackJob() is for.
 */
export function uploadTrackDocument(trackId, file) {
  const form = new FormData();
  form.append("file", file);

  // No Content-Type header on purpose: fetch sets it from the FormData, and
  // setting it by hand omits the multipart boundary, which the server needs.
  return request(`/admin/tracks/${trackId}/document`, { method: "POST", body: form });
}

/**
 * Rename one track. PATCH, because this changes a single field of a track
 * that already exists, and setting a name twice leaves it the same.
 *
 * The assistant keeps answering under the old name until the knowledge base
 * is re-ingested -- the response says so, and the caller shows it.
 */
export function renameTrack(trackId, name) {
  return request(`/admin/tracks/${trackId}/update_track_name`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

/**
 * Create a track. The server allocates its Track_ID and returns it, which is
 * what a document upload for the new track needs.
 *
 * The track starts empty: a name and a scope, and no content until a brochure
 * is uploaded for it.
 */
export function addTrack(name, category) {
  return request("/admin/tracks/add_track", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, category }),
  });
}

/**
 * Remove one track, along with whatever document was uploaded for it.
 *
 * No body: DELETE says everything the server needs. The tracks that remain
 * keep their ids, so the numbering is left with a gap rather than shifted.
 */
export function deleteTrack(trackId) {
  return request(`/admin/tracks/${trackId}/delete_track`, { method: "DELETE" });
}

/** How the last upload for this track is getting on. */
export function trackJob(trackId) {
  return request(`/admin/tracks/${trackId}/job`);
}

/**
 * Re-embed every knowledge-base source file and write it to pgvector.
 * Returns as soon as the server has accepted the job -- reingestJob() is
 * what tells you when it has actually finished.
 */
export function reingestKnowledgeBase() {
  return request("/admin/knowledge-base/reingest", { method: "POST" });
}

/** What every server is doing right now. Read-only. */
export function serverStatuses() {
  return request("/admin/servers");
}

/** Restarts one server, or all of them when `name` is omitted. Slow: the
 *  server is stopped, started, and waited on until it answers. */
export function reloadServers(name) {
  const query = name ? `?name=${encodeURIComponent(name)}` : "";
  return request(`/admin/reload${query}`, { method: "POST" });
}

/** How the last knowledge-base re-ingest is getting on. */
export function reingestJob() {
  return request("/admin/knowledge-base/reingest/job");
}

/**
 * The headline counts and the daily series for the last `days` days.
 *
 * `answered_estimated` is named that way on the wire because it is inferred,
 * not measured -- keep the caveat on it wherever it is shown.
 */
export function analyticsStats(days = 30) {
  return request(`/admin/analytics/stats?days=${encodeURIComponent(days)}`);
}

/**
 * One page of logged exchanges, newest first. Returns {items, count, total},
 * where `total` counts everything matching the filters, not just this page.
 */
export function analyticsMessages({ limit = 50, offset = 0, q = "", channel = "", onlyInquiries = false, days = 0 } = {}) {
  const params = new URLSearchParams({ limit, offset });
  // Only sent when set: an empty q= would still reach the server as a filter
  // and make it run a LIKE over every row for nothing.
  if (q) params.set("q", q);
  if (channel) params.set("channel", channel);
  if (onlyInquiries) params.set("only_inquiries", "true");
  if (days) params.set("days", days);

  return request(`/admin/analytics/messages?${params}`);
}

/** Every exchange in one conversation, oldest first, plus its tickets. */
export function analyticsThread(threadId) {
  return request(`/admin/analytics/threads/${encodeURIComponent(threadId)}`);
}
