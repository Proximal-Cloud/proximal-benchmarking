export const indexURL = "/api/v1/runs?view=explore";

async function read(url, signal) {
  const response = await fetch(url, { signal, credentials: "same-origin", redirect: "error" });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    const error = new Error(data?.detail || "Unable to load results. Refresh to sign in again.");
    error.status = response.status;
    throw error;
  }
  return { data, headers: response.headers };
}

export const api = {
  async get(url, { signal } = {}) {
    if (url !== indexURL) return (await read(url, signal)).data;
    let next, count, published, generation;
    const rows = [];
    do {
      const { data, headers } = await read(url + (next ? "&cursor=" + encodeURIComponent(next) : ""), signal);
      if (Array.isArray(data)) {
        generation ??= headers.get("X-Generation");
        if (generation !== headers.get("X-Generation")) throw Error("Results changed. Refresh to try again.");
        count = Number(headers.get("X-Run-Count"));
        published = headers.get("X-Published");
        rows.push(...data);
        next = headers.get("X-Next");
      } else {
        // Old snapshots can still be browsed before the publisher builds a measurement index.
        count = data.count;
        published = data.published;
        rows.push(...data.rows);
        next = data.older;
      }
      if (next && (!rows.length || rows.length >= count)) throw Error("Invalid result page.");
    } while (next);
    if (rows.length !== count || new Set(rows.map((r) => r.id)).size !== count)
      throw Error("Incomplete results. Refresh to try again.");
    return { rows, count, published, generation };
  },
};
