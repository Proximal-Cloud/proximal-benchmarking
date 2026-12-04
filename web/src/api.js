// Thin fetch wrapper: JSON in, JSON out, errors as Error(message) with .status.

// `npm run build:demo` builds a static preview that answers from src/demo.js instead of a server.
export const isDemo = import.meta.env.VITE_DEMO === "1";

async function call(method, url, body, opts = {}) {
  if (isDemo) return (await import("./demo.js")).handle(method, url, body);
  const res = await fetch(url, {
    method,
    credentials: "same-origin",
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: opts.signal,
  });
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* no body */
  }
  if (!res.ok) {
    const d = data && data.detail;
    const err = new Error(typeof d === "string" ? d : (d && JSON.stringify(d)) || `${res.status} ${res.statusText}`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export const api = {
  get: (url, opts) => call("GET", url, undefined, opts),
  post: (url, body = {}) => call("POST", url, body),
  put: (url, body) => call("PUT", url, body),
  patch: (url, body) => call("PATCH", url, body),
  del: (url) => call("DELETE", url),
};

export const dataFile = (path) => `/api/data/file?path=${encodeURIComponent(path)}`;
