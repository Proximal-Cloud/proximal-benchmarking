import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { createRequestGate, nextLoadState, runGuarded, viewFor } from "./load.js";

// ---- formatting
export const usd = (x, d = 2) =>
  x == null
    ? "–"
    : `$${Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })}`;
export const num = (x, d = 2) =>
  x == null ? "–" : Number(x).toLocaleString("en-US", { maximumFractionDigits: d });
export const pct = (x, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export function duration(seconds) {
  if (seconds == null) return "–";
  const rounded = Math.round(seconds * 100) / 100;
  return (rounded >= 60 ? Math.floor(rounded / 60) + " min " : "") + num(rounded % 60) + " s";
}

const icons = {
  left: "M14 5l-7 7 7 7",
  right: "M10 5l7 7-7 7",
  refresh: "M20 10a8 8 0 1 0-1 6 M20 4v6h-6",
};
export function Icon({ name }) {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d={icons[name]} />
    </svg>
  );
}

export function Status({ value }) {
  return (
    <span className={"badge " + value}>
      {value === "unknown" ? "Not recorded" : value === "done" ? "Complete" : "Partial"}
    </span>
  );
}

// ---- data loading: { data, error, loading, reload }; refetches every `every` ms when set
export function useLoad(url, { every = 0, enabled = true } = {}) {
  const key = url && enabled ? url : ""; // "" = nothing to load
  const [state, setState] = useState(() => nextLoadState(null, { type: "url", url: key }));
  const gate = useRef(null);
  if (gate.current == null) gate.current = createRequestGate();
  const runRef = useRef(() => Promise.resolve());
  useEffect(() => {
    if (!key) {
      setState((s) => nextLoadState(s, { type: "url", url: "" }));
      runRef.current = () => Promise.resolve();
      return undefined;
    }
    let ac = null;
    let stop = false;
    let busy = false;
    const run = (clear) => {
      if (ac) ac.abort();
      const mine = new AbortController();
      ac = mine;
      busy = true;
      setState((s) =>
        clear ? nextLoadState(s, { type: "url", url: key }) : { ...s, loading: true, error: null },
      );
      return runGuarded(gate.current, (u, opts) => api.get(u, opts), key, { signal: mine.signal }).then(
        (res) => {
          if (ac === mine) busy = false;
          if (stop) return;
          setState((s) =>
            nextLoadState(
              s,
              res.stale ? { stale: true } : res.error ? { error: res.error } : { data: res.data },
            ),
          );
        },
      );
    };
    runRef.current = run;
    run(true);
    // A refresh tick waits for the request in flight. Restarting it on every tick would mean
    // an answer slower than `every` never arrives.
    const t = every
      ? setInterval(() => {
          if (!busy) run(false);
        }, every)
      : null;
    return () => {
      stop = true;
      if (ac) ac.abort();
      if (t) clearInterval(t);
    };
  }, [key, every]);
  const reload = useCallback(() => runRef.current(false), []);
  return { ...viewFor(state, key), reload };
}

export function Loading({ what = "Loading" }) {
  return (
    <p role="status" className="muted">
      {what}…
    </p>
  );
}

export const machine = (id) =>
  __REFERENCE__.machines.find((m) => m.id === id)?.name || (id === "adani" ? "Adani L40S" : id);
export const runName = (r) =>
  [r.machine, r.started?.slice(0, 10).replaceAll("-", ""), r.id.slice(0, 8)].filter(Boolean).join("-");
export const dateTime = (t) =>
  !t
    ? "Unknown"
    : t.length === 10
      ? t
      : new Date(t).toLocaleString("en-GB", {
          timeZone: "Asia/Kolkata",
          day: "numeric",
          month: "short",
          year: "numeric",
          hour: "2-digit",
          minute: "2-digit",
        });
export function ErrorNote({ error, reload }) {
  return (
    <div className="notice" role="alert">
      <p>{error.message}</p>
      {error.status === 409 ? (
        <button onClick={reload}>Show latest runs</button>
      ) : (
        <button onClick={reload}>Retry</button>
      )}
    </div>
  );
}
