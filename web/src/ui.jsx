import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";

// ---- formatting
export const usd = (x, d = 2) => (x == null ? "–" : `$${Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })}`);
export const num = (x, d = 2) => (x == null ? "–" : Number(x).toLocaleString("en-US", { maximumFractionDigits: d }));
export const pct = (x, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export const signedPct = (x) => (x == null ? "–" : `${x > 0 ? "+" : ""}${(x * 100).toFixed(1)}%`);
export const minutes = (m) => (m == null ? "–" : m < 60 ? `~${Math.round(m)} min` : `~${(m / 60).toFixed(1)} h`);

// ---- data loading: { data, error, loading, reload }; refetches every `every` ms when set
export function useLoad(url, { every = 0, enabled = true } = {}) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  const alive = useRef(true);
  const load = useCallback(() => {
    if (!url || !enabled) return Promise.resolve();
    return api
      .get(url)
      .then((data) => alive.current && setState({ data, error: null, loading: false }))
      .catch((error) => alive.current && setState((s) => ({ ...s, error, loading: false })));
  }, [url, enabled]);
  useEffect(() => {
    alive.current = true;
    setState((s) => ({ ...s, loading: true }));
    load();
    const t = every ? setInterval(load, every) : null;
    return () => {
      alive.current = false;
      if (t) clearInterval(t);
    };
  }, [load, every]);
  return { ...state, reload: load };
}

// ---- small components
const STATUS_TONE = { done: "ok", partial: "warn", failed: "bad", cancelled: "muted", running: "info", queued: "muted", skipped: "muted", pending: "muted" };

export function Badge({ tone = "muted", children, title }) {
  return (
    <span className={`badge ${tone}`} title={title}>
      {children}
    </span>
  );
}

export const Status = ({ value }) => <Badge tone={STATUS_TONE[value] || "muted"}>{value}</Badge>;

export function Notice({ tone = "info", children }) {
  return children ? <div className={`notice ${tone}`}>{children}</div> : null;
}

export function ErrorNote({ error }) {
  return error ? <Notice tone="bad">{error.message || String(error)}</Notice> : null;
}

export function Card({ title, actions, children, className = "" }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-head">
          <h2>{title}</h2>
          <div className="row">{actions}</div>
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, sub, tone }) {
  return (
    <div className={`stat ${tone || ""}`}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

export function Field({ label, hint, children }) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {children}
      {hint && <span className="hint">{hint}</span>}
    </label>
  );
}

export function Loading({ what = "Loading" }) {
  return <p className="muted">{what}…</p>;
}

// Live log: polls /log?offset= and appends; sticks to the bottom unless the user scrolled up.
export function LogView({ runId, name = "job.log", live }) {
  const [text, setText] = useState("");
  const offset = useRef(0);
  const box = useRef(null);
  const stick = useRef(true);
  useEffect(() => {
    setText("");
    offset.current = 0;
    let stop = false;
    const tick = async () => {
      try {
        const r = await api.get(`/api/runs/${encodeURIComponent(runId)}/log?name=${encodeURIComponent(name)}&offset=${offset.current}`);
        if (stop) return;
        if (r.text) setText((t) => (t + r.text).slice(-400000));
        offset.current = r.offset;
      } catch {
        /* keep trying */
      }
    };
    tick();
    const t = live ? setInterval(tick, 1500) : null;
    return () => {
      stop = true;
      if (t) clearInterval(t);
    };
  }, [runId, name, live]);
  useEffect(() => {
    if (stick.current && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [text]);
  return (
    <pre
      className="log"
      ref={box}
      onScroll={(e) => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
      }}
    >
      {text || "(no output yet)"}
    </pre>
  );
}

export function RunFlags({ summary }) {
  if (!summary) return null;
  return (
    <>
      {summary.demo && <Badge tone="warn" title="Mock server + stored results: not real measurements">demo</Badge>}
      {summary.below_floor?.length > 0 && <Badge tone="bad" title={summary.below_floor.join(", ")}>below quality floor</Badge>}
      {summary.slo_missed?.length > 0 && <Badge tone="warn" title={summary.slo_missed.join(", ")}>missed latency target</Badge>}
      {summary.missing?.length > 0 && <Badge tone="muted" title={`Not run: ${summary.missing.join(", ")}`}>partial</Badge>}
    </>
  );
}
