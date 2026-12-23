import { useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { dateTime, machine, runName, Status, duration, num, pct, usd, Icon } from "../ui.jsx";
import { domains, unit } from "../cost.js";
import { hardware } from "../scatter.js";
import { metrics, change, valueOf, groupKey } from "../explore.js";

export const sources = { native: "Native", legacy: "Historical", demo: "Demo" };
export function RunLink({ run, children }) {
  const { pathname, search } = useLocation();
  return (
    <Link className="run" state={{ back: pathname + search }} to={"/results/" + run.id}>
      {children || runName(run)}
    </Link>
  );
}
export const loadName = ({ load: l }) =>
  l.load == null
    ? "–"
    : l.axis === "latency"
      ? "Batch 1 latency"
      : l.axis === "batch"
        ? "Batch " + l.load
        : l.load + " " + (l.load === 1 ? l.axis.replace(/s$/, "") : l.axis);
export function formatMetric(p, k) {
  const n = valueOf(p, k);
  if (n == null) return "–";
  if (k === "unitCost") return usd(n, 4) + " / " + unit(p.trial.domain)[0];
  if (k === "wer" || k === "cer") return pct(n, 2);
  if (k === "rate")
    return p.trial.mode === "tts_tokens" ? "Estimate" : num(n, 3) + " " + unit(p.trial.domain)[2];
  return num(n, 3) + (k === "tpot" ? " ms" : " s");
}

export function Delta({ point, base, metric }) {
  const n = change(point, base, metric);
  if (n == null) return null;
  const improved = metric === "rate" ? n > 0 : n < 0;
  return (
    <small className={n === 0 ? "" : improved ? "gain" : "loss"}>
      {n === 0 ? "Same" : (n > 0 ? "+" : "") + (Math.abs(n) < 0.001 ? pct(n, 3) : pct(n))}
    </small>
  );
}

function LoadSelect({ point, options, onChange }) {
  return options.length === 1 ? (
    loadName(point)
  ) : (
    <select
      aria-label={"Measurement for " + runName(point.run)}
      value={point.key}
      onChange={(e) => onChange(options.find((p) => p.key === e.target.value))}
    >
      {options.map((p) => (
        <option key={p.key} value={p.key}>
          {domains[p.trial.domain]} · {loadName(p)} · Repeat {p.trial.repeat || "–"}
          {p.selected ? " ✓" : ""}
        </option>
      ))}
    </select>
  );
}

const facts = [
  ["Machine", (p) => machine(p.run.machine)],
  ["Started (IST)", (p) => dateTime(p.run.started)],
  ["Source", (p) => sources[p.run.origin]],
  ["Status", (p) => <Status value={p.run.status} />],
  ["Workload", (p) => domains[p.trial.domain]],
  ["Model", (p) => p.trial.model],
  ["Dataset", (p) => p.trial.dataset],
  ["Mode", (p) => p.trial.mode],
  ["Repeat", (p) => p.trial.repeat],
  ["Completed", (p) => p.load.completed],
  ["Issued", (p) => p.load.issued],
  ["Planned", (p) => p.load.planned],
  ["Failed", (p) => p.load.failed],
  ["GPU time · run", (p) => duration(p.run.gpu_seconds)],
  ["Cost · run", (p) => (p.run.price_status === "recorded" ? usd(p.run.cost, 4) : "–")],
  ["Model revision", (p) => p.trial.model_revision],
  ["Protocol", (p) => p.trial.protocol],
];
export function Comparison({ points, byRun, update, close }) {
  const base = points[0];
  const mismatch = !groupKey(base) || points.some((p) => groupKey(p) !== groupKey(base));
  return (
    <>
      <div className="subline">
        <button onClick={close}>
          <Icon name="left" />
          Back to results
        </button>
        <span>Changes are relative to the first column. Arrows show the preferred direction.</span>
      </div>
      {mismatch && (
        <p className="notice">
          Some settings differ or data is incomplete. Only comparable measurements show a percentage change.
        </p>
      )}
      {points.some((p) => p.run.status === "unknown") && (
        <p>
          Historical observations include runs with no final status. Check the recorded settings before
          drawing conclusions.
        </p>
      )}
      <div className="sheet">
        <div className="scroll" tabIndex={0} role="region" aria-label="Run comparison">
          <table className="numeric comparison">
            <thead>
              <tr>
                <th>Run</th>
                {points.map((p, i) => (
                  <th key={p.key}>
                    <RunLink run={p.run} />
                    <small>
                      {domains[p.trial.domain]} · {p.trial.model}
                    </small>
                    <div>
                      {i === 0 ? (
                        <strong>Baseline</strong>
                      ) : (
                        <button
                          className="plain"
                          onClick={() => update([p, ...points.filter((v) => v !== p)])}
                        >
                          Set baseline
                        </button>
                      )}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Hardware</td>
                {points.map((p) => (
                  <td key={p.key}>
                    <strong>{hardware[p.run.machine]}</strong> ·{" "}
                    {p.load.gpus == null
                      ? "GPU count unknown"
                      : p.load.gpus + " GPU" + (p.load.gpus === 1 ? "" : "s")}
                  </td>
                ))}
              </tr>
              <tr>
                <td>Load</td>
                {points.map((p) => (
                  <td key={p.run.id}>
                    <LoadSelect
                      point={p}
                      options={byRun.get(p.run.id)}
                      onChange={(next) => update(points.map((v) => (v === p ? next : v)))}
                    />
                  </td>
                ))}
              </tr>
              {Object.entries(metrics).map(
                ([k, label]) =>
                  points.some((p) => valueOf(p, k) != null) && (
                    <tr key={k}>
                      <td>
                        {label} {k === "rate" ? "↑" : "↓"}
                      </td>
                      {points.map((p, i) => (
                        <td key={p.key}>
                          {formatMetric(p, k)}
                          {i > 0 && <Delta point={p} base={base} metric={k} />}
                        </td>
                      ))}
                    </tr>
                  ),
              )}
              {facts.map(
                ([label, get]) =>
                  points.some((p) => get(p) != null) && (
                    <tr key={label}>
                      <td>{label}</td>
                      {points.map((p) => (
                        <td key={p.key}>{get(p) ?? "–"}</td>
                      ))}
                    </tr>
                  ),
              )}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

export function Preview({ point, options, picks, onPick, move, close }) {
  const dialog = useRef(null);
  const [p, setPoint] = useState(point);
  useEffect(() => {
    const node = dialog.current;
    node.showModal();
    return () => node.close();
  }, []);
  const { run, trial, load } = p;
  const selected = picks.some((v) => v.key === p.key);
  const replacing = picks.some((v) => v.run.id === run.id);
  return (
    <dialog
      className="preview"
      aria-labelledby="preview-title"
      ref={dialog}
      onCancel={close}
      onClick={(e) => {
        if (e.target === dialog.current) close();
      }}
    >
      <div>
        <div className="title">
          <h2 id="preview-title">Run preview</h2>
          <button onClick={close}>Close</button>
        </div>
        <RunLink run={run} />
        <p>
          {dateTime(run.started)} · {machine(run.machine)} · <Status value={run.status} />
        </p>
        <h3>
          {domains[trial.domain]} · {trial.model || "Unknown model"}
        </h3>
        <p>
          {trial.dataset || "Unknown dataset"} · {load.gpus ?? "–"} GPU · {sources[run.origin]}
        </p>
        <div className="title">
          <strong>{options.length > 1 ? "Measurement" : "Load"}</strong>
          <LoadSelect point={p} options={options} onChange={setPoint} />
        </div>
        <dl>
          {Object.entries(metrics).map(
            ([k, label]) =>
              valueOf(p, k) != null && (
                <div key={k}>
                  <dt>{label}</dt>
                  <dd>{formatMetric(p, k)}</dd>
                </div>
              ),
          )}
          <div>
            <dt>Completed / issued</dt>
            <dd>
              {load.completed ?? "–"} / {load.issued ?? "–"}
            </dd>
          </div>
          <div>
            <dt>Failed</dt>
            <dd>{load.failed ?? "–"}</dd>
          </div>
          <div>
            <dt>GPU time · run</dt>
            <dd>{duration(run.gpu_seconds)}</dd>
          </div>
          <div>
            <dt>Total cost · run</dt>
            <dd>{run.price_status === "recorded" ? usd(run.cost, 4) : "–"}</dd>
          </div>
        </dl>
        <div className="title">
          <div className="tools">
            <button aria-label="Previous run" disabled={!move.previous} onClick={move.previous}>
              <Icon name="left" />
            </button>
            <button aria-label="Next run" disabled={!move.next} onClick={move.next}>
              <Icon name="right" />
            </button>
          </div>
          <button className="primary" disabled={!replacing && picks.length >= 4} onClick={() => onPick(p)}>
            {selected
              ? "Remove from comparison"
              : replacing
                ? "Use this load"
                : picks.length === 4
                  ? "4 runs selected"
                  : "Add to comparison"}
          </button>
        </div>
      </div>
    </dialog>
  );
}
