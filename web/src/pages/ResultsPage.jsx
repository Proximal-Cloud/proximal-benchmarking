import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  useLoad,
  usd,
  pct,
  num,
  Loading,
  ErrorNote,
  runName,
  machine,
  dateTime,
  duration,
  Status,
  Icon,
} from "../ui.jsx";
import { domains, total, unit, unitCost, selected } from "../cost.js";

const metric = (x, suffix = " s", places = 2) => (x == null ? "–" : num(x, places) + suffix);
const quality = (x) => (x == null ? "Not scored" : pct(x, 2));
const load = (r) =>
  r?.load == null
    ? "Unknown"
    : r.axis === "latency"
      ? "Batch 1 latency"
      : r.axis === "batch"
        ? "Batch " + r.load
        : r.load + " " + r.axis;
const rate = (r, d) => metric(r?.rate, " " + unit(d)[2], 2);
const columns = {
  asr: ["p95", "p99", "rate", "wer", "cer"],
  tts: ["first", "p95", "playback", "rate", "wer", "cer"],
  ocr: ["p95", "p99", "rate", "cer", "wer", "coverage"],
  socratic: ["first", "tpot", "p95", "rate", "cache"],
  short: ["first", "tpot", "p95", "rate"],
};
function cells(d) {
  return {
    first: [d === "tts" ? "First audio p95" : "TTFT p95", (r) => metric(r.first)],
    tpot: ["TPOT p95", (r) => metric(r.tpot, " ms", 1)],
    p95: [d === "ocr" ? "Page latency p95" : "Latency p95", (r) => metric(r.p95)],
    p99: ["Latency p99", (r) => metric(r.p99)],
    rate: ["Throughput", (r) => rate(r, d)],
    cache: ["Cache hits", (r) => pct(r.cache)],
    playback: ["Median playback", (r) => metric(r.playback, "×")],
    wer: ["WER", (r) => quality(r.wer)],
    cer: ["CER", (r) => quality(r.cer)],
    coverage: [
      "Matched regions",
      (r) => (r.matched == null ? "–" : num(r.matched, 0) + " / " + num(r.regions, 0)),
    ],
  };
}
function Trial({ trial: t, price, active, choose }) {
  const d = t.domain;
  const cols = columns[d].map((k) => cells(d)[k]);
  const scored = ["socratic", "short"].includes(d);
  const mode = {
    tts_tokens: "Token estimate only",
    tts_hf: "Single stream",
    tts_waveform: "Waveform",
    served_asr: "Served",
    asr: "Offline",
    historical: "Historical trial",
  }[t.mode];
  return (
    <section>
      <div className="title">
        <div>
          <h3>{t.model}</h3>
          <small>
            {[t.dataset, mode, "Repeat " + t.repeat, t.id.slice(0, 8)].filter(Boolean).join(" · ")}
          </small>
        </div>
        {choose && t.selected != null && (
          <button disabled={active} onClick={choose}>
            {active ? "In overview" : "Show in overview"}
          </button>
        )}
      </div>
      <div className="facts">
        {scored ? (
          <div>
            {d === "socratic" ? "Tutor judge score" : "Answer score"}
            <b>{t.score == null ? "Not scored" : num(t.score, 3)}</b>
          </div>
        ) : (
          ["wer", "cer"].map(
            (k) =>
              t[k] != null && (
                <div key={k}>
                  Trial {k.toUpperCase()}
                  <b>{quality(t[k])}</b>
                </div>
              ),
          )
        )}
      </div>
      <div className="scroll" tabIndex={0}>
        <table className="numeric" aria-label="Measurements by load">
          <thead>
            <tr>
              <th>Load</th>
              {cols.map(([name]) => (
                <th key={name}>{name}</th>
              ))}
              <th>Completed / issued</th>
              <th>Failed</th>
              <th>$/ {unit(d)[0]}</th>
            </tr>
          </thead>
          <tbody>
            {t.loads.map((r, i) => (
              <tr className={active && t.selected === i ? "picked" : ""} key={i}>
                <td>
                  {load(r)}
                  {active && t.selected === i && t.loads.length > 1 && <small>In overview</small>}
                </td>
                {cols.map(([name, fmt]) => (
                  <td key={name}>{fmt(r)}</td>
                ))}
                <td>
                  {num(r.completed, 0)} / {num(r.issued, 0)}
                  {r.planned != null && r.planned !== r.issued && <small>{num(r.planned, 0)} planned</small>}
                </td>
                <td>{num(r.failed, 0)}</td>
                <td>{usd(unitCost(t, r, price), 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!t.loads.length && <p>No measured loads.</p>}
    </section>
  );
}

function Results({ run }) {
  const [edit, setEdit] = useState(null);
  const [tab, setTab] = useState(null);
  const [picks, setPicks] = useState({});
  const price =
    edit === null ? run.price : edit.trim() !== "" && Number.isFinite(+edit) && +edit >= 0 ? +edit : null;
  const invalid = edit !== null && price === null;
  const all = total(run.trials, price, run.status === "partial");
  const groups = Object.keys(domains)
    .map((d) => [d, run.trials.filter((t) => t.domain === d && t.loads.length)])
    .filter(([, ts]) => ts.length);
  const current = tab || groups[0]?.[0];
  const chosen = (d, ts) => ts.find((t) => t.id === picks[d]) || selected(ts, run.reported);
  const absent = run.requested.filter((d) => !groups.some(([k]) => d === k));
  return (
    <>
      <div className="title run-head">
        <div>
          <h1>{runName(run)}</h1>
          <small>
            {machine(run.machine)}
            {run.hardware?.gpu_type &&
              " · " +
                run.hardware.gpu_count +
                " × " +
                run.hardware.gpu_type +
                " " +
                run.hardware.memory_gb +
                " GB"}{" "}
            · {dateTime(run.started)}
            {run.started?.includes("T") ? " IST" : ""}
            {run.origin === "native" ? "" : run.origin === "demo" ? " · Demo" : " · Historical"}
          </small>
          <small className="record-state">
            Status <Status value={run.status} />
          </small>
        </div>
        <div className="pricing">
          <div className="facts">
            <div className="price-input">
              <label htmlFor="gpu-price">$ per GPU-hour</label>
              <input
                id="gpu-price"
                type="number"
                step="any"
                min="0"
                aria-invalid={invalid}
                aria-describedby="price-note"
                placeholder="Not set"
                value={edit ?? run.price ?? ""}
                onChange={(e) => setEdit(e.target.value)}
              />
              <button disabled={edit === null} onClick={() => setEdit(null)}>
                Reset
              </button>
            </div>
            <div>
              GPU time<b>{duration(all.seconds)}</b>
            </div>
            <div aria-live="polite">
              {all.incomplete ? "Known subtotal" : edit === null ? "Total cost" : "Estimated cost"}
              <b>{usd(all.cost, 4)}</b>
            </div>
          </div>
          <small id="price-note" role="status" className={invalid ? "invalid" : ""}>
            {invalid
              ? "Enter a price of zero or more."
              : edit !== null
                ? "This estimate applies to this view only."
                : price === null
                  ? "Enter a GPU price to estimate costs."
                  : run.price_status === "placeholder"
                    ? "The recorded price is a placeholder."
                    : "Change the price to estimate costs for this view."}
          </small>
        </div>
      </div>
      {all.incomplete && (
        <p className="notice">
          Incomplete measurement. Totals cover known GPU time only.
          {absent.length ? " Missing " + absent.map((d) => domains[d]).join(", ") + "." : ""}
        </p>
      )}
      {!!run.attempts?.length && (
        <details className="attempts">
          <summary>Execution attempts ({run.attempts.length})</summary>
          <p>Elapsed time includes setup within each step. Only measured GPU time contributes to cost.</p>
          <div className="scroll" tabIndex={0}>
            <table className="numeric" aria-label="Execution attempts">
              <thead>
                <tr>
                  <th>Domain</th>
                  <th>Repeat</th>
                  <th>Outcome</th>
                  <th>Elapsed</th>
                </tr>
              </thead>
              <tbody>
                {run.attempts.map((item, i) => (
                  <tr key={i}>
                    <td>{domains[item.domain]}</td>
                    <td>{item.repeat}</td>
                    <td>{item.state}</td>
                    <td>{duration(item.wall_seconds)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
      {!groups.length ? (
        <p>No measured loads.</p>
      ) : (
        <>
          <h2>Overview by domain</h2>
          <p>Latencies are p95 at the selected load. Run cost includes all measured loads and repeats.</p>
          <div className="sheet scroll" tabIndex={0}>
            <table className="numeric overview" aria-label="Overview by domain">
              <thead>
                <tr>
                  {[
                    "Domain",
                    "Run cost",
                    "Unit cost",
                    "TTFT",
                    "TPOT",
                    "Latency",
                    "Throughput",
                    "Failed",
                    "Quality",
                  ].map((label) => (
                    <th key={label}>{label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {groups.map(([d, ts]) => {
                  const t = chosen(d, ts);
                  const r = t?.loads[t.selected];
                  const q = d === "ocr" ? "cer" : "wer";
                  const score = r?.[q] ?? t?.[q];
                  const cost = total(ts, price);
                  return (
                    <tr key={d}>
                      <td>
                        <strong>{domains[d]}</strong>
                        <small>{r ? load(r) : "No selected load"}</small>
                      </td>
                      <td>
                        {usd(cost.cost, 4)}
                        {cost.incomplete && <small>Subtotal</small>}
                      </td>
                      <td>
                        {usd(unitCost(t, r, price), 4)}
                        <small>per {unit(d)[0]}</small>
                      </td>
                      <td>
                        {["asr", "ocr"].includes(d) ? "n/a" : metric(r?.first)}
                        {d === "tts" && <small>First audio</small>}
                      </td>
                      <td>{["socratic", "short"].includes(d) ? metric(r?.tpot, " ms", 1) : "n/a"}</td>
                      <td>{metric(r?.p95)}</td>
                      <td>{rate(r, d)}</td>
                      <td>{r?.issued && r.failed != null ? pct(r.failed / r.issued) : "–"}</td>
                      <td>
                        {t?.score != null
                          ? num(t.score, 3)
                          : score == null
                            ? "Not scored"
                            : q.toUpperCase() + " " + quality(score)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <h2>Detailed results</h2>
          <div className="sheet">
            <div className="tabs">
              {groups.map(([d]) => (
                <button key={d} aria-pressed={current === d} onClick={() => setTab(d)}>
                  {domains[d]}
                </button>
              ))}
            </div>
            {groups
              .filter(([d]) => d === current)
              .map(([d, ts]) =>
                ts.map((t) => (
                  <Trial
                    key={t.id}
                    trial={t}
                    active={t === chosen(d, ts)}
                    price={price}
                    choose={ts.length > 1 ? () => setPicks({ ...picks, [d]: t.id }) : null}
                  />
                )),
              )}
          </div>
        </>
      )}
    </>
  );
}

export default function ResultsPage({ id }) {
  const { state } = useLocation();
  const { data, error, reload } = useLoad("/api/v1/runs/" + encodeURIComponent(id));
  return (
    <>
      <Link className="back" to={state?.back || "/results"}>
        <Icon name="left" /> Back to results
      </Link>
      {error ? <ErrorNote error={error} reload={reload} /> : data ? <Results run={data} /> : <Loading />}
    </>
  );
}
