import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  useLoad,
  Loading,
  ErrorNote,
  dateTime,
  machine,
  runName,
  duration,
  usd,
  Status,
  Icon,
} from "../ui.jsx";
import RunCharts from "./RunCharts.jsx";
import { domains } from "../cost.js";
import { indexURL } from "../api.js";
import { measurements, representative, matches, leaders, metrics } from "../explore.js";
import { Comparison, Preview, RunLink, Delta, sources, loadName, formatMetric } from "./RunComparison.jsx";

const statuses = { done: "Complete", partial: "Partial", unknown: "Not recorded" };
const advanced = ["dataset", "origin", "axis", "load", "gpus", "from", "to", "rate", "p95", "wer", "cer"];
const keys = ["q", "machine", "domain", "model", "status", ...advanced];
const unique = (values) =>
  [...new Set(values.filter((v) => v != null))].sort((a, b) =>
    String(a).localeCompare(String(b), "en", { numeric: true }),
  );

function Filters({ catalog, f, change, reset }) {
  const active = advanced.filter((key) => f[key]).length;
  const [expanded, setExpanded] = useState(active > 0);
  function field(key) {
    return { value: f[key] || "", onChange: (e) => change({ [key]: e.target.value, page: null }) };
  }
  function menu(key, label, options, display = (v) => v) {
    return (
      <select aria-label={label} {...field(key)}>
        <option value="">{label}</option>
        {options.map((v) => (
          <option key={v} value={v}>
            {display(v)}
          </option>
        ))}
      </select>
    );
  }
  return (
    <>
      <div className="filters">
        <input type="search" aria-label="Search runs" placeholder="Search runs" {...field("q")} />
        {menu("machine", "All machines", unique(catalog.map((p) => p.run.machine)), machine)}
        {menu("domain", "All workloads", Object.keys(domains), (v) => domains[v])}
        {menu("model", "All models", unique(catalog.map((p) => p.trial.model)))}
        {menu("status", "All statuses", Object.keys(statuses), (v) => statuses[v])}
        <button aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {expanded ? "Fewer filters" : "More filters"}
          {active ? " (" + active + ")" : ""}
        </button>
      </div>
      {expanded && (
        <div className="advanced">
          <label>Dataset{menu("dataset", "All datasets", unique(catalog.map((p) => p.trial.dataset)))}</label>
          <label>Source{menu("origin", "All sources", Object.keys(sources), (v) => sources[v])}</label>
          <label>Load type{menu("axis", "All types", unique(catalog.map((p) => p.load.axis)))}</label>
          <label>Load{menu("load", "Any load", unique(catalog.map((p) => p.load.load)))}</label>
          <label>GPUs{menu("gpus", "Any count", unique(catalog.map((p) => p.load.gpus)))}</label>
          <label>
            From (IST)
            <input type="date" {...field("from")} />
          </label>
          <label>
            Through (IST)
            <input type="date" {...field("to")} />
          </label>
          {Object.entries({
            rate: "Min throughput",
            p95: "Max p95 (s)",
            wer: "Max WER (%)",
            cer: "Max CER (%)",
          }).map(([key, label]) => (
            <label key={key}>
              {label}
              <input type="number" step="any" min="0" placeholder="Any" {...field(key)} />
            </label>
          ))}
        </div>
      )}
      {keys.some((k) => f[k]) && (
        <div className="tools filter-summary">
          <button className="plain" onClick={reset}>
            Clear filters
          </button>
          {!expanded &&
            advanced
              .filter((k) => f[k])
              .map((k) => (
                <button key={k} onClick={() => change({ [k]: null, page: null })}>
                  {k} {f[k]} ×
                </button>
              ))}
        </div>
      )}
    </>
  );
}

function Pager({ page, total, change }) {
  if (total <= 1) return null;
  return (
    <div className="pager" role="navigation" aria-label="Run history pages">
      <button disabled={page <= 1} onClick={() => change({ page: page - 1 }, false)}>
        <Icon name="left" />
        Previous
      </button>
      <select aria-label="Page" value={page} onChange={(e) => change({ page: e.target.value }, false)}>
        {Array.from({ length: total }, (_, i) => (
          <option key={i} value={i + 1}>
            {i + 1} of {total}
          </option>
        ))}
      </select>
      <button disabled={page >= total} onClick={() => change({ page: page + 1 }, false)}>
        Next
        <Icon name="right" />
      </button>
    </div>
  );
}

function ResultsTable({ items, metric, picks, toggle, preview, compare, showGroup, group }) {
  const best = !!metric && !group;
  return (
    <table className="results-table" aria-label={best ? "Best observations" : "Matching runs"}>
      <thead>
        <tr>
          <th aria-label="Select" />
          <th>{best ? "Best run" : "Run"} · IST</th>
          <th>Workload</th>
          <th>Machine</th>
          <th className="amount">{metric ? metrics[metric] : "Throughput"}</th>
          <th className="amount">{best ? "Second best" : group ? "vs. best" : "Latency p95"}</th>
          <th>{best ? "Runs" : "Status · GPU time"}</th>
          <th aria-label="Actions" />
        </tr>
      </thead>
      <tbody>
        {items.map(({ winner: p, second, count }, i) => {
          const { run, trial, load } = p;
          const checked = picks.some((v) => v.key === p.key);
          const inSelection = picks.some((v) => v.run === run);
          return (
            <tr key={p.key} className={checked ? "chosen" : ""}>
              <td className="check">
                <input
                  type="checkbox"
                  aria-label={"Select " + runName(run) + " " + loadName(p)}
                  checked={checked}
                  disabled={!inSelection && picks.length >= 4}
                  onChange={() => toggle(p)}
                />
              </td>
              <td className="identity">
                <RunLink run={run} />
                <small>
                  {dateTime(run.started)}
                  {run.origin === "demo" ? " · Demo" : ""}
                </small>
              </td>
              <td className="workload">
                <strong>{domains[trial.domain] || "–"}</strong> {trial.model}
                {!best && count > 1 && <span className="muted"> +{count - 1}</span>}
                <small>{trial.dataset || "–"}</small>
              </td>
              <td className="hardware">
                {machine(run.machine)}
                <small>
                  {loadName(p)}
                  {load.gpus ? " · " + load.gpus + " GPU" : ""}
                </small>
              </td>
              <td className="amount main-value">
                <strong>{formatMetric(p, metric || "rate")}</strong>
                {best ? (
                  <Delta point={p} base={second} metric={metric} />
                ) : (
                  <small>
                    {load.wer != null
                      ? "WER " + formatMetric(p, "wer")
                      : load.cer != null
                        ? "CER " + formatMetric(p, "cer")
                        : load.first != null
                          ? "First " + formatMetric(p, "first")
                          : ""}
                  </small>
                )}
              </td>
              <td className="amount alternate">
                {group ? (
                  group.winner === p ? (
                    "Best"
                  ) : (
                    <Delta point={p} base={group.winner} metric={metric} />
                  )
                ) : best ? (
                  <>
                    <span className="compact">2nd </span>
                    {formatMetric(second, metric)}
                    <small>
                      <RunLink run={second.run}>{second.run.id.slice(0, 8)}</RunLink>
                    </small>
                  </>
                ) : (
                  <>
                    <span className="compact">p95 </span>
                    {formatMetric(p, "p95")}
                    <small>
                      {load.failed > 0 ? (
                        <span className="loss">{load.failed} failed</span>
                      ) : load.completed != null ? (
                        load.completed + " completed"
                      ) : (
                        ""
                      )}
                    </small>
                  </>
                )}
              </td>
              <td className="outcome">
                {best ? (
                  <>
                    <button className="plain" onClick={() => showGroup(p)}>
                      {count} runs
                    </button>
                    <small>
                      <Status value={run.status} />
                    </small>
                  </>
                ) : (
                  <>
                    <Status value={run.status} />
                    <small>
                      <span className="compact">GPU time </span>
                      {duration(run.gpu_seconds)}
                      {run.price_status === "recorded" ? " · " + usd(run.cost, 4) : ""}
                    </small>
                  </>
                )}
              </td>
              <td className="actions">
                <button onClick={() => preview(i)} aria-haspopup="dialog">
                  Preview
                </button>
                {best && (
                  <button className="plain" onClick={() => compare([second, p])}>
                    Compare pair
                  </button>
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

const encodePoints = (points) => points.map((p) => p.key).join(",");
function Explorer({ data }) {
  const [params, setParams] = useSearchParams();
  const [preview, setPreview] = useState(null);
  const f = Object.fromEntries(params);
  // Older list bookmarks carried filters or a cursor without an explicit view.
  const activeView = f.view || (params.size || !data.rows[0].trials ? "all" : "charts");
  const best = activeView === "best";
  const chart = activeView === "charts";
  const metric = best ? (Object.hasOwn(metrics, f.metric) ? f.metric : "rate") : null;
  const byRun = useMemo(() => new Map(data.rows.map((run) => [run.id, measurements(run)])), [data.rows]);
  const catalog = useMemo(() => Array.from(byRun.values()).flat(), [byRun]);
  function change(values, replace = true) {
    const next = new URLSearchParams(params);
    next.set("view", activeView);
    if (next.has("compare") && !("compare" in values)) next.delete("compare");
    if ("view" in values || keys.some((k) => k in values)) next.delete("group");
    if ("page" in values) next.delete("cursor");
    for (const [k, v] of Object.entries(values)) v ? next.set(k, v) : next.delete(k);
    setParams(next, { replace });
  }
  function decode(keys = "") {
    const points = [];
    for (const key of keys.split(",").slice(0, 4)) {
      const p = byRun.get(key.split(":")[0])?.find((v) => v.key === key);
      if (p && !points.some((v) => v.run === p.run)) points.push(p);
    }
    return points;
  }
  const picks = decode(f.pick);
  const comparing = decode(f.compare);
  function pick(point) {
    const prior = picks.find((p) => p.run === point.run);
    if (!prior && picks.length >= 4) return;
    const selected = prior
      ? prior !== point
        ? picks.map((p) => (p === prior ? point : p))
        : picks.filter((p) => p !== prior)
      : [...picks, point];
    change({ pick: encodePoints(selected) });
  }
  if (comparing.length >= 2 && comparing.length === f.compare.split(",").length)
    return (
      <Comparison
        points={comparing}
        byRun={byRun}
        update={(points) => change({ compare: encodePoints(points) })}
        close={() => change({ compare: null })}
      />
    );
  const filtered = [];
  for (const points of byRun.values()) {
    const run = points[0].run;
    const description = runName(run) + " " + machine(run.machine);
    const matching = points.filter((p) => matches(p, f, description));
    if (matching.length) filtered.push(matching);
  }
  const groups = best ? leaders(filtered.flat(), metric) : [];
  const group = f.group && groups.find((g) => g.ranked.some((p) => p.key === f.group));
  const results = group
    ? group.ranked.map((winner) => ({ winner, count: 1 }))
    : best
      ? groups
      : filtered.map((group) => ({ winner: representative(group), count: group.length }));
  const total = Math.ceil(results.length / 10);
  const requested = Number(f.page) || 1 + Number(f.cursor?.split(".")[1] || 0) / 10;
  const page = Math.max(1, Math.min(total, Math.floor(requested) || 1));
  const start = (page - 1) * 10;
  const current = preview != null ? results[preview]?.winner : null;
  const reset = () => change({ ...Object.fromEntries(keys.map((k) => [k, null])), page: null });
  return (
    <div className="explorer">
      {!data.rows[0].trials && (
        <p className="notice">
          This catalog contains summaries only. Publish the measurement index to enable rankings and
          comparisons.
        </p>
      )}
      <div className="title result-tools">
        <div className="switcher">
          {[
            ["charts", "Charts"],
            ["all", "All runs"],
            ["best", "Best runs"],
          ].map(([view, label]) => (
            <button
              key={label}
              aria-pressed={view === activeView}
              onClick={() => change({ view, page: null }, false)}
            >
              {label}
            </button>
          ))}
        </div>
        <div className="tools">
          {best && (
            <select
              aria-label="Rank by"
              value={metric}
              onChange={(e) => change({ metric: e.target.value, page: null })}
            >
              {Object.entries(metrics).map(([k, v]) => (
                <option key={k} value={k}>
                  {k === "rate" ? "Highest" : "Lowest"} {v}
                </option>
              ))}
            </select>
          )}
          <button
            className="primary"
            disabled={picks.length < 2}
            onClick={() => change({ compare: encodePoints(picks) }, false)}
          >
            Compare ({picks.length})
          </button>
        </div>
      </div>
      {best && (
        <details className="criteria">
          <summary>Best observed results for matching workloads and loads</summary>
          <p>
            At least two runs must match on workload, model, dataset, mode, GPU count, load type and level,
            and any recorded protocol and model revision. Machines can differ. The reported repeat counts.
            Partial runs, demos, known failures and token estimates are excluded. Percentages compare the best
            value with second place. A historical result with no final status is unverified.
          </p>
        </details>
      )}
      <Filters catalog={catalog} f={f} change={change} reset={reset} />
      {picks.length > 0 && (
        <div className="tools selection">
          <span>{picks.length} of 4 selected</span>
          {picks.map((p) => (
            <button key={p.key} onClick={() => pick(p)} aria-label={"Remove " + runName(p.run)}>
              {p.run.machine} · {p.run.id.slice(0, 8)} ×
            </button>
          ))}
          <button className="plain" onClick={() => change({ pick: null })}>
            Clear selection
          </button>
        </div>
      )}
      {f.group && (
        <div className="tools selection">
          <button onClick={() => change({ group: null, page: null })}>
            <Icon name="left" />
            All groups
          </button>
          {group ? "Ranked by " + metrics[metric].toLowerCase() : "This group is no longer available."}
        </div>
      )}
      {f.compare && (
        <div className="notice">
          This comparison is no longer available.{" "}
          <button onClick={() => change({ compare: null })}>Back to results</button>
        </div>
      )}
      {chart && filtered.length > 0 ? (
        <RunCharts
          compare={(points) => change({ compare: encodePoints(points) }, false)}
          points={filtered.flat()}
          filters={f}
          change={change}
          picks={picks}
          pick={pick}
          byRun={byRun}
        />
      ) : (
        <>
          <div className="subline">
            <span aria-live="polite">
              <strong>
                {group
                  ? results.length + " comparable runs"
                  : best
                    ? results.length + " groups"
                    : filtered.length + " of " + data.count + " runs"}
              </strong>{" "}
              · {group ? "Best first" : best ? "Most runs first" : "Newest first"}
            </span>
            <span>{data.published && "Updated " + dateTime(data.published) + " IST"}</span>
          </div>
          {!results.length ? (
            <div className="sheet empty">
              <h2>{best ? "No comparable runs" : "No matching runs"}</h2>
              <p>
                {best
                  ? "Choose a different metric or widen the filters to include two runs at the same load."
                  : "Try a different workload, date or measurement."}
              </p>
              <button
                onClick={() =>
                  change({
                    view: "all",
                    metric: null,
                    ...Object.fromEntries(keys.map((k) => [k, null])),
                    page: null,
                  })
                }
              >
                Show all runs
              </button>
            </div>
          ) : (
            <div className="sheet">
              <ResultsTable
                items={results.slice(start, start + 10)}
                metric={metric}
                group={group}
                showGroup={(p) => change({ group: p.key, page: null }, false)}
                picks={picks}
                toggle={pick}
                preview={(i) => setPreview(start + i)}
                compare={(points) => change({ compare: encodePoints(points) }, false)}
              />
              <div className="table-footer">
                <span>
                  {best
                    ? "Unrecorded status means completion is unverified."
                    : "Preview shows all loads. A dash means data is missing."}
                </span>
                <Pager page={page} total={total} change={change} />
              </div>
            </div>
          )}
        </>
      )}
      {current && (
        <Preview
          key={current.key}
          point={current}
          options={byRun.get(current.run.id)}
          picks={picks}
          onPick={pick}
          close={() => setPreview(null)}
          move={{
            previous: preview > 0 ? () => setPreview(preview - 1) : null,
            next: preview + 1 < results.length ? () => setPreview(preview + 1) : null,
          }}
        />
      )}
    </div>
  );
}

export default function HistoryPage() {
  const [params] = useSearchParams();
  const { data, error, reload, loading } = useLoad(indexURL);
  return (
    <>
      <div className="title">
        <h1>{params.has("compare") ? "Compare runs" : "Run results"}</h1>
        <button onClick={reload} disabled={loading}>
          <Icon name="refresh" />
          {loading && data ? "Refreshing…" : "Refresh"}
        </button>
      </div>
      {error ? (
        <ErrorNote error={error} reload={reload} />
      ) : !data ? (
        <Loading what="Loading runs" />
      ) : !data.count ? (
        <div className="sheet empty">
          <h2>No published runs</h2>
          <p>Refresh after the first results are published.</p>
        </div>
      ) : (
        <Explorer data={data} />
      )}
    </>
  );
}
