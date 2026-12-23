import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import Trajectories from "../Trajectories.jsx";
import { isDemo } from "../api.js";
import { cheapestLlm, inTotal, monthlyTotal, priceChoice, pureMonth, targetVerdict } from "../cost.js";
import { Badge, Card, ErrorNote, Loading, Notice, RunFlags, Stat, num, pct, signedPct, useLoad, usd } from "../ui.jsx";

// Picks a finished run; with no id in the URL, the latest one.
export function RunPicker({ id, base }) {
  const nav = useNavigate();
  const runs = useLoad("/api/runs");
  const done = (runs.data?.runs || []).filter((r) => r.summary);
  useEffect(() => {
    if (!id && done.length) nav(`${base}/${done[0].id}`, { replace: true });
  }, [id, done.length]); // eslint-disable-line react-hooks/exhaustive-deps
  if (runs.error) return <ErrorNote error={runs.error} />;
  if (!runs.data) return <Loading what="Loading runs" />;
  if (!done.length) return <Notice>No finished runs yet. <Link to="/">Start one</Link>.</Notice>;
  return (
    <select aria-label="Finished benchmark run" value={id || ""} onChange={(e) => nav(`${base}/${e.target.value}`)}>
      {done.map((r) => (
        <option key={r.id} value={r.id}>
          {r.id} · {r.name}{r.mode ? ` · ${r.mode}` : ""}{r.is_baseline ? " · baseline" : ""}
        </option>
      ))}
    </select>
  );
}

function Check({ c }) {
  if (c.measured == null) return <div className="muted">{c.name}: not measured</div>;
  const op = c.kind === "max" ? "≤" : "≥";
  return (
    <div>
      <Badge tone={c.met ? "ok" : "bad"}>{c.met ? "met" : "missed"}</Badge> {c.name}: {num(c.measured)} {c.unit} (target {op} {c.target} {c.unit})
    </div>
  );
}

function TutorTiming({ bench, price }) {
  const levels = bench.levels.filter((level) => level.timing);
  if (!levels.length) return null;
  return (
    <Card title={`On-time tutor turns · ${bench.model || bench.title}`}>
      <p className="muted small">Both timing limits must pass on the same turn. The lowest client pass rate is a diagnostic. Compute cost uses the selected GPU price at full utilization.</p>
      <div className="scroll-x">
        <table className="numeric">
          <thead><tr><th>Load</th><th>Recorded status</th><th>On time / issued</th><th>On time / min</th><th>Lowest client rate</th><th>GPU-s</th><th>$ / 1,000 on time</th></tr></thead>
          <tbody>
            {levels.map(({ label, timing: t }, i) => (
              <tr key={i}>
                <td>{label}</td><td>{t.status}</td><td>{num(t.passed)} / {num(t.issued)}</td><td>{num(t.per_min)}</td>
                <td className={t.worst_pass === 0 ? "bad-text" : ""}>{t.worst_issued ? `${t.worst_pass} / ${t.worst_issued}` : "–"}</td>
                <td>{num(t.gpu_seconds)}</td>
                <td>{usd(price != null && t.gpu_seconds && t.passed ? price * t.gpu_seconds * 1000 / (3600 * t.passed) : null, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

export function PercentileTable({ bench, p99Min }) {
  const rows = [];
  for (const lv of bench.levels) for (const m of lv.metrics) rows.push({ lv, m });
  if (!rows.length) return <p className="muted">No latency percentiles in this result.</p>;
  return (
    <div className="scroll-x">
      <table className="numeric">
        <thead>
          <tr>
            <th>Load level</th><th>Metric</th><th>p50</th><th>p95</th><th>p99</th><th>mean</th><th>max</th><th>samples</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ lv, m }, i) => (
            <tr key={i}>
              <td>{lv.label}{lv.errors > 0 && <Badge tone="bad">{lv.errors} errors</Badge>}</td>
              <td>{m.name}{m.unit ? ` (${m.unit})` : ""}</td>
              <td>{num(m.p50, 3)}</td>
              <td>{num(m.p95, 3)}</td>
              <td>
                {num(m.p99, 3)}
                {m.p99_low_confidence && <Badge tone="warn" title={`Fewer than ${p99Min} samples at this level: p99 is close to the single slowest request`}>low confidence</Badge>}
              </td>
              <td>{num(m.mean, 3)}</td>
              <td>{num(m.max, 3)}</td>
              <td>{m.n ?? "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// What an OCR quality number covers: the worker count it was measured at and how much reference text.
function coverageLabel(q) {
  const parts = [];
  if (q.workers != null) parts.push(`${q.workers} workers`);
  if (q.reference_regions != null) parts.push(`${q.matched_regions ?? 0}/${q.reference_regions} reference regions`);
  if (q.reference_chars != null) parts.push(`${q.reference_chars} reference characters`);
  return parts.join(" · ");
}

function ocrQualityRows(benchmarks) {
  const rows = [];
  for (const b of benchmarks || []) {
    if (b.workload !== "ocr") continue;
    for (const lv of b.levels) {
      if (lv.quality && lv.quality.region_cer != null) rows.push(lv);
    }
  }
  return rows;
}

// Results: cost per unit / student-day / student-month at a chosen utilization and price,
// throughput, latency percentiles, and the operating point checked against the latency targets.
export default function ResultsPage() {
  const { id } = useParams();
  const d = useLoad(id ? `/api/runs/${encodeURIComponent(id)}/detail` : null);
  const meta = useLoad("/api/meta");
  const [util, setUtil] = useState(null);
  const [price, setPrice] = useState(null);
  useEffect(() => {
    setUtil(null);
    setPrice(null);
  }, [id]);

  const head = (
    <div className="row">
      <h1>Results</h1>
      <span className="spacer" />
      <RunPicker id={id} base="/results" />
    </div>
  );
  if (!id) return head;
  if (d.error) return <>{head}<ErrorNote error={d.error} /></>;
  if (!d.data) return <>{head}<Loading /></>;
  const { summary: s, report, spec, benchmarks, baseline, row } = d.data;
  if (!s) return <>{head}<Notice tone="warn">This run has no report (status: {row.status}). <Link to={`/runs/${id}`}>See its log</Link>.</Notice></>;

  const u = util ?? s.utilization;
  const choice = priceChoice(s, meta.data?.machines, price);
  const invalidPrice = price != null && (!Number.isFinite(Number(price)) || Number(price) <= 0);
  const p = invalidPrice ? null : choice.price;
  const dpm = s.days_per_month;
  const target = s.target_usd_per_student_month;
  const perGpuS = p == null ? null : p / 3600;
  // The saved total already follows bench/reporting/cost.py: a speech row counts only when slo_met is true.
  const month = monthlyTotal(s, p, u);
  const pure = pureMonth(s, p);
  const day = month == null || !dpm ? null : month / dpm;
  const pick = cheapestLlm(s.lines);
  // A total that leaves workloads out is not a pass, even when it is below the target.
  const verdict = targetVerdict(month, target, s.missing);
  const targetTone = verdict === "within" ? "ok" : verdict === "over" ? "bad" : undefined;
  const verdictText = { within: "within the target", over: "over the target", incomplete: "incomplete workload costs" }[verdict] ?? "no saved total";
  const showingRecorded = p === s.usd_per_gpu_hour && u === s.utilization;
  const changed = util != null || price != null;
  const ocrRows = ocrQualityRows(benchmarks);

  return (
    <>
      {head}
      <p className="muted">
        {s.machine_label} · {row.name} · {row.mode || "command line"} · {row.created} · {s.tier_label || "tier not recorded"} <RunFlags summary={s} />{" "}
        {row.is_baseline && <Badge tone="info">baseline</Badge>}
      </p>
      {s.demo && !isDemo && <Notice tone="warn">Demo engine: a mock model server and stored cn14 results. These numbers are not measurements of this machine.</Notice>}
      {s.below_floor.length > 0 && <Notice tone="bad">Below the quality floor: {s.below_floor.join(", ")}. A change that drops below the floor doesn't ship.</Notice>}
      {d.data.repeats && <Notice>Ran {d.data.repeats.repeats.length} times; this is the middle result ({d.data.repeats.reported}).</Notice>}

      <Card className="estimate-panel">
        <div className="stats" aria-live="polite">
          <Stat label={s.missing.length ? "Partial cost per student-month" : "Cost per student-month"}
            value={usd(month)} tone={targetTone}
            sub={s.missing.length ? <>Excludes {s.missing.join(", ")}</> : <>At {Math.round(u * 100)}% utilization</>} />
          <Stat label="Monthly target" value={usd(target)}
            sub={verdict === "within" || verdict === "over" ? <>{num(month / target, 2)}× · {verdictText}</> : verdictText} />
          <Stat label="Per student-day" value={usd(day, 3)} sub={<>Over {dpm} days</>} />
          <Stat label="Monthly compute" value={usd(pure)} sub="At 100% utilization" />
          {baseline && showingRecorded && (
            <Stat label={s.missing.length ? "Partial cost vs baseline" : "Change from baseline"}
              value={baseline.note ? "Unavailable" : signedPct(baseline.delta)}
              sub={<>{baseline.note} <Link to={`/compare/${baseline.id}/${id}`}>Compare runs</Link></>} />
          )}
        </div>
        <div className="row controls">
          <label>
            Utilization <strong>{Math.round(u * 100)}%</strong>
            <input type="range" min={10} max={100} step={5} value={Math.round(u * 100)} onChange={(e) => setUtil(Number(e.target.value) / 100)} />
          </label>
          <label>
            $ per GPU-hour
            <input type="number" step="0.01" min="0.01" aria-invalid={invalidPrice} value={price ?? p ?? ""} onChange={(e) => setPrice(e.target.value)} />
          </label>
          {changed && <button onClick={() => { setUtil(null); setPrice(null); }}>Reset</button>}
          <span className="spacer" />
          {!isDemo && d.data.has_report_html && <a className="button" href={`/api/runs/${encodeURIComponent(id)}/report`} target="_blank" rel="noreferrer">Full report (HTML)</a>}
          <Link className="button primary" to={`/detail/${id}`}>Detailed results</Link>
        </div>
        {invalidPrice && <p role="alert" className="bad-text">Enter a GPU hourly price above zero.</p>}
        {!invalidPrice && !showingRecorded && (
          <p className="muted small">
            Recalculation{choice.source === "recalculation" ? ` at the price saved for ${s.machine} (${usd(p)} per GPU-hour)` : ""}.
            Recorded result: {usd(s.total_usd_month_at_util)} per student-month at {Math.round(s.utilization * 100)}% utilization and {usd(s.usd_per_gpu_hour)} per GPU-hour.{" "}
            <button className="link" onClick={() => { setPrice(s.usd_per_gpu_hour); setUtil(s.utilization); }}>Show the recorded result</button>
          </p>
        )}
      </Card>

      <Card title="Cost per student by workload">
        <div className="scroll-x">
          <table className="numeric workload-cost">
            <thead>
              <tr>
                <th>Workload</th><th>Model</th><th>Operating point</th><th>Throughput</th><th>GPU-s / student-day</th><th>$ / day</th><th>$ / month</th><th>Hosted API $ / month</th><th>Latency target vs measured</th>
              </tr>
            </thead>
            <tbody>
              {s.lines.map((l) => {
                const day = perGpuS == null || l.gpu_s_per_student_day == null ? null : (l.gpu_s_per_student_day * perGpuS) / u;
                return (
                  <tr key={l.line} className={l.gpu_s_per_student_day == null ? "muted" : ""}>
                    <td>{l.line}{l.gpu_s_per_student_day != null && !inTotal(l, pick, s.missing) && <Badge title={l.kind === "llm" ? "The total uses the cheapest LLM line" : l.slo_met === false ? "Measured, but the latency target was missed, so the total leaves it out" : "Measured, but its latency target was not checked, so the total leaves it out"}>not in total</Badge>}</td>
                    <td>{l.model}</td>
                    <td>{l.measured}</td>
                    <td>{l.throughput}</td>
                    <td>{num(l.gpu_s_per_student_day, 1)}</td>
                    <td>{usd(day, 4)}</td>
                    <td>{usd(day == null ? null : day * dpm)}</td>
                    <td>{usd(l.api_usd_month)}</td>
                    <td className="left">{(l.checks || []).map((c, i) => <Check key={i} c={c} />)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {benchmarks.map((bench) => <TutorTiming key={bench.file} bench={bench} price={p} />)}

      <Card title="Cost per unit">
        <div className="scroll-x">
          <table className="numeric">
            <thead>
              <tr><th>Line</th><th>Model</th><th>Unit</th><th>Throughput</th><th>GPU-s / unit</th><th>$ / unit (pure compute)</th><th>$ / unit at {Math.round(u * 100)}%</th><th>Note</th></tr>
            </thead>
            <tbody>
              {(report.units || []).map((x, i) => (
                <tr key={i}>
                  <td>{x.line}</td><td>{x.model}</td><td>{x.unit}</td><td>{x.throughput}</td>
                  <td>{num(x.gpu_s_per_unit, 2)}</td>
                  <td>{usd(perGpuS == null || x.gpu_s_per_unit == null ? null : x.gpu_s_per_unit * perGpuS, 4)}</td>
                  <td>{usd(perGpuS == null || x.gpu_s_per_unit == null ? null : (x.gpu_s_per_unit * perGpuS) / u, 4)}</td>
                  <td className="left muted">{x.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="Quality">
        <table>
          <thead><tr><th>Workload</th><th>Measure</th><th>Value</th><th>Floor</th><th></th></tr></thead>
          <tbody>
            {Object.entries(s.quality).map(([k, q]) => (
              <tr key={k}>
                <td>{q.workload || "ASR"}</td><td>{q.label}</td><td>{pct(q.value)}</td>
                <td>{q.floor == null ? <span className="muted">not set</span> : `${q.lower_is_better === false ? "≥" : "≤"} ${pct(q.floor)}`}</td>
                <td>{q.floor == null ? null : <Badge tone={q.below_floor ? "bad" : "ok"}>{q.below_floor ? "below floor" : "ok"}</Badge>}</td>
              </tr>
            ))}
            {ocrRows.length === 0 ? (
              <tr className="muted"><td>OCR</td><td colSpan={4}>No quality measure yet (roadmap 1.2)</td></tr>
            ) : ocrRows.map((lv) => (
              <tr key={`${lv.label}-${lv.quality.workers}`}>
                <td>OCR</td>
                <td>Region CER<div className="muted small">{coverageLabel(lv.quality)}</div></td>
                <td>{pct(lv.quality.region_cer)}</td>
                <td><span className="muted">not set</span></td>
                <td></td>
              </tr>
            ))}
            {["TTS", "Socratic tutor"].filter((w) => !Object.values(s.quality).some((q) => q.workload === w)).map((w) => (
              <tr key={w} className="muted"><td>{w}</td><td colSpan={4}>Not scored in this run{w === "TTS" ? " (run python -m bench.workloads.tts.intelligibility)" : " (tick \"Judge the tutor's replies\" on the Run page)"}</td></tr>
            ))}
            <tr className="muted"><td>Chatbot</td><td colSpan={4}>No quality measure yet (roadmap 1.2)</td></tr>
          </tbody>
        </table>
        <p className="muted small">Floors come from the settings saved with this run.</p>
      </Card>

      <Trajectories key={id} run={id} benchmarks={benchmarks} />

      {benchmarks.map((b) => (
        <Card key={b.file} title={`Latency percentiles: ${b.title}${b.model ? ` · ${b.model}` : ""}`} actions={b.demo_fixture ? <Badge tone="warn">stored result</Badge> : null}>
          <PercentileTable bench={b} p99Min={d.data.p99_min_samples} />
        </Card>
      ))}

      {report.notes?.length > 0 && (
        <Card title="Notes">
          <ul>{report.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
          <p className="muted small">Latency targets: first token p95 ≤ {spec.slo.llm_ttft_p95_s} s, per output token p95 ≤ {spec.slo.llm_tpot_p95_ms} ms, ASR p95 ≤ {spec.slo.asr_latency_p95_s} s, OCR p95 ≤ {spec.slo.ocr_page_latency_p95_s} s per page, TTS ≥ {spec.slo.tts_realtime_margin}× real time. For versioned tutor runs, cost uses the highest output rate that meets the recorded service targets.</p>
        </Card>
      )}
    </>
  );
}
