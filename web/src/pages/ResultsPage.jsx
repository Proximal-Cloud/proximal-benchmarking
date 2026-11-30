import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { Badge, Card, ErrorNote, Loading, Notice, RunFlags, Stat, num, pct, useLoad, usd } from "../ui.jsx";

// Picks a finished run; with no id in the URL, the latest one.
export function RunPicker({ id, base }) {
  const nav = useNavigate();
  const runs = useLoad("/api/runs");
  const done = (runs.data?.runs || []).filter((r) => r.summary);
  useEffect(() => {
    if (!id && done.length) nav(`${base}/${done[0].id}`, { replace: true });
  }, [id, done.length]); // eslint-disable-line react-hooks/exhaustive-deps
  if (runs.data && !done.length) return <Notice>No finished runs yet. Run the benchmarks on the server (README, steps 10 to 12); finished runs show up here.</Notice>;
  return (
    <select value={id || ""} onChange={(e) => nav(`${base}/${e.target.value}`)}>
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

// Results: cost per unit / student-day / student-month at a chosen utilization and price,
// throughput, latency percentiles, and the operating point checked against the latency targets.
export default function ResultsPage() {
  const { id } = useParams();
  const d = useLoad(id ? `/api/runs/${encodeURIComponent(id)}/detail` : null);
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
  const { summary: s, report, spec, benchmarks, row } = d.data;
  if (!s) return <>{head}<Notice tone="warn">This run has no report (status: {row.status}).</Notice></>;

  const u = util ?? s.utilization;
  const p = price ?? s.usd_per_gpu_hour;
  const dpm = s.days_per_month;
  const target = s.target_usd_per_student_month;
  const perGpuS = p / 3600;
  // Same rule as bench/cost_report.py: speech lines + the cheapest LLM line that ran.
  const costed = s.lines.filter((l) => l.gpu_s_per_student_day != null);
  const llms = costed.filter((l) => l.kind === "llm");
  const pick = llms.length ? llms.reduce((a, b) => (a.gpu_s_per_student_day <= b.gpu_s_per_student_day ? a : b)) : null;
  const chosen = costed.filter((l) => l.kind !== "llm").concat(pick ? [pick] : []);
  const dayPure = chosen.reduce((t, l) => t + l.gpu_s_per_student_day * perGpuS, 0);
  const month = (dayPure / u) * dpm;
  const changed = util != null || price != null;

  return (
    <>
      {head}
      <p className="muted">
        {s.machine_label} · {row.name} · {row.mode || "command line"} · {row.created} · {s.tier_label || "tier not recorded"} <RunFlags summary={s} />{" "}
        {row.is_baseline && <Badge tone="info">baseline</Badge>}
      </p>
      {s.demo && <Notice tone="warn">Demo engine: a mock model server and stored cn14 results. These numbers are not measurements of this machine.</Notice>}
      {s.below_floor.length > 0 && <Notice tone="bad">Below the quality floor: {s.below_floor.join(", ")}. A change that drops below the floor doesn't ship.</Notice>}
      {d.data.repeats && <Notice>Ran {d.data.repeats.repeats.length} times; this is the middle result ({d.data.repeats.reported}).</Notice>}

      <Card>
        <div className="row controls">
          <label>
            Utilization <strong>{Math.round(u * 100)}%</strong>
            <input type="range" min={10} max={100} step={5} value={Math.round(u * 100)} onChange={(e) => setUtil(Number(e.target.value) / 100)} />
          </label>
          <label>
            $ per GPU-hour
            <input type="number" step="0.01" min="0.01" value={p} onChange={(e) => setPrice(Number(e.target.value) || s.usd_per_gpu_hour)} style={{ width: 90 }} />
          </label>
          {changed && <button onClick={() => { setUtil(null); setPrice(null); }}>Reset to the run's values</button>}
          <span className="spacer" />
          {d.data.has_report_html && <a className="button" href={`/api/runs/${encodeURIComponent(id)}/report`} target="_blank" rel="noreferrer">Full report (HTML)</a>}
        </div>
        <div className="stats">
          <Stat label="Per student-month" value={usd(month)} sub={`at ${Math.round(u * 100)}% utilization · target ${usd(target)}`} tone={month <= target ? "ok" : "bad"} />
          <Stat label="Per student-day" value={usd(dayPure / u, 3)} sub={`at ${Math.round(u * 100)}% utilization`} />
          <Stat label="Per student-month, pure compute" value={usd(dayPure * dpm)} sub="100% utilization" />
          <Stat label="vs target" value={`${num(month / target, 1)}×`} sub={month <= target ? "within the target" : "over the target"} tone={month <= target ? "ok" : "bad"} />
        </div>
        {s.missing.length > 0 && <p className="muted small">Not in the total (not run): {s.missing.join(", ")}.</p>}
      </Card>

      <Card title="Cost per student, by line">
        <div className="scroll-x">
          <table className="numeric">
            <thead>
              <tr>
                <th>Line</th><th>Model</th><th>Operating point</th><th>Throughput</th><th>GPU-s / student-day</th><th>$ / day</th><th>$ / month</th><th>Hosted API $ / month</th><th>Latency target vs measured</th>
              </tr>
            </thead>
            <tbody>
              {s.lines.map((l) => {
                const day = l.gpu_s_per_student_day == null ? null : (l.gpu_s_per_student_day * perGpuS) / u;
                return (
                  <tr key={l.line} className={l.gpu_s_per_student_day == null ? "muted" : ""}>
                    <td>{l.line}{pick && l.kind === "llm" && l !== pick && <Badge title="The total uses the cheapest LLM line">not in total</Badge>}</td>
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
                  <td>{usd(x.gpu_s_per_unit == null ? null : x.gpu_s_per_unit * perGpuS, 4)}</td>
                  <td>{usd(x.gpu_s_per_unit == null ? null : (x.gpu_s_per_unit * perGpuS) / u, 4)}</td>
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
                <td>ASR</td><td>{q.label}</td><td>{pct(q.value)}</td>
                <td>{q.floor == null ? <span className="muted">not set</span> : `≤ ${pct(q.floor)}`}</td>
                <td>{q.floor == null ? null : <Badge tone={q.below_floor ? "bad" : "ok"}>{q.below_floor ? "below floor" : "ok"}</Badge>}</td>
              </tr>
            ))}
            {["TTS", "OCR", "Chatbot", "Socratic tutor"].map((w) => (
              <tr key={w} className="muted"><td>{w}</td><td colSpan={4}>No quality measure yet (roadmap 1.2)</td></tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">Floors come from <code>quality_floors</code> in config/spec.yaml; set them from the baseline run.</p>
      </Card>

      {benchmarks.map((b) => (
        <Card key={b.file} title={`Latency percentiles: ${b.title}${b.model ? ` · ${b.model}` : ""}`} actions={b.demo_fixture ? <Badge tone="warn">stored result</Badge> : null}>
          <PercentileTable bench={b} p99Min={d.data.p99_min_samples} />
        </Card>
      ))}

      {report.notes?.length > 0 && (
        <Card title="Notes">
          <ul>{report.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
          <p className="muted small">Latency targets: first token p95 ≤ {spec.slo.llm_ttft_p95_s} s, per output token p95 ≤ {spec.slo.llm_tpot_p95_ms} ms, ASR p95 ≤ {spec.slo.asr_latency_p95_s} s, OCR p95 ≤ {spec.slo.ocr_page_latency_p95_s} s per page, TTS ≥ {spec.slo.tts_realtime_margin}× real time. Cost is quoted at the highest load that still meets them.</p>
        </Card>
      )}
    </>
  );
}
