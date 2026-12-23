import { useState } from "react";
import { Badge, Card, ErrorNote, Loading, num, pct, useLoad } from "./ui.jsx";

const measures = [
  ["duration_ms", "Duration (ms)"], ["time_to_first_token_ms", "First token (ms)"],
  ["tpot_ms", "Time per token (ms)"], ["input_tokens", "Input tokens"], ["output_tokens", "Output tokens"],
  ["cost_usd", "Cost (USD)", (x) => num(x, 6)], ["load_wer", "Load word error rate", pct],
  ["audio_s", "Audio (s)"], ["stall_s", "Stall (s)"], ["wer", "Word error rate", pct],
  ["region_cer", "Region character error rate", pct], ["score", "Score", pct],
];

function Steps({ run, trace }) {
  const [offset, setOffset] = useState(0);
  const { data, error } = useLoad(trace.steps ? `/api/runs/${encodeURIComponent(run)}/traces/${trace.trial}?offset=${offset}` : null);
  if (!trace.steps) return <p>No request details were recorded for this benchmark.</p>;
  if (error) return <ErrorNote error={error} />;
  if (!data) return <Loading />;
  return <TraceTable trace={trace} data={data} offset={offset} setOffset={setOffset} />;
}

export function TraceTable({ trace, data, offset, setOffset }) {
  const { rows, page_size: size } = data;
  const columns = measures.filter(([key]) => rows.some((r) => r[key] != null));
  return <>
    <div className="scroll-x">
      <table>
        <thead><tr><th>Load</th><th>Trajectory</th><th>Step</th><th>Outcome</th>
          {columns.map(([key, title]) => <th key={key}>{title}</th>)}
        </tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={`${r.session}-${r.step}`}>
            <td>{r.load_index + 1}</td><td>{r.session}</td><td>{r.step}</td>
            <td>{r.outcome === "completed" ? "Completed" : <Badge tone="warn">{r.outcome.replaceAll("_", " ")}</Badge>}</td>
            {columns.map(([key, , format = num]) => <td key={key}>{format(r[key])}</td>)}
          </tr>
        ))}</tbody>
      </table>
    </div>
    <div className="row">
      <span className="muted small" aria-live="polite">Steps {num(offset + 1)}–{num(offset + rows.length)} of {num(trace.steps)}</span>
      <span className="spacer" />
      <button disabled={!offset} onClick={() => setOffset(offset - size)}>Previous</button>
      <button disabled={offset + size >= trace.steps} onClick={() => setOffset(offset + size)}>Next</button>
    </div>
  </>;
}

export default function Trajectories({ run, benchmarks }) {
  const [selected, setSelected] = useState("");
  const trials = benchmarks.filter((b) => b.trace);
  if (!trials.length) return null;
  const current = trials.find((b) => b.trace.trial === selected) || trials[0];
  const trace = current.trace;
  return (
    <Card title="Inference trajectories" actions={<Badge>ATIF v2</Badge>}>
      <div className="row">
        <select aria-label="Benchmark trajectory" value={trace.trial} onChange={(e) => setSelected(e.target.value)}>
          {trials.map((b) => <option key={b.trace.trial} value={b.trace.trial}>{b.title}{b.model ? ` · ${b.model}` : ""}</option>)}
        </select>
        <span className="muted small">{num(trace.trajectories)} trajectories · {num(trace.steps)} steps</span>
      </div>
      {trace.unavailable > 0 && <p className="muted small">Loads without request details · {trace.unavailable}</p>}
      <Steps key={trace.trial} run={run} trace={trace} />
    </Card>
  );
}
