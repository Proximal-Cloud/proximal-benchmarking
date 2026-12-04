import { dataFile } from "../api.js";
import { Badge, Card, ErrorNote, Loading, Notice, useLoad } from "../ui.jsx";

function Samples({ w }) {
  if (!w.samples?.length) return null;
  return (
    <div className="samples">
      {w.samples.map((s, i) => (
        <div className="sample" key={i}>
          {s.audio && (
            <>
              <div className="muted small">language {s.lang}</div>
              <audio controls preload="none" src={dataFile(s.audio)} />
              {s.reference && <pre className="text">{s.reference}</pre>}
            </>
          )}
          {s.image && (
            <>
              <a href={dataFile(s.image)} target="_blank" rel="noreferrer">
                <img className="page-thumb" loading="lazy" src={dataFile(s.image)} alt={s.name} />
              </a>
              <div className="muted small">{s.name}</div>
              {s.reference && <pre className="text">{s.reference}</pre>}
            </>
          )}
          {s.text && (
            <>
              <div className="muted small">{[s.lang, s.speaker, s.default ? "default" : null].filter(Boolean).join(" · ")}</div>
              <pre className="text">{s.text}</pre>
            </>
          )}
          {s.prompt && (
            <>
              {s.turns && <div className="muted small">{s.turns} turns in the conversation</div>}
              {s.note && <div className="muted small">{s.note}</div>}
              <pre className="text">{s.prompt}</pre>
              {s.reply && <pre className="text out">{s.reply}</pre>}
            </>
          )}
        </div>
      ))}
    </div>
  );
}

// Benchmark data: per workload, the datasets, source and licence, record counts and sample records.
export default function DataPage() {
  const d = useLoad("/api/data");
  if (d.error) return d.error.status === 403 ? (<><h1>Benchmark data</h1><Notice tone="warn">{d.error.message}</Notice></>) : <ErrorNote error={d.error} />;
  if (!d.data) return <Loading />;
  return (
    <>
      <h1>Benchmark data</h1>
      <Notice tone="warn">
        Some of these datasets are non-commercial or research-only. Use them for internal benchmarking only: don't redistribute them or train on them.
      </Notice>
      <p className="muted small">Inputs folder: {d.data.inputs_dir}</p>
      {d.data.workloads.map((w) => (
        <Card key={w.key} title={w.label} actions={
          <>
            {w.defaults && <Badge title="A CLI run can override these sentences with --texts">defaults</Badge>}
            {w.synthetic && <Badge>synthetic</Badge>}
            {w.records != null && <Badge tone="info">{w.records.toLocaleString()} records</Badge>}
            {w.size_gb != null && <Badge tone="info">{w.size_gb} GB</Badge>}
            {!w.available && <Badge tone="warn">not built yet</Badge>}
          </>}>
          {!w.available && <Notice>{w.hint}</Notice>}
          {w.note && <p className="muted">{w.note}</p>}
          {w.by && Object.entries(w.by).map(([dim, counts]) => (
            <p key={dim}>By {dim}: {Object.entries(counts).map(([k, n]) => <Badge key={k}>{k}: {n}</Badge>)}</p>
          ))}
          {w.profiles && (
            <table className="numeric">
              <thead><tr><th>Session profile</th><th>Shared prompt</th><th>New input / turn</th><th>Reply</th><th>Turns / student-day</th><th>Pause between turns</th><th>History summarised at</th></tr></thead>
              <tbody>
                {Object.entries(w.profiles).map(([k, p]) => (
                  <tr key={k}><td>{k}</td><td>{p.system_prompt_tokens.toLocaleString()}</td><td>{p.turn_new_input_tokens.toLocaleString()}</td><td>{p.turn_output_tokens.toLocaleString()}</td><td>{p.turns_per_student_day}</td><td>{p.think_time_s ? `${p.think_time_s} s` : "none"}</td><td>{p.compact_at_tokens.toLocaleString()}</td></tr>
                ))}
              </tbody>
            </table>
          )}
          {w.sources?.length > 0 && (
            <table>
              <thead><tr><th>Files</th><th>Source</th><th>Licence</th></tr></thead>
              <tbody>{w.sources.map((s, i) => <tr key={i}><td><code>{s.files}</code></td><td>{s.source}</td><td>{s.licence}</td></tr>)}</tbody>
            </table>
          )}
          <Samples w={w} />
        </Card>
      ))}
    </>
  );
}
