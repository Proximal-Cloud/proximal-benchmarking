import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { dataFile } from "../api.js";
import { Badge, Card, ErrorNote, Loading, LogView, Notice, RunFlags, Status, num, pct, useLoad } from "../ui.jsx";

function Sample({ s }) {
  return (
    <div className="sample">
      <div className="muted small">
        {[s.level, s.lang && `language ${s.lang}`, s.student && `${s.student} turn ${s.turn}`, s.page_name, s.audio_name].filter(Boolean).join(" · ")}
        {s.wer != null && <Badge tone="info">WER {pct(s.wer)} · CER {pct(s.cer)}</Badge>}
        {s.latency_s != null && <Badge>{num(s.latency_s, 2)} s</Badge>}
        {s.score != null && <Badge tone="info" title={s.reason || ""}>judge {pct(s.score)}</Badge>}
        {s.ttft_s != null && <Badge>first token {num(s.ttft_s, 2)} s</Badge>}
        {s.completion_tokens != null && <Badge>{s.prompt_tokens} in / {s.completion_tokens} out tokens</Badge>}
      </div>
      {s.audio && <audio controls preload="none" src={dataFile(s.audio)} />}
      {s.page && <a href={dataFile(s.page)} target="_blank" rel="noreferrer"><img className="page-thumb" loading="lazy" src={dataFile(s.page)} alt={s.page_name} /></a>}
      {s.input && (<><div className="label">Input</div><pre className="text">{s.input}</pre></>)}
      {s.reference && (<><div className="label">Reference</div><pre className="text">{s.reference}</pre></>)}
      {s.hidden && <div className="muted small">Reference text and media are hidden: your account can't see the research-only datasets.</div>}
      <div className="label">Model output</div>
      <pre className="text out">{s.output || "(empty)"}</pre>
    </div>
  );
}

// Detailed results: sample model outputs side by side across models with their quality score,
// plus everything needed to repeat the run.
export default function DetailPage() {
  const { id } = useParams();
  const d = useLoad(`/api/runs/${encodeURIComponent(id)}/detail`);
  const [log, setLog] = useState(null);
  if (d.error) return <ErrorNote error={d.error} />;
  if (!d.data) return <Loading />;
  const { summary: s, run, benchmarks, row, logs } = d.data;
  const setup = run.setup || {};
  const plan = run.plan || row.plan || {};

  // Group result files by workload so models sit side by side.
  const byWorkload = {};
  for (const b of benchmarks) (byWorkload[b.workload] ||= []).push(b);

  return (
    <>
      <div className="row">
        <h1>Detailed results</h1>
        <span className="spacer" />
        <Link className="button" to={`/results/${id}`}>Results</Link>
        <Link className="button" to={`/runs/${id}`}>Job log</Link>
      </div>
      <p className="muted">
        {id} · {row.name} · <Status value={row.status} /> <RunFlags summary={s} />
      </p>

      <Card title="Sample outputs">
        {!benchmarks.some((b) => b.samples.length) && (
          <Notice>
            This run stored no sample outputs. Runs made before sample capture was added, the public ShareGPT benchmark and TTS don't have them{s?.demo ? "; in a demo run, ASR and OCR are stored results without samples" : ""}.
          </Notice>
        )}
        {Object.entries(byWorkload).map(([w, list]) => {
          const withSamples = list.filter((b) => b.samples.length);
          if (!withSamples.length) return null;
          return (
            <div key={w}>
              <h3>{withSamples[0].title}</h3>
              <div className="side-by-side" style={{ gridTemplateColumns: `repeat(${withSamples.length}, minmax(320px, 1fr))` }}>
                {withSamples.map((b) => (
                  <div key={b.file}>
                    <div className="col-head">
                      {b.model}
                      {b.quality.wer != null && <Badge tone="info">WER {pct(b.quality.wer)} · CER {pct(b.quality.cer)}</Badge>}
                      {b.quality.judge_score != null && <Badge tone="info">judge score {pct(b.quality.judge_score)}</Badge>}
                      {w === "socratic" && !list.some((x) => x.quality.judge_score != null) && <Badge title="This run did not include the tutor judge">quality: not scored in this run</Badge>}
                    </div>
                    {b.samples.slice(0, 10).map((x, i) => <Sample key={i} s={x} />)}
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </Card>

      {benchmarks.filter((b) => b.quality_by_lang && Object.keys(b.quality_by_lang).length).map((b) => (
        <Card key={b.file} title="ASR error rates by language">
          <table className="numeric">
            <thead><tr><th>Language</th><th>Word error rate</th><th>Character error rate</th><th>Reference words</th></tr></thead>
            <tbody>
              {Object.entries(b.quality_by_lang).map(([lang, q]) => (
                <tr key={lang}><td>{lang}</td><td>{pct(q.wer)}</td><td>{pct(q.cer)}</td><td>{q.ref_words}</td></tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Character error rate matters more for Indian scripts.</p>
        </Card>
      ))}

      <Card title="Setup (what it takes to repeat this run)">
        {!run.setup && <Notice>This run was made with scripts/run_all.sh, which doesn't record the setup. Runs started from the app or with <code>python -m app.plan_run</code> do.</Notice>}
        {run.setup && (
          <table>
            <tbody>
              <tr><th>Code version</th><td>{setup.code_version || "?"}{setup.code_dirty && <Badge tone="warn">uncommitted changes</Badge>}</td></tr>
              <tr><th>Engine</th><td>{setup.engine} {setup.engine_version}</td></tr>
              <tr><th>Hardware tier</th><td>{setup.tier_label}</td></tr>
              <tr><th>GPUs</th><td>{(setup.gpus || []).map((g) => `${g.index}: ${g.name} ${Math.round(g.memory_gb)} GB`).join(", ") || "none"} · driver {setup.driver || "?"}</td></tr>
              <tr><th>GPUs used</th><td>LLM on {setup.gpu_ids?.llm}, speech/OCR on {setup.gpu_ids?.speech}</td></tr>
              <tr><th>Serving flags</th><td>prefix cache {setup.serving?.prefix_cache ? "on" : "off"} · KV cache {setup.serving?.kv_fp8 ? "FP8" : "default"} · max sequences {setup.serving?.max_seqs}</td></tr>
              <tr><th>Session profile</th><td>{setup.profile} <span className="muted">{JSON.stringify(setup.profile_settings)}</span></td></tr>
              {Object.entries(setup.models || {}).map(([k, m]) => (
                <tr key={k}><th>Model {k}</th><td>{m.repo} <span className="muted">@ {m.revision || "revision not recorded"}</span></td></tr>
              ))}
              <tr><th>Plan</th><td>{plan.mode} · {plan.repeats} repeat(s) · {Object.entries(plan.cells || {}).map(([w, ms]) => `${w}: ${ms.join(", ")}`).join(" · ")}</td></tr>
            </tbody>
          </table>
        )}
      </Card>

      {run.steps?.length > 0 && (
        <Card title="Steps">
          <table>
            <tbody>
              {run.steps.map((x) => (
                <tr key={x.key}><td>{x.label}</td><td><Status value={x.state} /></td><td className="muted">{x.started?.slice(11)} → {x.ended?.slice(11)}</td><td className="bad-text">{x.error}</td></tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}

      <Card title="Logs" actions={
        <select value={log || ""} onChange={(e) => setLog(e.target.value || null)}>
          <option value="">Pick a log…</option>
          {logs.map((l) => <option key={l}>{l}</option>)}
        </select>}>
        {log ? <LogView runId={id} name={log} live={false} /> : <p className="muted">Each benchmark's own log is kept in the run folder: {row.dir}</p>}
      </Card>
    </>
  );
}
