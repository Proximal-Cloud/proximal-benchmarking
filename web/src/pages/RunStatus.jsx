import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api.js";
import { useSession } from "../App.jsx";
import { Card, ErrorNote, Loading, LogView, Notice, Status, useLoad } from "../ui.jsx";
import { startedBy } from "../runs.js";

const MARK = { done: "✓", failed: "✕", running: "●", skipped: "–", cancelled: "–", pending: "○" };

// Live view of one job: step progress, the log as it is written, and Cancel.
export default function RunStatus() {
  const { id } = useParams();
  const { user } = useSession();
  const [error, setError] = useState(null);
  const run = useLoad(`/api/runs/${encodeURIComponent(id)}`, { every: 2000 });
  const r = run.data;
  if (run.error && !r) return <ErrorNote error={run.error} />;
  if (!r) return <Loading />;
  const active = ["queued", "running"].includes(r.status);
  const pr = r.progress || { steps: [], done: 0, total: 0 };
  const cancel = () => {
    if (!window.confirm("Cancel this run? Model servers it started will be stopped.")) return;
    api.post(`/api/runs/${encodeURIComponent(id)}/cancel`).then(run.reload).catch(setError);
  };
  const isSetup = r.kind === "setup";

  return (
    <>
      <h1>
        {isSetup ? r.note || r.name : `Run ${r.id}`} <Status value={r.status} />
      </h1>
      <p className="muted">
        {isSetup ? "Setup step" : `${r.name} · ${r.mode} · engine ${r.engine} · machine ${r.machine || "by hostname"}`} · started by {startedBy(r)} ·{" "}
        {r.started || r.created}
        {r.ended ? ` → ${r.ended}` : ""}
      </p>
      <ErrorNote error={error} />
      {r.status === "queued" && (
        <Notice tone="info">
          Waiting in the queue{r.waiting_for?.length ? ` for GPU ${r.waiting_for.join(", ")} (another job is using it)` : ""}.
        </Notice>
      )}
      {r.cancelling && <Notice tone="warn">Cancelling: stopping the benchmark and its model servers…</Notice>}
      {r.status === "partial" && <Notice tone="warn">Some benchmarks failed or were skipped; the report covers the rest. The log below says why.</Notice>}

      <div className="row">
        {active && user.can_run && (
          <button className="danger" onClick={cancel} disabled={r.cancelling}>
            Cancel run
          </button>
        )}
        {!isSetup && r.summary && (
          <>
            <Link className="button primary" to={`/results/${r.id}`}>
              Results
            </Link>
            <Link className="button" to={`/detail/${r.id}`}>
              Detailed results
            </Link>
          </>
        )}
        {isSetup && !active && (
          <Link className="button" to="/machine">
            Back to the Machine page
          </Link>
        )}
      </div>

      {pr.total > 0 && (
        <Card title={`Progress: ${pr.done} of ${pr.total} steps`}>
          <div className="bar">
            <div style={{ width: `${(100 * pr.done) / pr.total}%` }} />
          </div>
          <ol className="steps">
            {pr.steps.map((s) => (
              <li key={s.key} className={s.state}>
                <span className="mark">{MARK[s.state] || "○"}</span> {s.label}
                {s.error && <span className="bad-text"> · {s.error}</span>}
                {s.state === "running" && s.started && <span className="muted"> · since {s.started.slice(11)}</span>}
              </li>
            ))}
          </ol>
        </Card>
      )}

      <Card title="Log">
        <LogView runId={r.id} live={active} />
      </Card>
    </>
  );
}
