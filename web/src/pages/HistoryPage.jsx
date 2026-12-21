import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api.js";
import { useSession } from "../App.jsx";
import { Badge, Card, ErrorNote, Loading, Notice, RunFlags, Status, signedPct, useLoad, usd } from "../ui.jsx";
import { isActive } from "../runs.js";

// Run history: every past run, its $/student-month against the baseline, and "pick two to compare".
export default function HistoryPage() {
  const { user } = useSession();
  const nav = useNavigate();
  const runs = useLoad("/api/runs", { every: 5000 });
  const [picked, setPicked] = useState([]);
  const [error, setError] = useState(null);
  if (runs.error && !runs.data) return <ErrorNote error={runs.error} />;
  if (!runs.data) return <Loading />;
  const list = runs.data.runs;

  const pick = (id) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-2)));
  const compare = () => {
    // Older run first, so the compare page reads before -> after.
    const [a, b] = [...picked].sort((x, y) => list.findIndex((r) => r.id === y) - list.findIndex((r) => r.id === x));
    nav(`/compare/${a}/${b}`);
  };
  const patch = (id, body) => api.patch(`/api/runs/${encodeURIComponent(id)}`, body).then(runs.reload).catch(setError);
  const cancel = (r) => {
    if (!window.confirm(`Cancel run ${r.id}? Model servers it started will be stopped.`)) return;
    api.post(`/api/runs/${encodeURIComponent(r.id)}/cancel`).then(runs.reload).catch(setError);
  };
  const editNote = (r) => {
    const note = window.prompt("Note for this run (what changed?)", r.note || "");
    if (note !== null) patch(r.id, { note });
  };

  return (
    <>
      <div className="row">
        <h1>Run history</h1>
        <span className="spacer" />
        <span className="muted" role="status">{picked.length === 2 ? "2 runs selected" : picked.length ? "Select one more run" : "Select two runs to compare"}</span>
        <button className="primary" disabled={picked.length !== 2} onClick={compare}>
          Compare
        </button>
      </div>
      <ErrorNote error={error} />
      {!list.length && <Notice>No runs yet. <Link to="/">Start one</Link>. Runs made with scripts/run_all.sh show up here too.</Notice>}
      {list.length > 0 && (
        <Card>
          <div className="scroll-x">
            <table className="history">
              <thead>
                <tr>
                  <th></th><th>Run</th><th>Status</th><th>When</th><th>Plan</th><th>Models</th><th>Machine</th><th>Tier</th>
                  <th className="right">$ / student-month</th><th className="right">vs baseline</th><th>Note</th><th></th>
                </tr>
              </thead>
              <tbody>
                {list.map((r) => {
                  const s = r.summary;
                  return (
                    <tr key={r.id} className={picked.includes(r.id) ? "selected" : ""}>
                      <td><input type="checkbox" disabled={!s} checked={picked.includes(r.id)} onChange={() => pick(r.id)} aria-label={`Pick ${r.id} to compare`} /></td>
                      <td className="nowrap">
                        <Link to={s ? `/results/${r.id}` : `/runs/${r.id}`}>{r.id}</Link>{" "}
                        {r.is_baseline && <Badge tone="info" title={`Baseline for ${r.baseline_group?.label}`}>baseline</Badge>} {r.source === "cli" && <Badge title="Made on the command line">CLI</Badge>} {r.source === "nightly" && <Badge title="Started by scripts/nightly.sh">nightly</Badge>}
                      </td>
                      <td><Status value={r.status} /> <RunFlags summary={s} /></td>
                      <td className="muted nowrap">{r.created.slice(0, 16)}</td>
                      <td>{r.name}{r.mode ? ` · ${r.mode}` : ""}{r.plan?.repeats > 1 ? ` · ×${r.plan.repeats}` : ""}{r.plan?.compaction === false ? " · no compaction" : ""}</td>
                      <td>{r.baseline_group?.models.join(", ") || "–"}</td>
                      <td>{r.machine || "–"}{s && <span className="muted"> · {usd(s.usd_per_gpu_hour)}/GPU-h</span>}</td>
                      <td>{r.tier ?? "–"}</td>
                      <td className="right">{s ? usd(s.total_usd_month_at_util) : r.status === "running" && r.progress ? <span className="muted">{r.progress.done}/{r.progress.total}</span> : "–"}</td>
                      <td className={`right ${r.vs_baseline?.cheaper === true ? "good-text" : r.vs_baseline?.cheaper === false ? "bad-text" : ""}`}>
                        {r.vs_baseline?.delta != null ? (
                          <Link to={`/compare/${r.vs_baseline.baseline}/${r.id}`}>{signedPct(r.vs_baseline.delta)}</Link>
                        ) : r.vs_baseline?.note ? (
                          <Link to={`/compare/${r.vs_baseline.baseline}/${r.id}`} title={r.vs_baseline.note}>not comparable</Link>
                        ) : "–"}
                      </td>
                      <td className="note">{r.note} {user.can_run && <button className="link" onClick={() => editNote(r)}>edit</button>}</td>
                      <td className="nowrap">
                        {user.can_run && isActive(r) && (
                          <button className="link" onClick={() => cancel(r)} disabled={r.cancelling}>
                            {r.cancelling ? "cancelling…" : "cancel"}
                          </button>
                        )}
                        {user.can_run && s && (
                          <button className="link" onClick={() => patch(r.id, { is_baseline: !r.is_baseline })} title={`One baseline per model per machine (${r.baseline_group?.label}); every later saving is measured against it`}>
                            {r.is_baseline ? "unset baseline" : "set as baseline"}
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="muted small">
            "vs baseline" is the change in $ per student-month against the baseline run for the same model(s) on the same machine: the savings ledger for shipped changes.
            Runs whose totals leave out different workloads are not compared, and changes under 1% are not coloured, as on the Compare page.
          </p>
        </Card>
      )}
    </>
  );
}
