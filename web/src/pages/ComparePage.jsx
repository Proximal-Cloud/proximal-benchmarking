import { Link, useParams } from "react-router-dom";
import { Badge, Card, ErrorNote, Loading, Notice, Stat, num, pct, signedPct, useLoad, usd } from "../ui.jsx";

const show = (r, v) => (v == null ? "–" : r.fmt === "usd" ? usd(v, v < 1 ? 4 : 2) : r.fmt === "pct" ? pct(v) : `${num(v, 2)}${r.unit ? ` ${r.unit}` : ""}`);

// Two runs side by side with the change in cost, speed and quality: how a Token Factory change is judged.
export default function ComparePage() {
  const { a, b } = useParams();
  const c = useLoad(`/api/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
  if (c.error) return <ErrorNote error={c.error} />;
  if (!c.data) return <Loading />;
  if (c.data.error) return <Notice tone="warn">{c.data.error}</Notice>;
  const { rows, setup, warnings, runs } = c.data;
  const cost = rows[0];
  const groups = ["Cost", "Speed", "Quality"];
  const belowB = c.data.b.below_floor.length > 0;
  // cost.better follows the table's 1% rule: a smaller change gets no verdict here either.
  const verdict = belowB ? "below the quality floor" : cost.delta == null ? "no cost to compare" : cost.better === "b" ? "cheaper" : cost.better === "a" ? "more expensive" : "about the same cost (under 1% apart)";

  return (
    <>
      <div className="row">
        <h1>Compare runs</h1>
        <span className="spacer" />
        <Link className="button" to={`/compare/${b}/${a}`}>Swap A and B</Link>
      </div>
      <p className="muted">Cost per student-month{cost.delta != null && <> at {usd(c.data.a.usd_per_gpu_hour)} per GPU-hour and {pct(c.data.a.utilization, 0)} utilization</>}.</p>
      {(c.data.a.missing.length > 0 || c.data.b.missing.length > 0) && (
        <Notice tone="warn">Partial costs. A excludes {c.data.a.missing.join(", ") || "nothing"}. B excludes {c.data.b.missing.join(", ") || "nothing"}.</Notice>
      )}
      <div className="stats comparison">
        <Stat label="A (before)" value={usd(cost.a)} sub={<><Link to={`/results/${a}`}>{a}</Link> · {runs.a.name}{runs.a.is_baseline ? " · baseline" : ""}{runs.a.note ? ` · ${runs.a.note}` : ""}</>} />
        <Stat label="B (after)" value={usd(cost.b)} sub={<><Link to={`/results/${b}`}>{b}</Link> · {runs.b.name}{runs.b.is_baseline ? " · baseline" : ""}{runs.b.note ? ` · ${runs.b.note}` : ""}</>} />
        <Stat label="Change from A to B" value={signedPct(cost.delta)} sub={cost.delta == null ? "Comparison unavailable" : `B is ${verdict}`} tone={belowB ? "bad" : cost.better === "b" ? "ok" : cost.better === "a" ? "bad" : ""} />
      </div>
      {warnings.map((w, i) => <Notice key={i} tone="warn">{w}</Notice>)}
      <p className="muted small">Differences under 1% have no winner. Repeat each run three times to check small changes.</p>

      {groups.map((g) => {
        const rs = rows.filter((r) => r.group === g && (r.a != null || r.b != null));
        return (
          <Card key={g} title={g} className="comparison-table">
            {!rs.length ? (
              <p className="muted">{g === "Quality" ? "Neither run has a quality score." : "Nothing to compare."}</p>
            ) : (
              <table className="numeric">
                <thead><tr><th>Metric</th><th>A</th><th>B</th><th>Change</th><th></th></tr></thead>
                <tbody>
                  {rs.map((r, i) => (
                    <tr key={i}>
                      <td>{r.metric}</td>
                      <td>{show(r, r.a)}{r.below_floor?.a && <Badge tone="bad">below floor</Badge>}</td>
                      <td>{show(r, r.b)}{r.below_floor?.b && <Badge tone="bad">below floor</Badge>}</td>
                      <td className={r.better === "b" ? "good-text" : r.better === "a" ? "bad-text" : ""}>{signedPct(r.delta)}</td>
                      <td className="left">{r.better && <Badge tone={r.better === "b" ? "ok" : "bad"}>{r.better === "b" ? "better" : "worse"}</Badge>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </Card>
        );
      })}

      <Card title="Setup differences">
        <table>
          <thead><tr><th>Setting</th><th>A</th><th>B</th></tr></thead>
          <tbody>
            {setup.map((x) => (
              <tr key={x.key} className={x.changed ? "changed" : ""}>
                <td>{x.key} {x.changed && <Badge tone="info">changed</Badge>}</td>
                <td>{String(x.a ?? "–")}</td>
                <td>{String(x.b ?? "–")}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {!setup.length && <p className="muted">Neither run recorded its setup (both were made with scripts/run_all.sh).</p>}
      </Card>
    </>
  );
}
