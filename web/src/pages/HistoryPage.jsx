import { Link, useSearchParams } from "react-router-dom";
import { useLoad, Loading, ErrorNote, dateTime, machine, runName, usd } from "../ui.jsx";
import { domains } from "../cost.js";

const page = (cursor) => "/results" + (cursor ? "?cursor=" + encodeURIComponent(cursor) : "");
export default function HistoryPage() {
  const [params] = useSearchParams();
  const cursor = params.get("cursor");
  const { data, error, reload, loading } = useLoad(
    "/api/v1/runs" + (cursor ? "?cursor=" + encodeURIComponent(cursor) : ""),
  );
  return (
    <>
      <div className="title">
        <h1>Run results</h1>
        <button onClick={reload} disabled={loading}>
          Refresh
        </button>
      </div>
      {error ? (
        <ErrorNote error={error} reload={reload} />
      ) : !data ? (
        <Loading />
      ) : !data.count ? (
        <p>No runs published yet.</p>
      ) : (
        <>
          <div className="subline">
            <span>
              Showing {data.offset + 1}–{data.offset + data.rows.length} of {data.count} runs, newest first
            </span>
            <span>Updated {dateTime(data.published)} IST</span>
          </div>
          <div className="sheet scroll" tabIndex={0}>
            <table>
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Started (IST)</th>
                  <th>Machine</th>
                  <th>Domains</th>
                  <th className="amount">Total cost</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map((r) => (
                  <tr key={r.id}>
                    <td>
                      <Link className="run" state={{ back: page(cursor) }} to={"/results/" + r.id}>
                        {runName(r)}
                      </Link>
                      {r.origin !== "native" && <small>{r.origin === "demo" ? "Demo" : "Historical"}</small>}
                    </td>
                    <td>{dateTime(r.started)}</td>
                    <td>{machine(r.machine)}</td>
                    <td>
                      {r.requested.length === 5
                        ? "All 5"
                        : r.requested.map((d) => domains[d]).join(", ") || "–"}
                    </td>
                    <td className="amount">{usd(r.cost, 4)}</td>
                    <td>
                      <span className={"badge " + r.status}>{r.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="subline">
            <span>Totals use the recorded GPU price. Open a run to try another price.</span>
            <div className="pager">
              {data.newer && <Link to={page(data.newer)}>← Newer</Link>}
              {data.older && <Link to={page(data.older)}>Older →</Link>}
            </div>
          </div>
        </>
      )}
    </>
  );
}
