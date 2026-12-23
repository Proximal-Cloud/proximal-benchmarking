import { Link, useSearchParams } from "react-router-dom";
import {
  useLoad,
  Loading,
  ErrorNote,
  dateTime,
  machine,
  runName,
  usd,
  duration,
  Status,
  Icon,
} from "../ui.jsx";
import { domains } from "../cost.js";

const page = (cursor) => "/results" + (cursor ? "?cursor=" + encodeURIComponent(cursor) : "");

function Pager({ data }) {
  return (
    <div className="pager" role="navigation" aria-label="Run history pages">
      {data.newer ? (
        <Link to={page(data.newer)}>
          <Icon name="left" />
          Newer
        </Link>
      ) : (
        <button disabled>
          <Icon name="left" />
          Newer
        </button>
      )}
      <span>
        {1 + data.offset / 10} of {Math.ceil(data.count / 10)}
      </span>
      {data.older ? (
        <Link to={page(data.older)}>
          Older
          <Icon name="right" />
        </Link>
      ) : (
        <button disabled>
          Older
          <Icon name="right" />
        </button>
      )}
    </div>
  );
}

function RunList({ data, cursor }) {
  const historical = data.rows.every((r) => r.origin === "legacy");
  return (
    <>
      <div className="subline">
        <span aria-live="polite">
          <strong>
            {data.offset + 1}–{data.offset + data.rows.length}
          </strong>{" "}
          of {data.count.toLocaleString("en-US")} runs
          {historical ? " · Historical records on this page" : " · Newest first"}
        </span>
        {data.published && <span>Updated {dateTime(data.published)} IST</span>}
      </div>
      <div className="sheet">
        <table className="history" aria-label="Run results, newest first">
          <thead>
            <tr>
              <th>Run</th>
              <th>Started (IST)</th>
              <th>Machine</th>
              <th>Domains</th>
              <th className="amount">GPU time</th>
              <th className="amount">Total cost</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {data.rows.map((r) => (
              <tr key={r.id}>
                <td className="identifier">
                  <Link className="run" state={{ back: page(cursor) }} to={"/results/" + r.id}>
                    {runName(r)}
                  </Link>
                  {!historical && r.origin !== "native" && (
                    <small>{r.origin === "demo" ? "Demo" : "Historical"}</small>
                  )}
                </td>
                <td className="started">
                  {dateTime(r.started)}
                  {r.started?.includes("T") && <span className="compact"> IST</span>}
                </td>
                <td className="machine">{machine(r.machine)}</td>
                <td className="domains">
                  {r.requested.length === 5 ? "All 5" : r.requested.map((d) => domains[d]).join(", ") || "–"}
                </td>
                <td className="amount elapsed">
                  <span className="compact">GPU time </span>
                  {duration(r.gpu_seconds)}
                </td>
                <td className="amount cost">
                  <span className="compact">Cost </span>
                  {usd(r.cost, 4)}
                </td>
                <td className="status">
                  <Status value={r.status} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="table-footer">
          <span>A dash means data is missing. Open a run to estimate costs.</span>
          {data.count > 10 && <Pager data={data} />}
        </div>
      </div>
    </>
  );
}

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
        <RunList data={data} cursor={cursor} />
      )}
    </>
  );
}
