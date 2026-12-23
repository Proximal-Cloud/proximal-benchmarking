import { usd } from "../ui.jsx";
export default function MachinePage() {
  return (
    <>
      <h1>Machines</h1>
      <p>
        Read from <a href={__REFERENCE__.spec}>config/spec.yaml</a>.
      </p>
      <div className="sheet">
        <table className="machines" aria-label="Configured machines">
          <thead>
            <tr>
              {["Machine", "GPUs", "GPU type", "Memory per GPU", "Host", "$ per GPU-hour"].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {__REFERENCE__.machines.map((m) => (
              <tr key={m.id}>
                <td>
                  <strong>{m.name}</strong>
                  <small>{m.id}</small>
                </td>
                <td data-label="GPUs">{m.gpu_count ?? "Not set"}</td>
                <td data-label="GPU type">{m.gpu_type || "Not set"}</td>
                <td data-label="Memory per GPU">{m.memory_gb ? m.memory_gb + " GB" : "Not set"}</td>
                <td data-label="Host" className="wrap">
                  {m.host || "Not set"}
                </td>
                <td data-label="$ per GPU-hour" className="amount">
                  <strong>{m.price == null ? "Not set" : usd(m.price)}</strong>
                  {m.placeholder && <small>Placeholder</small>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
