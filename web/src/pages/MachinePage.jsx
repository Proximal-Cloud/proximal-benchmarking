import { usd } from "../ui.jsx";
export default function MachinePage() {
  return (
    <>
      <h1>Machines</h1>
      <p>
        Read from <a href={__REFERENCE__.spec}>config/spec.yaml</a>.
      </p>
      <div className="sheet scroll" tabIndex={0}>
        <table>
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
                <td>{m.gpu_count ?? "Not set"}</td>
                <td>{m.gpu_type || "Not set"}</td>
                <td>{m.memory_gb ? m.memory_gb + " GB" : "Not set"}</td>
                <td className="wrap">{m.host || "Not set"}</td>
                <td>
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
