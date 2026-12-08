import { useState } from "react";
import { api } from "../api.js";
import { Badge, Card, ErrorNote, Field, Loading, Notice, useLoad, usd } from "../ui.jsx";

// Machine: the machine check (GPUs, driver, disk, tier), the first-run steps, and $/GPU-hour per machine.
export default function MachinePage() {
  const mach = useLoad("/api/machine?fresh=true");
  const meta = useLoad("/api/meta");
  const [error, setError] = useState(null);
  const [form, setForm] = useState({ key: "", label: "", usd_per_gpu_hour: "" });

  if (mach.error || meta.error) return <ErrorNote error={mach.error || meta.error} />;
  if (!mach.data || !meta.data) return <Loading what="Checking the machine" />;
  const m = mach.data;
  const machines = meta.data.machines;

  const saveMachine = (e) => {
    e.preventDefault();
    setError(null);
    api
      .put(`/api/machines/${encodeURIComponent(form.key)}`, form)
      .then(() => { setForm({ key: "", label: "", usd_per_gpu_hour: "" }); meta.reload(); })
      .catch(setError);
  };
  const removeMachine = (k) => api.del(`/api/machines/${encodeURIComponent(k)}`).then(meta.reload).catch(setError);

  return (
    <>
      <div className="row">
        <h1>Machine</h1>
        <span className="spacer" />
        <button onClick={mach.reload}>Check again</button>
      </div>
      <ErrorNote error={error} />

      <Card title="Machine check" actions={<Badge tone={m.gpu_count ? "info" : "warn"}>{m.tier_label}</Badge>}>
        <p className="muted">{m.host} · {m.os} · {m.platform} · {m.disk_free_gb.toLocaleString()} GB free at {m.disk_path}{!m.data_root_exists && ` (DATA_ROOT ${m.data_root} doesn't exist yet)`}</p>
        {m.gpu_count === 0 ? (
          <Notice tone="warn">No NVIDIA or Intel GPU is visible. Real benchmarks can't run here.</Notice>
        ) : (
          <table>
            <thead><tr><th>GPU</th><th>Model</th><th>Memory</th><th>Driver</th><th>Compute capability</th><th>Tier</th></tr></thead>
            <tbody>
              {m.gpus.map((g) => (
                <tr key={g.index}>
                  <td>{g.index}</td><td>{g.name}</td><td>{g.memory_gb == null ? "–" : `${g.memory_used_gb ?? "–"} / ${g.memory_gb} GB`}</td><td>{g.driver || "–"}</td>
                  <td>{g.compute_capability || "–"}</td>
                  <td title={`From the ${g.tier_source}`}>{g.tier}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <p className="muted small">
          The tier is set by what the GPU supports (its compute capability), not its name; a machine with mixed GPUs gets its lowest tier. Tier 1 = INT8, no FP8 compute; tier 2 = FP8; tier 3 = H200 / Blackwell.
        </p>
      </Card>

      <Card title="First-run steps">
        <table>
          <tbody>
            {m.steps.map((s) => (
              <tr key={s.key}>
                <td><Badge tone={s.ok ? "ok" : "warn"}>{s.ok ? "done" : "to do"}</Badge></td>
                <td>{s.label}<div className="muted small">{s.detail}</div></td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">Run the steps that are still to do on the server, as in the README (steps 4 to 8), then press Check again.</p>
        {!m.steps.find((s) => s.key === "hf").ok && (
          <Notice>
            Hugging Face login: the gated models (Gemma, Bodhan) need an account that has accepted their terms and a read token stored on this machine. Use the
            team's Proximal Hugging Face account, not a personal one. The app doesn't take the token itself; an operator stores it once with the command in the README (step 5).
          </Notice>
        )}
      </Card>

      <Card title="Machine prices ($ per GPU-hour)">
        <table>
          <thead><tr><th>Name</th><th>Label</th><th className="right">$ / GPU-hour</th><th>Set in</th><th></th></tr></thead>
          <tbody>
            {Object.entries(machines).map(([k, v]) => (
              <tr key={k}>
                <td>{k} {k === meta.data.this_machine && <Badge tone="info" title="Results from this app are priced as this machine">this server</Badge>}</td>
                <td>{v.label}</td><td className="right">{usd(v.usd_per_gpu_hour)}</td><td className="muted">{v.source}</td>
                <td className="nowrap">
                  <button className="link" onClick={() => setForm({ key: k, label: v.label, usd_per_gpu_hour: v.usd_per_gpu_hour })}>edit</button>{" "}
                  {v.source !== "spec.yaml" && <button className="link" onClick={() => removeMachine(k)}>remove</button>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <form className="grid4" onSubmit={saveMachine}>
          <Field label="Name" hint="Short, e.g. mybox"><input value={form.key} onChange={(e) => setForm({ ...form, key: e.target.value })} required /></Field>
          <Field label="Label"><input value={form.label} onChange={(e) => setForm({ ...form, label: e.target.value })} placeholder="My lab box (2x L40S)" /></Field>
          <Field label="$ per GPU-hour"><input type="number" step="0.01" min="0.01" value={form.usd_per_gpu_hour} onChange={(e) => setForm({ ...form, usd_per_gpu_hour: e.target.value })} required /></Field>
          <Field label="&nbsp;"><button className="primary">Save price</button></Field>
        </form>
        <p className="muted small">
          This app is for one server, {meta.data.this_machine || "(not named: set BENCH_MACHINE)"}. Other entries price results made on other machines.
          A price set here overrides spec.yaml; remove it to go back to spec.yaml's.
        </p>
      </Card>
    </>
  );
}
