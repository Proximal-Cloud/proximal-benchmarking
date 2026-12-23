import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api.js";
import { useSession } from "../App.jsx";
import { Badge, Card, ErrorNote, Field, Loading, Notice, Status, minutes, useLoad, usd } from "../ui.jsx";
import { activeRuns, startConfirmText, startedBy } from "../runs.js";

const LEVEL_HINT = { socratic: "students at once", chatbot_sharegpt: "requests at once", tts: "streams", ocr: "model copies" };

function emptyPlan(meta) {
  return {
    name: "my-plan",
    machine: meta.this_machine || "",
    mode: "quick",
    engine: "vllm",
    repeats: 1,
    profile: "socratic",
    compaction: true,
    judge: false,
    cells: {},
    serving: { ...meta.serving },
    levels: {},
    gpus: {},
    note: "",
  };
}

// Run page: tick workload x model cells, choose quick or full, start. The app runs on one server.
export default function RunPage() {
  const { user } = useSession();
  const nav = useNavigate();
  const meta = useLoad("/api/meta");
  const mach = useLoad("/api/machine");
  const active = useLoad("/api/runs", { every: 4000 });
  const [plan, setPlan] = useState(null);
  const [check, setCheck] = useState({});
  const [error, setError] = useState(null);
  const [saved, setSaved] = useState(null);
  const [busy, setBusy] = useState(false);
  const [cancelError, setCancelError] = useState(null);

  const m = meta.data;
  useEffect(() => {
    if (m && !plan) setPlan(emptyPlan(m));
  }, [m, plan]);
  const havePlan = !!plan;
  const noGpuHere = mach.data ? mach.data.gpu_count === 0 : null;
  useEffect(() => {
    // No GPU here (a laptop, say): only the demo engine can run, so start from it.
    if (havePlan && noGpuHere) setPlan((p) => ({ ...p, engine: "demo" }));
  }, [havePlan, noGpuHere]);

  // Validate + estimate on every change (debounced).
  const planKey = JSON.stringify(plan);
  useEffect(() => {
    if (!plan) return;
    if (!Object.keys(plan.cells).length) return setCheck({});
    const t = setTimeout(() => {
      api
        .post("/api/plans/check", { plan })
        .then((r) => setCheck({ ok: r }))
        .catch((e) => setCheck({ error: e.message }));
    }, 250);
    return () => clearTimeout(t);
  }, [planKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const reg = m?.registry;
  const workloads = useMemo(() => (reg ? Object.entries(reg.workloads) : []), [reg]);
  const models = useMemo(() => (reg ? Object.entries(reg.models) : []), [reg]);

  if (meta.error) return <ErrorNote error={meta.error} />;
  if (!m || !plan) return <Loading />;

  const up = (patch) => setPlan((p) => ({ ...p, ...patch }));
  const toggle = (w, model) =>
    setPlan((p) => {
      const cur = p.cells[w] || [];
      const next = cur.includes(model) ? cur.filter((x) => x !== model) : [...cur, model];
      const cells = { ...p.cells, [w]: next };
      if (!next.length) delete cells[w];
      return { ...p, cells };
    });
  const tickAll = () => {
    const cells = {};
    for (const [w, wd] of workloads) {
      if (wd.planned) continue;
      const ms = models.filter(([, md]) => md.workloads.includes(w)).map(([k]) => k);
      if (ms.length) cells[w] = ms;
    }
    up({ cells });
  };
  const loadSaved = (file) => {
    const s = m.plans.find((x) => x.file === file);
    if (s?.plan) setPlan({ ...emptyPlan(m), ...s.plan, machine: m.this_machine || "" });
  };
  const start = async () => {
    // Someone else's run, or the nightly one, may be active: ask before adding to the queue.
    const warning = startConfirmText(activeRuns(active.data?.runs));
    if (warning && !window.confirm(warning)) return;
    setBusy(true);
    setError(null);
    try {
      const r = await api.post("/api/runs", { plan });
      nav(`/runs/${r.id}`);
    } catch (e) {
      setError(e);
      setBusy(false);
    }
  };
  const cancel = (r) => {
    if (!window.confirm(`Cancel run ${r.id}? Model servers it started will be stopped.`)) return;
    setCancelError(null);
    api.post(`/api/runs/${encodeURIComponent(r.id)}/cancel`).then(active.reload).catch(setCancelError);
  };
  const save = async () => {
    setError(null);
    try {
      const r = await api.post("/api/plans", { plan });
      setSaved(r.file);
      meta.reload();
    } catch (e) {
      setError(e);
    }
  };

  const machine = m.machines[plan.machine];
  const demo = plan.engine === "demo";
  const usedWorkloads = Object.keys(plan.cells).filter((w) => LEVEL_HINT[w]);
  const queue = activeRuns(active.data?.runs);
  const noGpu = mach.data && mach.data.gpu_count === 0;

  return (
    <>
      <h1>Run a benchmark</h1>
      {!user.can_run && <Notice tone="warn">Your account can view results but can't start runs. Ask an admin for the permission.</Notice>}
      {noGpu && !demo && <Notice tone="warn">No NVIDIA GPU is visible on this machine, so only the demo engine can run here.</Notice>}
      {mach.data && !mach.data.ready && !demo && (
        <Notice tone="info">
          Some first-run steps aren't done on this machine. <Link to="/machine">Open the Machine page</Link> to finish them.
        </Notice>
      )}

      {queue.length > 0 && (
        <Card title="Active runs on this server">
          <p className="muted small">
            Started from here, from the command line or by the nightly schedule. A new run waits in the queue until the GPUs it needs are free.
          </p>
          <table className="active-runs">
            <tbody>
              {queue.map((r) => (
                <tr key={r.id}>
                  <td><Link to={`/runs/${r.id}`}>{r.id}</Link> {r.source === "nightly" && <Badge title="Started by scripts/nightly.sh">nightly</Badge>}</td>
                  <td><Status value={r.status} /></td>
                  <td>{r.name} · {r.mode}</td>
                  <td className="muted">{r.progress ? `${r.progress.done}/${r.progress.total} · ${r.progress.current || ""}` : r.status === "queued" ? "waiting for a free GPU" : ""}</td>
                  <td className="muted">{startedBy(r)}</td>
                  <td className="right">
                    {user.can_run && (
                      <button className="danger" type="button" onClick={() => cancel(r)} disabled={r.cancelling}>
                        {r.cancelling ? "Cancelling…" : "Cancel"}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <ErrorNote error={cancelError} />
        </Card>
      )}

      <Card
        title="1. Server and mode"
        actions={
          <select value="" onChange={(e) => loadSaved(e.target.value)} title="Load a saved run plan">
            <option value="">Load a saved plan…</option>
            {m.plans.filter((p) => p.plan).map((p) => (
              <option key={p.file} value={p.file}>
                {p.file}
              </option>
            ))}
          </select>
        }
      >
        <div className="grid4">
          <Field label="Server" hint={machine ? <>Runs here only. Price: {usd(machine.usd_per_gpu_hour)} per GPU-hour (<Link to="/machine">change</Link>)</> : <>No price for this server yet: <Link to="/machine">add one</Link>.</>}>
            <div className="readonly">{machine ? `${plan.machine} · ${machine.label}` : plan.machine || "not named"}</div>
          </Field>
          <Field label="Mode" hint={plan.mode === "quick" ? "Short load levels, to catch problems." : "All load levels; the numbers to report."}>
            <div className="seg">
              {["quick", "full"].map((x) => (
                <button key={x} className={plan.mode === x ? "on" : ""} onClick={() => up({ mode: x })} type="button">
                  {x}
                </button>
              ))}
            </div>
          </Field>
          <Field label="Repeats" hint={plan.repeats > 1 ? "Reports the middle result." : "3 = the Master Plan's rule for numbers you report."}>
            <select value={plan.repeats} onChange={(e) => up({ repeats: Number(e.target.value) })}>
              <option value={1}>1</option>
              <option value={3}>3 (report the middle one)</option>
            </select>
          </Field>
          <Field label="Engine" hint={demo ? "Mock server + stored results. Not real measurements." : "SGLang isn't wired in yet."}>
            <select value={plan.engine} onChange={(e) => up({ engine: e.target.value })}>
              <option value="vllm">vLLM</option>
              <option value="sglang" disabled>
                SGLang (not yet)
              </option>
              <option value="demo">Demo (no GPU)</option>
            </select>
          </Field>
        </div>
        {mach.data && (
          <p className="muted small">
            This machine: {mach.data.host} · {mach.data.gpu_count ? mach.data.gpus.map((g) => `GPU ${g.index} ${g.name} ${Math.round(g.memory_gb)} GB`).join(", ") : "no GPU"} ·{" "}
            {mach.data.tier_label}
          </p>
        )}
      </Card>

      <Card title="2. What to run" actions={<><button onClick={tickAll} type="button">Tick everything</button><button onClick={() => up({ cells: {} })} type="button">Clear</button></>}>
        <div className="scroll-x">
          <table className="grid-table">
            <thead>
              <tr>
                <th>Workload</th>
                {models.map(([k, md]) => (
                  <th key={k} title={`${md.repo || ""} · ${md.engine} · ${md.gpus} GPU`}>
                    {md.name}
                    {!demo && !md.downloaded && <div><Badge tone="warn" title="Weights aren't downloaded on this machine">not downloaded</Badge></div>}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {workloads.map(([w, wd]) => (
                <tr key={w} className={wd.planned ? "planned" : ""}>
                  <td>
                    {wd.label} {wd.planned && <Badge>planned</Badge>}
                  </td>
                  {models.map(([k, md]) => {
                    const can = !wd.planned && md.workloads.includes(w);
                    return (
                      <td key={k} className="cell">
                        {can ? (
                          <input type="checkbox" checked={(plan.cells[w] || []).includes(k)} onChange={() => toggle(w, k)} aria-label={`${wd.label} on ${md.name}`} />
                        ) : (
                          <span className="muted" title={wd.planned ? "No benchmark for this workload yet" : `${md.name} can't serve this workload`}>
                            ·
                          </span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="3. Serving options and load levels">
        <div className="grid4">
          <Field label="Tutor session shape" hint={profileHint(reg.profiles[plan.profile])}>
            <select value={plan.profile} onChange={(e) => up({ profile: e.target.value })}>
              {Object.keys(reg.profiles).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </Field>
          <Field label="History compaction" hint={plan.compaction ? "Summarise a session's history before it outgrows the context." : "Keep the whole session; the context must hold it."}>
            <select value={plan.compaction ? "on" : "off"} onChange={(e) => up({ compaction: e.target.value === "on" })}>
              <option value="on">on</option>
              <option value="off">off</option>
            </select>
          </Field>
          <Field label="Judge the tutor's replies" hint={plan.judge ? "After the tutor benchmark, a judge model scores the test conversations (config/judge.yaml). Needs JUDGE_BASE_URL and JUDGE_MODEL on the server." : "No quality score for the tutor in this run."}>
            <select value={plan.judge ? "on" : "off"} onChange={(e) => up({ judge: e.target.value === "on" })}>
              <option value="off">off</option>
              <option value="on">on</option>
            </select>
          </Field>
          <Field label="Max context (tokens)" hint="vLLM --max-model-len; longer leaves less KV cache.">
            <input type="number" min={4096} max={262144} step={1024} value={plan.serving.max_model_len} onChange={(e) => up({ serving: { ...plan.serving, max_model_len: Number(e.target.value) } })} disabled={demo} />
          </Field>
          <Field label="Prefix (KV) cache" hint="Off = the cache-off baseline run.">
            <select value={plan.serving.prefix_cache ? "on" : "off"} onChange={(e) => up({ serving: { ...plan.serving, prefix_cache: e.target.value === "on" } })} disabled={demo}>
              <option value="on">on</option>
              <option value="off">off</option>
            </select>
          </Field>
          <Field label="KV cache type" hint="FP8 halves its size; check quality.">
            <select value={plan.serving.kv_fp8 ? "fp8" : "auto"} onChange={(e) => up({ serving: { ...plan.serving, kv_fp8: e.target.value === "fp8" } })} disabled={demo}>
              <option value="auto">default</option>
              <option value="fp8">FP8</option>
            </select>
          </Field>
          <Field label="Batch size (max sequences)" hint="vLLM --max-num-seqs">
            <input type="number" min={1} max={2048} value={plan.serving.max_seqs} onChange={(e) => up({ serving: { ...plan.serving, max_seqs: Number(e.target.value) } })} disabled={demo} />
          </Field>
        </div>
        <p className="muted small">Quantization is fixed by the weights each model entry points to (e.g. Gemma 4 31B is the 4-bit QAT build); pick another build by adding a model.</p>
        {usedWorkloads.length > 0 && (
          <div className="grid4">
            {usedWorkloads.map((w) => (
              <Field key={w} label={`${reg.workloads[w].label}: load levels`} hint={`${LEVEL_HINT[w]}; blank = ${m.levels[plan.mode][w].join(", ")}`}>
                <input
                  placeholder={m.levels[plan.mode][w].join(", ")}
                  value={Array.isArray(plan.levels[w]) ? plan.levels[w].join(", ") : (plan.levels[w] ?? "")}
                  onChange={(e) => {
                    // Keep the text as typed ("2," on the way to "2, 8"); the plan check turns it into numbers.
                    const levels = { ...plan.levels, [w]: e.target.value };
                    if (!e.target.value.trim()) delete levels[w];
                    up({ levels });
                  }}
                />
              </Field>
            ))}
          </div>
        )}
      </Card>

      <Card title="4. Start">
        <div className="grid4">
          <Field label="Plan name">
            <input value={plan.name} onChange={(e) => up({ name: e.target.value })} />
          </Field>
          <Field label="Note (what changed?)" hint="Shown in run history.">
            <input value={plan.note} onChange={(e) => up({ note: e.target.value })} placeholder="e.g. KV cache FP8 on" />
          </Field>
        </div>
        <div className="row">
          <div className="estimate">
            {check.ok ? (
              <>
                <strong>{minutes(check.ok.minutes)}</strong>
                <span className="muted"> estimated · {check.ok.gpus.length ? `locks GPU ${check.ok.gpus.join(", ")}` : "no GPU needed"}</span>
              </>
            ) : check.error ? (
              <span className="bad-text">{check.error}</span>
            ) : (
              <span className="muted">Tick at least one cell.</span>
            )}
          </div>
          <span className="spacer" />
          {saved && <span className="muted small">saved as plans/{saved}.yaml</span>}
          <button onClick={save} disabled={!check.ok || !user.can_run} type="button" title="Save as a file, so the same run can be repeated from here or the command line">
            Save plan
          </button>
          <button className="primary" onClick={start} disabled={!check.ok || busy || !user.can_run} type="button">
            Start run
          </button>
        </div>
        <ErrorNote error={error} />
      </Card>

    </>
  );
}

function profileHint(p) {
  if (!p) return null;
  const k = (x) => (x >= 1000 ? `${Math.round(x / 1000)}k` : x);
  return `${k(p.system_prompt_tokens)} shared + ${k(p.turn_new_input_tokens)} new in, ${k(p.turn_output_tokens)} out${p.think_time_s ? `, ${p.think_time_s}s pause` : ""}`;
}
