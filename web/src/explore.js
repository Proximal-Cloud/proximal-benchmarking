import { domains, unitCost } from "./cost.js";

export const metrics = {
  rate: "Throughput",
  p95: "Latency p95",
  first: "First response p95",
  tpot: "TPOT p95",
  wer: "Word error rate",
  cer: "Character error rate",
  unitCost: "Unit cost",
};

export function measurements(run) {
  const trials = [...(run.trials || [])];
  // Retain failed and unmeasured workloads so they can still be found.
  for (const domain of run.requested) if (!trials.some((t) => t.domain === domain)) trials.push({ domain });
  if (!trials.length) trials.push({});
  return trials.flatMap((trial, i) =>
    (trial.loads?.length ? trial.loads : [{}]).map((load, j) => ({
      run,
      trial,
      load,
      key: [run.id, run.digest?.slice(0, 12), i, j].join(":"),
      selected: j === trial.selected && trial.repeat === run.reported,
      unitCost: run.price_status === "recorded" ? unitCost(trial, load, run.price) : null,
    })),
  );
}

export function matches({ run, trial, load }, f, description = "") {
  for (const [key, value] of Object.entries({
    machine: run.machine,
    status: run.status,
    origin: run.origin,
    domain: trial.domain,
    model: trial.model,
    dataset: trial.dataset,
    gpus: load.gpus,
    load: load.load,
    axis: load.axis,
  }))
    if (f[key] && String(value) !== f[key]) return false;
  if (f.from || f.to) {
    if (!run.started) return false;
    const date =
      run.started.length === 10
        ? run.started
        : new Date(Date.parse(run.started) + 330 * 60000).toISOString().slice(0, 10);
    if ((f.from && date < f.from) || (f.to && date > f.to)) return false;
  }
  if (f.rate && (load.rate == null || load.rate < Number(f.rate))) return false;
  for (const key of ["p95", "wer", "cer"]) {
    if (f[key] && (load[key] == null || load[key] > Number(f[key]) / (key === "p95" ? 1 : 100))) return false;
  }
  if (f.q) {
    const text = [
      description,
      run.id,
      run.machine,
      trial.domain,
      domains[trial.domain],
      trial.model,
      trial.dataset,
      trial.mode,
      trial.model_revision,
    ]
      .join(" ")
      .toLowerCase();
    if (
      !f.q
        .toLowerCase()
        .trim()
        .split(/\s+/)
        .every((word) => text.includes(word))
    )
      return false;
  }
  return true;
}

export function representative(points) {
  return points.find((p) => p.selected) || points.find((p) => p.load.load != null) || points[0];
}

export function groupKey({ run, trial: t, load: l }) {
  if (
    run.status === "partial" ||
    run.origin === "demo" ||
    t.mode === "tts_tokens" ||
    !t.model ||
    t.model === "Unknown" ||
    !t.dataset ||
    ["Unknown", "Other"].includes(t.dataset) ||
    !l.gpus ||
    !l.axis ||
    l.axis === "unknown" ||
    l.load == null ||
    l.failed > 0 ||
    l.completed === 0 ||
    (l.issued != null && l.completed != null && l.completed < l.issued) ||
    (l.planned != null && (l.completed ?? l.issued) < l.planned)
  )
    return null;
  return JSON.stringify([
    t.domain,
    t.mode,
    t.model,
    t.model_revision,
    t.dataset,
    t.protocol,
    l.gpus,
    l.axis,
    l.load,
  ]);
}

export const valueOf = (p, key) => (key === "unitCost" ? p.unitCost : p.load[key]);
export function change(p, base, key) {
  const a = valueOf(p, key),
    b = valueOf(base, key);
  if (a == null || !(b > 0) || !groupKey(p) || groupKey(p) !== groupKey(base)) return null;
  return (a - b) / b;
}

export function leaders(points, key) {
  const groups = new Map();
  for (const p of points) {
    const k = groupKey(p);
    if (!k || valueOf(p, key) == null || p.trial.repeat !== p.run.reported) continue;
    if (!groups.has(k)) groups.set(k, new Map());
    const group = groups.get(k);
    if (!group.has(p.run.id) || p.selected) group.set(p.run.id, p);
  }
  const order = key === "rate" ? -1 : 1;
  return [...groups.values()]
    .filter((g) => g.size >= 2)
    .map((g) => {
      const ranked = [...g.values()].sort((a, b) => order * (valueOf(a, key) - valueOf(b, key)));
      return { winner: ranked[0], second: ranked[1], count: g.size, ranked };
    })
    .sort((a, b) => b.count - a.count);
}
