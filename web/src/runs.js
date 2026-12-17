// Active runs: which runs count, who started them, and what to tell someone about to start another.
// A run started by scripts/nightly.sh is in the same list as the ones started from the app.

export const ACTIVE = ["queued", "running"];

export const isActive = (run) => ACTIVE.includes(run?.status);

export function activeRuns(runs) {
  return (runs || []).filter(isActive);
}

export function startedBy(run) {
  if (run?.source === "nightly") return "the nightly schedule";
  return run?.user || "the command line";
}

// What a queued run is waiting for, as the end of "Waiting in the queue…": the GPUs and the model
// servers another run holds. A model server has one name and port per model, so two runs that serve
// the same model take turns even on different GPUs.
export function waitingFor(run) {
  const parts = [];
  const gpus = run?.waiting_for || [];
  const servers = run?.waiting_for_servers || [];
  if (gpus.length) parts.push(`GPU ${gpus.join(", ")}`);
  if (servers.length) parts.push(`the ${servers.join(", ")} model server${servers.length > 1 ? "s" : ""}`);
  return parts.length ? ` for ${parts.join(" and ")} (another job is using ${gpus.length + servers.length > 1 ? "them" : "it"})` : "";
}

// Text for the confirmation shown before starting a run while others are active; null when none are.
export function startConfirmText(active) {
  if (!active?.length) return null;
  const head = active.length === 1 ? "A run is already active on this server:" : `${active.length} runs are already active on this server:`;
  const lines = active.map((r) => `  ${r.id} (${r.status}, started by ${startedBy(r)})`);
  return `${head}\n${lines.join("\n")}\n\nA new run waits in the queue until the GPUs and model servers it needs are free. Start it anyway?`;
}
