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

// Text for the confirmation shown before starting a run while others are active; null when none are.
export function startConfirmText(active) {
  if (!active?.length) return null;
  const head = active.length === 1 ? "A run is already active on this server:" : `${active.length} runs are already active on this server:`;
  const lines = active.map((r) => `  ${r.id} (${r.status}, started by ${startedBy(r)})`);
  return `${head}\n${lines.join("\n")}\n\nA new run waits in the queue until the GPUs it needs are free. Start it anyway?`;
}
