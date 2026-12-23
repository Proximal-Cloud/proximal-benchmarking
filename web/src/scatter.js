import { domains } from "./cost.js";
import { groupKey } from "./explore.js";

export const hardware = { cdac: "C-DAC A100", intel: "Intel B70", adani: "Adani L40S", ryzen: "Ryzen" };
const sites = Object.keys(hardware);

// Bucket dates at day precision in the same time zone as the filters.
const day = 86400000;
const reading = (point, key) => {
  const { load, run } = point;
  if (key === "hardware") return sites.indexOf(run.machine);
  if (key === "date") {
    if (!run.started) return null;
    const offset = run.started.length === 10 ? 0 : 330 * 60000;
    return Math.floor((Date.parse(run.started) + offset) / day);
  }
  const value = load[key];
  return value == null ? null : value * (key === "wer" || key === "cer" ? 100 : 1);
};

export function panelsFor(points, x, y) {
  const panels = new Map();
  for (const point of points) {
    const { domain, mode, model = "Unknown" } = point.trial;
    const axis = x === "load" ? point.load.axis : null;
    const a = reading(point, x),
      b = reading(point, y);
    if (
      !domains[domain] ||
      mode === "tts_tokens" ||
      !Number.isFinite(a) ||
      !Number.isFinite(b) ||
      axis === "unknown"
    )
      continue;
    const id = [model, domain, axis].join("/");
    if (!panels.has(id)) panels.set(id, { id, model, domain, axis, dots: [] });
    panels.get(id).dots.push({ point, x: a, y: b });
  }
  const order = Object.keys(domains);
  return [...panels.values()]
    .map((panel) => {
      panel.dots.sort((a, b) => a.x - b.x || b.y - a.y);
      return panel;
    })
    .sort(
      (a, b) =>
        Number(a.model === "Unknown") - Number(b.model === "Unknown") ||
        a.model.localeCompare(b.model) ||
        order.indexOf(a.domain) - order.indexOf(b.domain) ||
        b.dots.length - a.dots.length,
    );
}

export function scale(values, key, intervals) {
  if (key === "hardware") {
    const ticks = [...new Set(values)].sort((a, b) => a - b);
    return {
      ticks,
      position: (v) => (ticks.indexOf(v) + 0.5) / ticks.length,
      label: (v) => hardware[sites[v]],
    };
  }
  let lo = Infinity,
    hi = -Infinity;
  for (const v of values) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  const date = key === "date";
  const log = !date && key !== "load" && lo > 0 && hi / lo >= 20;
  if (hi === lo) {
    const padding = date ? 1 : Math.abs(hi) * 0.1 || 1;
    lo = Math.max(date ? -Infinity : 0, lo - padding);
    hi += padding;
  }
  const transform = log ? Math.log10 : (v) => v;
  const min = transform(lo),
    max = transform(hi);
  let start = min,
    end = max;
  const ticks = [];
  if (log) {
    const step = Math.max(1, Math.ceil((max - min) / intervals));
    const factors = step === 1 && (max - min) * 2.5 <= intervals + 1 ? [1, 2, 5] : [1];
    // Include labeled bounds, also when samples stop just short of a power of ten.
    for (let exponent = Math.floor(min); exponent <= Math.ceil(max) + step; exponent += step) {
      for (const n of factors) {
        const tick = n * 10 ** exponent;
        if (tick <= lo) ticks.length = 0;
        if (!ticks.length || ticks.at(-1) < hi) ticks.push(tick);
      }
    }
    start = transform(ticks[0]);
    end = transform(ticks.at(-1));
  } else {
    const gap = (max - min) / intervals;
    const power = 10 ** Math.floor(Math.log10(gap));
    let step = [1, 2, 2.5, 5, 10].find((n) => n * power >= gap) * power;
    if (date || key === "load") step = Math.max(1, Math.ceil(step));
    start = Math.floor(min / step) * step;
    end = Math.ceil(max / step) * step;
    for (let i = 0; i <= Math.round((end - start) / step); i++) ticks.push(start + i * step);
  }
  const position = (v) => (transform(v) - start) / (end - start);
  const format = date
    ? new Intl.DateTimeFormat("en-GB", {
        day: "numeric",
        month: "short",
        year: max - min > 180 ? "2-digit" : undefined,
        timeZone: "UTC",
      })
    : new Intl.NumberFormat("en-US", {
        maximumSignificantDigits: 5,
        notation: hi > 9999 ? "compact" : "standard",
      });
  const label = (v) => format.format(date ? v * day : v);
  return { position, ticks, label, log };
}

// Spread nearby observations horizontally within their machine column.
// Keep the exact metric coordinate, including for coincident measurements.
export function spread(dots, cy, band) {
  const steps = Math.max(1, Math.floor((band - 16) / 18));
  const occupied = new Map();
  return dots.map((d) => {
    const row = cy(d.y);
    if (!occupied.has(d.x)) occupied.set(d.x, new Map());
    const lanes = occupied.get(d.x);
    let lane = 0;
    for (let n = 0; n <= 2 * steps; n++) {
      const candidate = Math.ceil(n / 2) * (n % 2 ? 1 : -1);
      if (!lanes.has(candidate) || Math.abs(row - lanes.get(candidate)) >= 9) {
        lane = candidate;
        break;
      }
      if (lanes.get(candidate) < lanes.get(lane)) lane = candidate;
    }
    lanes.set(lane, row);
    return lane * 9;
  });
}

// Pick one observation per machine within the largest comparable set.
function pickHardware(dots, metric, strict) {
  const groups = new Map();
  for (const { point, y } of dots) {
    const key = groupKey(point);
    if (!key || point.trial.repeat !== point.run.reported || (metric === "rate" && y <= 0)) continue;
    const k = strict ? key : point.trial.dataset;
    if (!groups.has(k)) groups.set(k, new Map());
    const machines = groups.get(k);
    const old = machines.get(point.run.machine);
    if (!old || (metric === "rate" ? y > old.y : y < old.y)) machines.set(point.run.machine, { y, point });
  }
  const [best] = [...groups.values()].filter((m) => m.size >= 2).sort((a, b) => b.size - a.size);
  return best ? sites.filter((s) => best.has(s)).map((s) => best.get(s).point) : [];
}

export function hardwareComparison(dots, metric) {
  const matched = pickHardware(dots, metric, true);
  if (matched.length) return { points: matched, matched: true };
  return { points: pickHardware(dots, metric, false), matched: false };
}
