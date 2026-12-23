import { test } from "node:test";
import assert from "node:assert/strict";
import { measurements } from "./explore.js";
import { panelsFor, scale, spread, hardwareComparison } from "./scatter.js";
function point(id, machine, rate, extra = {}, trial = {}) {
  const load = { gpus: 1, load: 4, axis: "clients", rate, p95: 1, wer: 0, ...extra };
  return measurements({
    id,
    machine,
    requested: ["asr"],
    origin: "legacy",
    reported: 1,
    status: "unknown",
    started: "2026-12-15T19:00:00Z",
    trials: [
      {
        model: "Indic-Transcribe-Core",
        domain: "asr",
        dataset: "ReadNet + FLEURS",
        mode: "served_asr",
        repeat: 1,
        selected: 0,
        loads: [load],
        ...trial,
      },
    ],
  })[0];
}
const a = point("first", "cdac", 21);
const b = point("second", "intel", 13);
test("models, workloads and load types have separate panels", () => {
  const pts = [
    a,
    b,
    point("batch", "intel", 24, { axis: "batch" }),
    point("other", "intel", 10, {}, { model: "Unknown" }),
    point("missing", "adani", null),
    point("estimate", "intel", 17, {}, { mode: "tts_tokens" }),
  ];
  const panels = panelsFor(pts, "hardware", "rate");
  assert.deepEqual(
    panels.map((p) => p.dots.length),
    [3, 1],
  );
  assert.equal(panelsFor(pts, "load", "rate").length, 3);
  const sameModel = [
    point("tutor", "intel", 15, {}, { model: "Gemma 4 31B", domain: "socratic" }),
    point("short", "intel", 20, {}, { model: "Gemma 4 31B", domain: "short" }),
  ];
  assert.equal(panelsFor(sameModel, "p95", "rate").length, 2);
});
test("hardware comparison matches configurations before choosing a metric", () => {
  const fast = point("fast", "intel", 22, { p95: 1.5 });
  const failed = point("failed", "intel", 60, { failed: 1 });
  const bigger = point("bigger", "adani", 100, { gpus: 2 });
  const dots = (y) => panelsFor([a, b, fast, failed, bigger], "hardware", y)[0].dots;
  assert.deepEqual(hardwareComparison(dots("rate"), "rate"), { matched: true, points: [a, fast] });
  assert.deepEqual(hardwareComparison(dots("p95"), "p95"), { matched: true, points: [a, b] });
  assert.deepEqual(
    hardwareComparison(
      dots("rate").filter((d) => d.point !== a),
      "rate",
    ),
    { matched: false, points: [fast, bigger] },
  );
});
test("dates use IST, null values are omitted and zero values stay visible", () => {
  const day = Date.parse("2026-12-16") / 86400000;
  const dots = panelsFor(
    [a, { ...b, run: { ...b.run, started: "2026-12-16" } }, { ...b, run: { ...b.run, started: null } }],
    "date",
    "wer",
  )[0].dots;
  assert.deepEqual(
    dots.map((d) => [d.x, d.y]),
    [
      [day, 0],
      [day, 0],
    ],
  );
  const axis = scale([day, day], "date", 5);
  assert.equal(axis.label(day), "16 Dec");
});
test("scales fit outliers and overlapping hardware measurements stay in their columns", () => {
  for (const values of [[0, 0], [1], [0.1, 0.3], [1, 12683], [0, 10]]) {
    const axis = scale(values, "p95", 5);
    assert(axis.ticks.length > 0);
    for (const x of values) assert(axis.position(x) >= 0 && axis.position(x) <= 1);
    assert.equal(axis.log, values.at(-1) === 12683);
  }
  const axis = scale([0, 0, 2], "hardware", 4);
  assert.deepEqual(axis.ticks.map(axis.label), ["C-DAC A100", "Adani L40S"]);
  const offsets = spread(
    Array.from({ length: 40 }, () => ({ x: 1, y: 3 })),
    (y) => y,
    80,
  );
  assert.notEqual(offsets[0], offsets[1]);
  assert(offsets.every((o) => Math.abs(o) <= 32));
});
