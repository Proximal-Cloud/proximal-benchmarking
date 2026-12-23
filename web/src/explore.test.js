import { test } from "node:test";
import assert from "node:assert/strict";
import { api, indexURL } from "./api.js";
import { measurements, matches, leaders, change, representative } from "./explore.js";

const run = {
  id: "a",
  started: "2026-12-15T19:00:00Z",
  origin: "legacy",
  machine: "cdac",
  requested: ["asr", "ocr"],
  status: "unknown",
  reported: 1,
  price: 0.2,
  price_status: "recorded",
  trials: [
    {
      domain: "asr",
      repeat: 1,
      mode: "historical",
      model: "Indic-Transcribe-Core",
      dataset: "ReadNet + FLEURS",
      selected: 1,
      loads: [
        { axis: "clients", load: 1, rate: 10, p95: 1, gpus: 1, wer: 0 },
        { axis: "clients", load: 2, rate: 20, p95: 3, gpus: 1 },
      ],
    },
  ],
};
const points = measurements(run);
const a = points[0];
const b = { ...a, run: { ...run, id: "b" }, load: { ...a.load, rate: 15, p95: 2, wer: 0.2 } };
test("filters use the same load, inclusive IST dates and exact zero boundaries", () => {
  assert(!points.some((p) => matches(p, { rate: "15", p95: "2" })));
  assert(
    matches(a, { q: "CDAC fleurs", from: "2026-12-16", to: "2026-12-16", load: "1", wer: "0", gpus: "1" }),
  );
  assert(!matches(a, { to: "2026-12-15" }));
  assert(!matches(points[1], { wer: "0" }));
  assert(matches(points[2], { domain: "ocr" }));
  assert.equal(representative(points), points[1]);
  assert.equal(representative(points.filter((p) => matches(p, { p95: "1" }))), a);
});
test("rank distinct runs, respect direction, reported repeat and missing costs", () => {
  assert.equal(leaders([a, a], "rate").length, 0);
  assert.equal(leaders([a, b], "rate")[0].winner, b);
  assert.equal(leaders([a, b], "wer")[0].winner, a);
  assert.equal(leaders([a, b], "p95")[0].winner, a);
  assert.equal(
    leaders([a, ...measurements({ ...run, id: "c", price_status: "placeholder" })], "unitCost").length,
    0,
  );
  assert.equal(change(b, a, "rate"), 0.5);
  assert.equal(change(b, a, "wer"), null);
  assert.equal(change(a, a, "rate"), 0);
  assert.equal(leaders([a, { ...b, trial: { ...b.trial, repeat: 2 } }], "rate").length, 0);
});
test("avoid a false comparison for mismatched settings and rejected observations", () => {
  for (const key of ["protocol", "domain", "dataset", "mode", "model_revision", "model"]) {
    const other = { ...b, trial: { ...b.trial, [key]: "different" } };
    assert.equal(change(a, other, "rate"), null);
    assert.deepEqual(leaders([a, other], "rate"), []);
  }
  for (const patch of [
    { load: 2 },
    { gpus: 2 },
    { axis: "batch" },
    { failed: 1 },
    { issued: 20, completed: 19 },
    { planned: 21, completed: 20 },
    { rate: null },
  ]) {
    assert.deepEqual(leaders([a, { ...b, load: { ...b.load, ...patch } }], "rate"), []);
  }
  for (const patch of [{ status: "partial" }, { origin: "demo" }]) {
    assert.deepEqual(leaders([a, { ...b, run: { ...b.run, ...patch } }], "rate"), []);
  }
  for (const patch of [{ dataset: "Unknown" }, { model: "Unknown" }, { mode: "tts_tokens" }]) {
    assert.deepEqual(
      leaders(
        [a, b].map((p) => ({ ...p, trial: { ...p.trial, ...patch } })),
        "rate",
      ),
      [],
    );
  }
});
test("load all shards once and fail closed on mixed or duplicate data", async (t) => {
  let generation = "abc",
    id = "b";
  t.mock.method(globalThis, "fetch", async (url) => {
    const first = url === indexURL;
    return Response.json([{ ...run, id: first ? "a" : id }], {
      headers: {
        "X-Run-Count": "2",
        "X-Generation": first ? "abc" : generation,
        ...(first ? { "X-Next": "abc.1" } : {}),
      },
    });
  });
  assert.equal((await api.get(indexURL)).rows.length, 2);
  id = "a";
  await assert.rejects(api.get(indexURL), /Incomplete/);
  generation = "def";
  await assert.rejects(api.get(indexURL), /changed/);
});
