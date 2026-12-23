import assert from "node:assert/strict";
import test from "node:test";
import { total, unitCost, selected } from "./cost.js";

test("CDAC cost example and transient prices", () => {
  const load = { rate: 447.58277, gpus: 1, seconds: 56.859293 };
  const trial = { domain: "asr", loads: [load], selected: 0, repeat: 1 };
  assert.equal(unitCost(trial, load, 0.2).toFixed(4), "0.0074");
  assert.equal(total([trial], 0.2).cost.toFixed(4), "0.0032");
  assert.equal(total([trial], 0).cost, 0);
  assert.equal(total([trial], null).cost, null);
  assert.equal(total([trial, trial], 0.2).cost, total([trial], 0.4).cost);
  assert.equal(unitCost({ mode: "tts_tokens" }, load, 0.2), null);
  assert.equal(unitCost(trial, { ...load, rate: 0 }, 1), null);
  assert.equal(selected([trial, trial], 1), null);
  assert.equal(selected([trial, { ...trial, repeat: 2 }], 1), trial);
  assert.equal(total([trial, { loads: [{}] }], 0.2).incomplete, true);
});
