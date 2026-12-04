import assert from "node:assert/strict";
import test from "node:test";
import { cheapestLlm, inTotal, monthlyTotal, priceChoice } from "./cost.js";

// report.json total excludes the OCR row. Summing every numeric line does not.
const summary = {
  machine: "cdac",
  usd_per_gpu_hour: 0.2,
  utilization: 0.3,
  days_per_month: 30,
  total_usd_month_at_util: 1.5,
  total_usd_month_pure_compute: 0.45,
  lines: [
    { line: "1. ASR (10 min)", kind: "speech", gpu_s_per_student_day: 15, slo_met: true },
    { line: "3. OCR (10 pages)", kind: "speech", gpu_s_per_student_day: 80, slo_met: false },
  ],
};

test("default monthly total matches report.json when a measured row missed its SLO", () => {
  const summed = summary.lines.reduce((t, l) => t + l.gpu_s_per_student_day * (summary.usd_per_gpu_hour / 3600), 0);
  const naive = (summed / summary.utilization) * summary.days_per_month;
  assert.notEqual(naive, summary.total_usd_month_at_util);
  assert.equal(monthlyTotal(summary, summary.usd_per_gpu_hour, summary.utilization), 1.5);
});

test("a new price or utilization scales the saved total", () => {
  assert.equal(monthlyTotal(summary, 0.4, 0.3), 3);
  assert.equal(monthlyTotal(summary, 0.2, 0.6), 0.75);
});

test("a saved machine price recalculates and the recorded price still reproduces the report", () => {
  const machines = { cdac: { usd_per_gpu_hour: 0.35, source: "set in the app" } };
  const auto = priceChoice(summary, machines, null);
  assert.equal(auto.source, "recalculation");
  assert.equal(auto.price, 0.35);
  assert.equal(auto.recorded, 0.2);
  assert.equal(monthlyTotal(summary, auto.price, summary.utilization), 1.5 * (0.35 / 0.2));
  const recorded = priceChoice(summary, machines, 0.2);
  assert.equal(recorded.source, "recorded");
  assert.equal(monthlyTotal(summary, recorded.price, summary.utilization), 1.5);
});

test("rows marked as in the total follow the report's rule", () => {
  const cheap = { line: "4. LLM A", kind: "llm", gpu_s_per_student_day: 100, slo_met: false };
  const dear = { line: "5. LLM B", kind: "llm", gpu_s_per_student_day: 300, slo_met: true };
  const unchecked = { line: "2. TTS (10 min)", kind: "speech", gpu_s_per_student_day: 20, slo_met: null };
  const notRun = { line: "6. LLM C", kind: "llm", gpu_s_per_student_day: null };
  const lines = [...summary.lines, unchecked, cheap, dear, notRun];
  const pick = cheapestLlm(lines);
  assert.equal(pick, cheap);
  assert.deepEqual(lines.filter((l) => inTotal(l, pick)).map((l) => l.line), ["1. ASR (10 min)", "4. LLM A"]);
  assert.equal(cheapestLlm([]), null);
});
