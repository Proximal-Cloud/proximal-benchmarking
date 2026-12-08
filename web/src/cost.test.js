import assert from "node:assert/strict";
import test from "node:test";
import { cheapestLlm, inTotal, monthlyTotal, priceChoice, pureMonth, targetVerdict } from "./cost.js";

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

test("a run recorded at $0 per GPU-hour is priced from its counted rows", () => {
  const free = {
    usd_per_gpu_hour: 0,
    utilization: 0.3,
    days_per_month: 30,
    total_usd_month_at_util: 0,
    total_usd_month_pure_compute: 0,
    missing: ["3. OCR"],
    lines: [
      { line: "1. ASR (10 min)", kind: "speech", gpu_s_per_student_day: 60, usd_day_compute: 0, slo_met: true },
      { line: "3. OCR (10 pages)", kind: "speech", gpu_s_per_student_day: 500, usd_day_compute: 0, slo_met: false },
      { line: "4. LLM A", kind: "llm", gpu_s_per_student_day: 300, usd_day_compute: 0, slo_met: true },
      { line: "5. LLM B", kind: "llm", gpu_s_per_student_day: 200, usd_day_compute: 0, slo_met: true },
    ],
  };
  // 60 + 300 = 360 GPU-seconds a day: at a recorded rate of zero every LLM row ties, and the first one wins.
  assert.equal(cheapestLlm(free.lines).line, "4. LLM A");
  assert.equal(pureMonth(free, 0.5), 1.5);
  assert.equal(monthlyTotal(free, 0.5, 0.3), 5);
  assert.equal(monthlyTotal(free, 0, 0.3), 0);
  assert.equal(monthlyTotal(free, 0, 0.6), 0);
  assert.equal(monthlyTotal({ ...free, lines: undefined }, 0.5, 0.3), null);
});

test("the report's missing list decides which speech rows are in the total", () => {
  const asr = { line: "1. ASR (10 min)", kind: "speech", gpu_s_per_student_day: 15, slo_met: true };
  const ocr = { line: "3. OCR (10 pages)", kind: "speech", gpu_s_per_student_day: 80, slo_met: false };
  // An older report counted OCR although it missed its latency target.
  assert.equal(inTotal(ocr, null, []), true);
  assert.equal(inTotal(ocr, null, ["3. OCR"]), false);
  assert.equal(inTotal(ocr, null, ["3. OCR (10 pages)"]), false);
  assert.equal(inTotal(asr, null, ["3. OCR"]), true);
  // No list: the current rule.
  assert.equal(inTotal(ocr, null, undefined), false);
  assert.equal(inTotal(asr, null, undefined), true);
});

test("the cheapest LLM is chosen on recorded compute cost", () => {
  const a = { line: "4. LLM A", kind: "llm", gpu_s_per_student_day: 100, usd_day_compute: 0.02 };
  const b = { line: "5. LLM B", kind: "llm", gpu_s_per_student_day: 120, usd_day_compute: 0.01 };
  assert.equal(cheapestLlm([a, b]), b);
});

test("a total with workloads left out cannot pass the budget", () => {
  assert.equal(targetVerdict(0, 2, ["1. ASR", "2. TTS", "3. OCR", "LLM"]), "incomplete");
  assert.equal(targetVerdict(2.5, 2, ["2. TTS"]), "over");
  assert.equal(targetVerdict(1.5, 2, []), "within");
  assert.equal(targetVerdict(2, 2, []), "within");
  assert.equal(targetVerdict(null, 2, []), null);
  assert.equal(targetVerdict(1.5, null, []), null);
});
