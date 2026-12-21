// Headline cost for the Results page.
//
// bench/reporting/cost.py saves total_usd_month_at_util after dropping any speech
// row whose slo_met is not true. A measured OCR miss still has a numeric line
// cost, so summing those lines would charge for a row the report lists as not
// in the total. The default view uses the saved total. A different price or
// utilization scales that total; it does not pick a new set of rows.

export function monthlyTotal(summary, price, util) {
  const saved = summary?.total_usd_month_at_util;
  const recordedPrice = summary?.usd_per_gpu_hour;
  const recordedUtil = summary?.utilization;
  if (saved == null || recordedPrice == null || recordedUtil == null || price == null || util == null) return null;
  if (price === recordedPrice && util === recordedUtil) return saved;
  // A run recorded at $0 per GPU-hour has a saved total of 0, so there is nothing to scale.
  if (recordedPrice === 0) {
    const pure = pureMonth(summary, price);
    return pure == null ? null : pure / util;
  }
  return saved * (price / recordedPrice) * (recordedUtil / util);
}

export function pureMonth(summary, price) {
  const saved = summary?.total_usd_month_pure_compute;
  const recordedPrice = summary?.usd_per_gpu_hour;
  if (saved == null || recordedPrice == null || price == null) return null;
  if (price === recordedPrice) return saved;
  if (recordedPrice !== 0) return saved * (price / recordedPrice);

  // Recorded at $0 per GPU-hour: price the GPU-seconds of the rows the report counted.
  if (!Array.isArray(summary.lines) || summary.days_per_month == null) return null;
  const pick = cheapestLlm(summary.lines);
  const secondsPerDay = summary.lines
    .filter((line) => inTotal(line, pick, summary.missing))
    .reduce((seconds, line) => seconds + line.gpu_s_per_student_day, 0);
  return (secondsPerDay * summary.days_per_month * price) / 3600;
}

// chosen is a price typed on the Results page. Null means "use the machine
// price saved in the app when this run's machine has one, otherwise the price
// recorded in report.json".
export function priceChoice(summary, machines, chosen) {
  const recorded = summary?.usd_per_gpu_hour ?? null;
  if (chosen != null && chosen !== "") {
    const price = Number(chosen);
    return { price, recorded, source: price === recorded ? "recorded" : "edited" };
  }
  const saved = machines?.[summary?.machine];
  if (saved?.source === "set in the app" && saved.usd_per_gpu_hour != null && saved.usd_per_gpu_hour !== recorded) {
    return { price: saved.usd_per_gpu_hour, recorded, source: "recalculation" };
  }
  return { price: recorded, recorded, source: "recorded" };
}

// The LLM line the total uses: the cheapest one that ran (bench/reporting/cost.py's llm_pick).
// Compared on the recorded compute cost, as the report does; on a tie the first row wins.
export function cheapestLlm(lines) {
  const llms = (lines || []).filter((line) => line.kind === "llm" && line.gpu_s_per_student_day != null);
  if (!llms.length) return null;
  const cost = (line) => line.usd_day_compute ?? line.gpu_s_per_student_day;
  return llms.reduce((best, line) => (cost(line) < cost(best) ? line : best));
}

// Whether the saved total counts this row. The report lists the speech rows it left out in
// `missing` (by short label, "3. OCR"), so that list decides: an older report counted a measured
// row even when it missed its latency target. Without the list, fall back to the current rule in
// bench/reporting/cost.py (a speech row counts only when slo_met is exactly true). Of the LLM rows
// only the cheapest counts.
export function inTotal(line, pick, missing) {
  if (line.gpu_s_per_student_day == null) return false;
  if (line.kind === "llm") return line === pick;
  if (!Array.isArray(missing)) return line.slo_met === true;
  const shortLabel = line.line.split(" (")[0];
  return !missing.includes(shortLabel) && !missing.includes(line.line);
}

// Verdict for the "vs target" card. A total that leaves workloads out can only fail the budget:
// below the target it is "incomplete", not a pass.
export function targetVerdict(month, target, missing) {
  if (month == null || target == null) return null;
  if (month > target) return "over";
  return Array.isArray(missing) && missing.length > 0 ? "incomplete" : "within";
}
