// Headline cost for the Results page.
//
// bench/cost_report.py saves total_usd_month_at_util after dropping any speech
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
  return saved * (price / recordedPrice) * (recordedUtil / util);
}

export function pureMonth(summary, price) {
  const saved = summary?.total_usd_month_pure_compute;
  const recordedPrice = summary?.usd_per_gpu_hour;
  if (saved == null || recordedPrice == null || price == null) return null;
  if (price === recordedPrice) return saved;
  return saved * (price / recordedPrice);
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

// The LLM line the total uses: the cheapest one that ran (bench/cost_report.py's llm_pick).
export function cheapestLlm(lines) {
  const llms = (lines || []).filter((l) => l.kind === "llm" && l.gpu_s_per_student_day != null);
  return llms.length ? llms.reduce((a, b) => (a.gpu_s_per_student_day <= b.gpu_s_per_student_day ? a : b)) : null;
}

// Same rule as bench/cost_report.py: a speech row counts only when slo_met is exactly true
// (a missed or unchecked target leaves it out); of the LLM rows only the cheapest counts.
export function inTotal(line, pick) {
  if (line.gpu_s_per_student_day == null) return false;
  return line.kind === "llm" ? line === pick : line.slo_met === true;
}
