export const domains = { asr: "ASR", tts: "TTS", ocr: "OCR", socratic: "Socratic", short: "Short answer" };
export function unit(domain) {
  if (domain === "ocr") return ["1,000 pages", 1000, "pages/s"];
  if (domain === "asr" || domain === "tts") return ["1,000 audio min", 60000, "audio s/s"];
  return ["1M output tokens", 1e6, "tok/s"];
}
export function unitCost(trial, row, price) {
  if (!row?.gpus || !(row.rate > 0) || price == null || trial.mode === "tts_tokens") return null;
  return (price * row.gpus * unit(trial.domain)[1]) / 3600 / row.rate;
}
export function total(trials, price, partial = false) {
  const rows = trials.flatMap((t) => t.loads);
  const known = rows.filter((r) => r.seconds != null && r.gpus);
  const seconds = known.length ? known.reduce((s, r) => s + r.gpus * r.seconds, 0) : null;
  return {
    seconds,
    cost: seconds == null || price == null ? null : (seconds * price) / 3600,
    incomplete: partial || known.length !== rows.length,
  };
}
export function selected(trials, repeat) {
  const choices = trials.filter((t) => t.repeat === repeat && t.selected != null);
  return choices.length === 1 ? choices[0] : null;
}
