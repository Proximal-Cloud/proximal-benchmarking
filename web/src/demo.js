// Sample data for the static preview (`npm run build:demo`): the UI with no server behind it.
// Nothing here is a measurement, and no dataset content is included (some datasets are
// research-only). The shapes match what app/main.py returns.

// demo-app.json: API answers captured from two demo-engine runs (mock model server + stored
// results) of the app on a machine with no GPU, plus one run caught in progress.
import APP from "./demo-app.json";

const TIERS = {
  0: "Tier 0: any GPU",
  1: "Tier 1: A100",
  2: "Tier 2: H100",
  3: "Tier 3: H200 / Blackwell",
};

const SPEC_MACHINES = {
  cdac: { label: "C-DAC Airawat (cn14, A100 40GB PCIe)", usd_per_gpu_hour: 0.2, source: "spec.yaml" },
  ryzen: { label: "Ryzen box", usd_per_gpu_hour: 0.5, source: "spec.yaml" },
};
let appMachines = {}; // prices "set in the app": kept in memory only, gone on reload

const gpu = (index) => ({
  index, name: "NVIDIA A100-PCIE-40GB", backend: "cuda", memory_gb: 40, memory_used_gb: 0, driver: "595.71.05",
  compute_capability: "8.0", tier: 1, tier_source: "compute capability",
});

const MACHINE = {
  host: "cn14", os: "Linux", platform: "bare metal",
  gpus: [gpu(0), gpu(1), gpu(2)], gpu_count: 3, gpu_backend: "cuda", tier: 1, tier_label: TIERS[1], driver: "595.71.05",
  disk_free_gb: 1240, data_root: "/data", disk_path: "/data", data_root_exists: true,
  steps: [
    { key: "gpus", label: "GPUs visible", ok: true, detail: "0: NVIDIA A100-PCIE-40GB 40 GB, 1: NVIDIA A100-PCIE-40GB 40 GB, 2: NVIDIA A100-PCIE-40GB 40 GB" },
    { key: "disk", label: "150 GB free disk", ok: true, detail: "1,240 GB free at /data" },
    { key: "envs", label: "Python environments (setup step 1)", ok: true, detail: "/data/tokenfactory/venvs/vllm", job: "prep_machine" },
    { key: "hf", label: "Hugging Face login", ok: false, detail: "no token under $HF_HOME: gated models (Gemma, Bodhan) can't be downloaded" },
    { key: "models", label: "Model weights (setup step 2)", ok: false, detail: "gemma31b-w4: missing, indic-transcribe: missing, indic-speak: missing, indic-ocr: missing", job: "download_models" },
    { key: "bodhan", label: "ASR / TTS / OCR environments (setup step 3)", ok: true, detail: "/data/tokenfactory/venvs", job: "setup_bodhan" },
    { key: "inputs", label: "Benchmark inputs (recordings, pages, ShareGPT)", ok: true, detail: "/data/tokenfactory/bench-inputs", job: "prep_inputs" },
  ],
  busy: {}, // GPU index -> id of the run using it
  ready: false,
};

const NO_MEDIA = "Sample counts. Recordings, page images and prompts from the datasets are not included in this preview.";

const DATA = {
  inputs_dir: "/data/tokenfactory/bench-inputs",
  workloads: [
    { key: "asr", label: "ASR", kind: "audio", available: true, records: 160, by: { language: { en: 40, hi: 40, ta: 40, te: 40 } }, samples: [], note: NO_MEDIA,
      sources: [{ files: "audio/*", source: "ReadNet (children's read speech), FLEURS (adult read speech)", licence: "see $INPUTS/SOURCES.md" }] },
    { key: "tts", label: "TTS", kind: "text", available: true, records: 12, defaults: true,
      by: { language: {"hi": 6, "en": 5, "kn": 1}, speaker: {"Amit": 5, "Kavya": 6, "Deepika": 1} },
      samples: [
        {"lang": "hi", "speaker": "Amit", "text": "प्रकाश की चाल लगभग तीन लाख किलोमीटर प्रति सेकंड होती है।", "default": true},
        {"lang": "hi", "speaker": "Kavya", "text": "आज हम भिन्न को जोड़ना सीखेंगे। पहले दोनों भिन्नों के हर देखो।", "default": true},
        {"lang": "hi", "speaker": "Amit", "text": "अगर किसी त्रिभुज के दो कोण साठ डिग्री के हैं, तो तीसरा कोण कितना होगा?", "default": true},
        {"lang": "hi", "speaker": "Kavya", "text": "Photosynthesis में पौधे sunlight, पानी और carbon dioxide से glucose बनाते हैं।", "default": true},
        {"lang": "hi", "speaker": "Amit", "text": "पानी सौ डिग्री सेल्सियस पर उबलता है। क्या पहाड़ों पर यह तापमान बदलता है?", "default": true},
        {"lang": "hi", "speaker": "Kavya", "text": "अगर दो पेन बीस रुपये के हैं, तो पाँच पेन कितने रुपये के होंगे? पहले एक पेन का दाम निकालो।", "default": true},
        {"lang": "en", "speaker": "Kavya", "text": "Good try! Before we check the answer, can you tell me what the question is really asking?", "default": true},
        {"lang": "en", "speaker": "Amit", "text": "Let's break this problem into smaller steps. What do we already know about the speed of the train?", "default": true},
      ],
      note: "Default sentences. A CLI run can override them with --texts. The audio this benchmark writes is reused as ASR input when there are no recordings.",
      sources: [{ files: "bench/workloads/tts/texts.py", source: "default sentences (override with --texts)", licence: "ours" }] },
    { key: "ocr", label: "OCR", kind: "image", available: true, records: 60, by: { source: { printed: 40, handwritten: 20 } }, samples: [], note: NO_MEDIA,
      sources: [{ files: "pages/*", source: "public page-image datasets", licence: "see $INPUTS/SOURCES.md" }] },
    { key: "chatbot_sharegpt", label: "Chatbot (ShareGPT)", kind: "text", available: true, records: null, size_gb: 0.63, samples: [], note: NO_MEDIA,
      sources: [{ files: "datasets/ShareGPT_V3_unfiltered_cleaned_split.json", source: "ShareGPT (huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)", licence: "see the dataset page; internal benchmarking only" }] },
    { key: "socratic", label: "Socratic tutor", kind: "text", available: true, records: null, synthetic: true,
      profiles: { socratic: { system_prompt_tokens: 12000, turn_new_input_tokens: 1000, turn_output_tokens: 1000, compact_at_tokens: 32000, summary_tokens: 1500, turns_per_student_day: 100 } },
      samples: [{ prompt: "[c8s0-t1] I have 26 boxes with 15 pencils each. How can I find the total number of pencils?\nExamples: Share 30 players equally among 3 teams. Divide 30 by 3 to get 10 per group. Share 154 pencils equally among 14 boxes. Divide 154 by 14 to get 11 per group. A class has 20 teams with 8 players each. Multiplying 20 by 8 gives 160 players in all. Arrange 66 books in 11 equal groups of 6. Adding another group would bring the total to 72.", note: "student question with worked examples" }],
      note: "Generated math practice uses a shared system prompt and a separate history for each student. The profile sets approximate token counts to test latency and prefix caching.",
      sources: [{ files: "bench/workloads/llm/conversation.py + config/llm_targets.yaml", source: "generated at run time", licence: "ours" }] },
  ],
};

const copy = (x) => JSON.parse(JSON.stringify(x));
const machines = () => copy({ ...SPEC_MACHINES, ...appMachines });

function fail(status, message) {
  const err = new Error(message);
  err.status = status;
  return err;
}

// Same answers as the API routes in app/main.py, from the sample data above.
export async function handle(method, url, body) {
  const path = url.split("?")[0];
  if (method === "GET" && path === "/api/data") return copy(DATA);
  if (method === "GET" && path === "/api/machine") return copy(MACHINE);
  if (method === "GET" && path === "/api/state") return copy(APP.state);
  if (method === "GET" && path === "/api/meta") return { ...copy(APP.meta), machines: machines(), this_machine: "cdac" };
  if (method === "GET" && path === "/api/users") return copy(APP.users);
  if (method === "POST" && path === "/api/plans/check") return copy(APP.check);
  if (method === "GET" && path === "/api/runs") {
    // Setup jobs (?kind=setup) and other kinds: none in the preview.
    const kind = new URLSearchParams(url.split("?")[1] || "").get("kind");
    return { runs: kind && kind !== "benchmark" ? [] : [copy(APP.running), ...copy(APP.runs)] };
  }
  if (method === "GET" && path === "/api/compare") {
    const q = new URLSearchParams(url.split("?")[1] || "");
    const ids = APP.runs.map((r) => r.id);
    if (!ids.includes(q.get("a")) || !ids.includes(q.get("b"))) throw fail(404, "No such run.");
    const data = copy(APP.compare);
    if (q.get("a") === q.get("b")) return { error: "Choose two different runs." };
    if (q.get("a") !== data.runs.a.id) {
      for (const pair of [data, data.runs, ...data.setup, ...data.rows]) {
        [pair.a, pair.b] = [pair.b, pair.a];
      }
      for (const row of data.rows) {
        if (row.below_floor) row.below_floor = { a: row.below_floor.b, b: row.below_floor.a };
        row.delta = row.delta == null || !row.a ? null : row.b / row.a - 1;
        row.better = row.delta == null || Math.abs(row.delta) < 0.01 ? null :
          (row.delta < 0) === row.lower_is_better ? "b" : "a";
      }
    }
    return data;
  }
  const run = path.match(/^\/api\/runs\/([^/]+)(\/detail|\/log)?$/);
  if (run && method === "GET") {
    const id = decodeURIComponent(run[1]);
    if (run[2] === "/log") return { text: Number(new URLSearchParams(url.split("?")[1] || "").get("offset")) ? "" : "Logs are not included in the preview.\n", offset: 1 };
    if (!run[2] && id === APP.running.id) return copy(APP.running);
    const found = run[2] ? APP.detail[id] : APP.status[id];
    if (!found) throw fail(404, "No such run.");
    return copy(found);
  }
  const m = path.match(/^\/api\/machines\/(.+)$/);
  if (m && method === "PUT") {
    const key = decodeURIComponent(m[1]).replace(/[^a-zA-Z0-9_.-]+/g, "-").replace(/^[-.]+|[-.]+$/g, "").slice(0, 60);
    const price = Number(body?.usd_per_gpu_hour);
    if (body?.usd_per_gpu_hour === "" || Number.isNaN(price)) throw fail(400, "Enter the price as a number of US$ per GPU-hour.");
    if (!key || !(price > 0 && price < 1000)) throw fail(400, "Give the machine a short name and a price above 0.");
    appMachines[key] = { label: String(body.label || "").slice(0, 120) || SPEC_MACHINES[key]?.label || key, usd_per_gpu_hour: price, source: "set in the app" };
    return machines();
  }
  if (m && method === "DELETE") {
    delete appMachines[decodeURIComponent(m[1])];
    return machines();
  }
  throw fail(404, "Not available in the preview.");
}
