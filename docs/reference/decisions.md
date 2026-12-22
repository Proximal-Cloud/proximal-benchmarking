# Benchmarking: decisions and open questions

Answers to the questions raised for the benchmarking web app, and what changed in this
repo because of them. Newest first.

**Master Plan:** <https://docs.google.com/document/d/1B3BOJzw-5uOxpHmwi_YuzxGkm2REKXSCsD_AQa5c5Lw/edit>
(the source for the session shape, the ~200 test conversations and the three-repeat rule).

## 2026-12-21 · Open decisions before further GPU runs

| Decision | Proposed reviewers | Evidence needed |
| --- | --- | --- |
| Tutoring capacity | Product and performance | Choose the per-token limit and whether any individual client can miss all turns. Compare the historical 60 ms and configured 80 ms policies first. |
| Student demand | Product and infrastructure | Resolve 100,000 versus 9,000 daily output tokens. Confirm peak traffic, input mix, cache reuse, helper calls, utilization, GPU price and price date. |
| Quality and retention | Evaluation and data owners | Approve held-out conversations, rubric, quality floors, score coverage and retention terms before saving replies. |

At $2 per student-month, $0.20 per GPU-hour, 30% utilization and 30 days, the four workloads share 360 GPU-seconds per student-day.
Treat these values as planning assumptions.
Set a minimum useful improvement, a GPU-hour budget and a stop condition for each hardware experiment.
Include warmup, failures and retries in study cost.
Calculate payback only when study cost and savings at equal service and quality are known.

## 2026-11-18

### Decided

| Topic | Decision | What changed here |
| --- | --- | --- |
| History compaction (roadmap 2.5) | Start with compaction on; remove it later. It must be switchable. | `compaction` in run plans and session profiles, an on/off control on the Run page, `--no-compaction` in `bench/workloads/llm/sessions.py`. Without compaction the plan check requires `serving.max_model_len` to hold the whole session (~42,600 tokens for the Master Plan session; default 40,960), passed to `scripts/serve_llm.sh` as `MAX_MODEL_LEN`. |
| Baselines (roadmap 2.2) | One baseline per model per machine. | Baselines and "vs baseline" are grouped by the run's tutor LLM(s) on its machine (was: per hardware tier). |
| Run page "pick the machine" | One app drives one server; the server may have several GPUs. | The Run page no longer picks a machine. Runs are priced as this server (`BENCH_MACHINE`, else matched by hostname, else `default_machine`). |
| Login | Google SSO. | Optional Google sign-in (`BENCH_GOOGLE_*`, see README). Workspace accounts on the allowed domains get an account on first sign-in. Email + password stays for admin-added accounts. |
| Hugging Face token | A generic Proximal Hugging Face account, not personal tokens. Only needed to download the gated models. | README step 5 and the Machine page say to use the team account. |
| cn14 access | Access to the machine is 24x7; no GPU time booking. Access is by SSH key, injected by the C-DAC team. | None in code: the app's GPU queue still keeps runs from sharing a GPU. |
| Proximal stack | Already deployed; reachable once there is access to the machine. | None. |
| Onyx for the Onyx chat workload and the Phase 2 tutor-through-Onyx run | Use the Proximal dev Onyx instance. | None yet: `chatbot_onyx` stays a planned workload. |

### Still open

| Topic | Owner | Notes |
| --- | --- | --- |
| Tutor judge: the ~200 test conversations, the rubric, the judge model | Us | To be defined by the benchmarking team. The scoring script is built (`bench/workloads/llm/judge.py`) with a draft rubric in `config/judge.yaml`; it needs these three inputs. |
| Human work: ratings for ~50 tutor replies, the TTS listening panel, true transcriptions of the handwritten OCR pages | Us | To be done by the benchmarking team. |
| Quality floors: margin from the baseline, and who signs them off | Us | `quality_floors` in `config/spec.yaml` stays empty until decided. |
| "2 main calls + ~5 helper calls" per question | Vinita | The question was unclear; see the rephrased question below. |
| Alerts channel for the nightly benchmark run | Us | The channel still has to be created. The nightly run and its alerts are built (`scripts/nightly.sh`); they need the channel's incoming-webhook address in `BENCH_ALERT_WEBHOOK` on the server. |
| Getting the SSH key onto cn14 | Aditya / Sanket, C-DAC team | Send the public key (never a private key) to the C-DAC team through Aditya or Sanket. |
| Google OAuth client for the app | Whoever administers Proximal's Google Cloud | Needs the app's public HTTPS address first, for the redirect URI. |
| Proximal-side access control on the machine | Infra | "Need to check": machine access is controlled by C-DAC. |

### Rephrased question: helper calls

> The roadmap says each student question makes **2 main LLM calls and about 5 helper calls**
> (for example: rewrite the question, retrieve, check the answer). Our Phase 1 benchmark
> currently sends **one** LLM call per question. Which do you want for Phase 1?
>
> 1. **Model the helper calls now.** We add them to the simulated session, so the measured cost
>    includes them. For that we need, per call type: input tokens, output tokens, and whether its
>    prompt is shared across students (cacheable).
> 2. **Keep one call per question in Phase 1.** The helper calls are measured for real in Phase 2,
>    when the tutor runs through Onyx and we read the token counts from its logs.
>
> Option 2 needs nothing from you now. Option 1 gives earlier cost numbers, but they are only as
> good as the token sizes we assume.
