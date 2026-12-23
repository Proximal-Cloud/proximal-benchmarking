# Benchmark results in R2 and a read-only Cloudflare dashboard

**23 December 2026 · Local release verified · Cloudflare deployment pending**

## Current release with local R2

The [local Cloudflare stack](../guides/web.md#run-the-complete-local-cloudflare-stack) runs all six initial changes together.
The publisher makes signed S3 requests to Wrangler.
The local Worker uses a simulated bucket binding for read-only browsing.
The hosted snapshot remains an option before activation.

| Change | Local evidence |
| --- | --- |
| 01 Contract | The run and catalog schemas cover details, indexes and paged responses. Python and JavaScript test the same five-domain fixture. |
| 02 Runner setup | The standalone runner and nightly demo completed. The local alert identified missed TTS and OCR latency targets. |
| 03 Offline export | Tests cover terminal states, attempts, partial coverage and rejection of demo data from real R2. |
| 04 Local catalog | Conditional replacement, competing writers, interrupted transfers, quota refusal, receipt return and replay are tested. |
| 05 Worker reads | Wrangler reads the simulated bucket after a restart. Tests check read counts, denied writes and withdrawn IDs. Separate tests use local signed identity fixtures and intercept production S3 reads. |
| 06 React dashboard | The production build opens a run from the simulated bucket, switches between all five domains, changes and resets price, and returns to history. |

### Storage measurements

The C-DAC pilot wrote 130 trial groups with 146 loads.
It used 131,278 bytes and 243 Class A and 245 Class B publisher operations in the simulator, excluding retries and subsequent verification.
Reimport created no new objects.
The initial 327-record pilot uses 137,094 bytes of detail data and 172,735 bytes of indexes and root data.
The compressed measurement index uses 36,843 of those bytes.
At 511 objects, the 1 KiB planning margin per object brings the estimate to 833,093 bytes.

For a sizing exercise, cycle through the 327 pilot rows with distinct IDs and digests, reuse the measured compressed sizes and rebuild the indexes.
At ten records a day the modeled active catalog uses 287,255 bytes after 30 days and 3,229,038 bytes after 365 days.
With the object margin, the annual estimate is 7,275,886 bytes.
This excludes rollback history, orphan files and other applications.
Full multi-domain runs can be larger.
Measure these separately before allocating production space.

### Hosted release options

Use the [operating guide](../guides/web.md) for the commands and configuration in this release.
The remaining sections describe the target design and acceptance criteria.
The plan includes work that still needs site and cloud validation.

1. Collect finished exports on one publisher.
   The same catalog supports a local preview, a Worker snapshot and private R2.
2. Build a verified snapshot with `npm run snapshot` in `web/`.
   The Worker reads only the current generation from its [asset binding](https://developers.cloudflare.com/workers/static-assets/binding/).
   Only the Worker can read internal catalog paths.
   Configure Access on the selected hostname before deployment.
3. Repeat the build and deployment after a sync.
   The snapshot is fixed for the lifetime of that release.
   GPU sites and the publisher can disconnect after deployment.
4. When R2 is available, [seed the bucket](../guides/web.md#switch-to-r2-after-activation) from the same local catalog.
   Verify the generation, switch the Worker to signed reads and build without the snapshot.
   Keep the same application and URLs.

The first local pilot contained 186 C-DAC records, 140 Intel records and one Adani record.
These are historical trial groups and one run folder, with 429 measured loads in total.
That catalog used 309,829 bytes across 511 files, excluding UI assets and rollback history.

A second local import added 144 Intel and 74 Adani records from private archives.
The expanded catalog holds **545 records and 672 measured loads**.
Its active objects use 533,342 bytes.
The Worker reads the root and two compressed measurement files to filter the full catalog.
Both local copies passed verification and the original 327 records stayed unchanged.

| Site | Records | Measured loads |
| --- | ---: | ---: |
| C-DAC | 186 | 226 |
| Intel | 284 | 349 |
| Adani | 75 | 97 |

Seven measured Intel LLM rows overlap the Gemma table.
The import used the more precise table values once and retained the ledger identities.
It skipped the overnight trials already covered by the Intel serving ledger.
It used L40S result files and checked the 34 ShareGPT sweep and 40 media measurements against their tables.
The additional trials include partial results and records with missing dates or GPU counts.
Historical throughput rankings cannot establish successful completion.
Keep the private exports and source mapping with the publisher.
Use the verified catalog for migration because the public ledgers alone cannot reproduce it.
No GPU site, Cloudflare resource or billing setting was changed for this pilot.

The publisher uses a local file lock, a gzip checksum in each filename and optional receipt return on reconnection.
Real VPN and jump-host tests, account usage collection, production identity and lifecycle checks, and scheduled site cutover remain operational work.
Keep one publisher and use the manual budget and cleanup checks in the guide.

## Target workflow

Keep the benchmark CLI on each GPU machine.
After a run, write one small file with the measurements that the dashboard needs.
An operator can collect files during a short VPN or SSH session and publish them later from one trusted computer.
Revamp the existing React app in place as the team's only dashboard.
One Cloudflare Worker serves the app and reads published results from private R2 Standard storage.
GPU machines run benchmarks from the command line and need no web server.

The operator's routine action is **one sync command per reachable site**.
No GPU host needs Cloudflare credentials or Internet access to publish results.
The dashboard stays available when all GPU hosts and the publisher are offline.
A disconnected site cannot report new runs until someone reconnects.

Start with one synthetic run on a laptop.
Then use the C-DAC sweep from 16 December as the first historical pilot.
All 146 measured loads match the checked-in table.
Use that evidence to test the importer, cost calculations and UI before enabling routine exports.

[Execution order](#implementation-and-execution-order) · [Workflow](#from-a-run-to-a-visible-result) · [Data contract](#version-1-contract) · [One app](#revamp-the-existing-app) · [Dashboard](#what-the-team-sees) · [Costs](#gpu-time-run-cost-and-unit-cost) · [Cloudflare](#cloudflare-design) · [Storage and cleanup](#free-tier-budget-and-cleanup) · [Migration](#migration-of-existing-results)

## Decisions for review

| Decision | Proposed default |
| --- | --- |
| Audience | Use Cloudflare Access for the internal team on one hostname. Publish aggregate measurements only. |
| History | Open on the newest 10 runs across all machines. Filter across all pages and select up to four runs. Keep all current run details. |
| Storage | Enforce an 8 GB ceiling for projected account usage, including other buckets. Give this project a smaller allocation if necessary. Pause uploads when space is uncertain. |
| Cost | Include every measured load and repeat. Use the report's selected load for the overview speed and unit cost. Show incomplete totals explicitly. |
| Ownership | Site operators collect exports. One designated publisher controls R2 writes and cleanup. A data owner approves the fields and historical exceptions. |
| Existing app | Maintain one React entry point, one route set and one production build in `web/`. Retire the per-machine web UI. Keep the CLI, scheduled runs and offline reports. |

The [UI brief and five mockups](https://docs.google.com/document/d/1vSePmcYgc253E4MYG-jbxLl9YHG4faP-nY3i_3lmR-c/edit?tab=t.0#heading=h.qsgquenq0znp) define the three tabs and columns.
Pagination, private access, retention periods and the treatment of ambiguous history are proposals for review.

## From a run to a visible result

```mermaid
flowchart TB
  accTitle: How does a run reach the reader?
  accDescr: The operator pulls finished exports. One publisher verifies and indexes them in private storage. The Worker reads only indexed results.
  A[GPU machine] -->|Finish locally| B[Export queue]
  B -->|Operator pulls| C[Publisher]
  C -->|Verify then index| D[(Private R2)]
  E[Worker] -->|Read catalog| D
  F[Team via Access] -->|View results| E
  classDef leader fill:#0f766e,stroke:#115e59,color:#fff
  classDef resource fill:#be123c,stroke:#9f1239,color:#fff
  classDef lease fill:#92400e,stroke:#78350f,color:#fff
  classDef external fill:#51459b,stroke:#40377c,color:#fff
  class A,C,E leader
  class B resource
  class D lease
  class F external
```

### Operator workflow

Configure the runner and site paths in the [operating guide](../guides/web.md) first.
These examples use the local catalog.

```bash
# On the GPU host, choose one of the two run commands.
source scripts/env.sh
MACHINE=cdac QUICK=1 scripts/run_all.sh
# "$VENVS/app/bin/python" -m app.plan_run plans/quick.yaml --machine cdac

# On the designated publisher, collect and publish in one step.
python -m bench.publish sync --site intel

# If the VPN blocks Internet access, separate the two steps.
python -m bench.publish collect --site cdac
python -m bench.publish publish --pending
python -m bench.publish status
```

| Site | Connection and handoff |
| --- | --- |
| C-DAC | The operator connects to the approved VPN and pulls the export queue over SSH. They can disconnect before publishing. |
| Intel | Use the operator's existing SSH alias with its jump host configuration. Verify host keys on both hops. Keep keys and SSH configuration on the operator's machine. |
| Ryzen or another reachable host | Use a direct SSH alias or a local folder. The same publisher can collect on a schedule when unattended access is permitted. |
| No approved network path to the publisher | Transfer the same sealed files on an approved encrypted medium. Import the directory locally. If the site prohibits export, keep the run there and record the gap. |

1. **Start.** Allocate a persistent run UUID before the first workload.
   Record UTC start, explicit machine ID, price and source, code revision, planned domains, models, variants and repeats.
   Keep the familiar folder name as a local label.
   Two launches in one minute must have different folders and IDs.
2. **Finish locally.** Wait for all writers and optional scorers in the plan to stop.
   Write the terminal outcome, then build and validate the export in a private directory outside Git.
   Write to a temporary file and rename it into the site's ready queue on the same filesystem.
   Preserve the benchmark exit code and report export errors separately.
   A later export retry uses saved evidence and requires no inference.
3. **Collect.** Read only ready files through SFTP or rsync over SSH.
   Resume interrupted transfers into a private temporary directory.
   Check file size and SHA-256 against the site's manifest before renaming locally.
   The trusted publisher independently validates the bounded, decompressed data.
   A checksum detects damage.
   The authenticated site connection establishes origin.
   For offline transfers, confirm the manifest digest with the site operator over a separate authenticated channel.
4. **Publish.** Batch pending files, check the budget, upload missing objects and commit one catalog update.
   Read the new root and referenced objects back from R2 and verify IDs, revisions and totals.
   Save the receipt locally and return it to the site on the next collection.
   A failed acknowledgment only causes another identity check.
5. **Reconcile.** Show the last successful contact per site, ready, pending, published, rejected and oldest pending age in `status`.
   The dashboard shows the catalog update time separately from the measurement time.
   Never infer that a disconnected machine had no new runs.

Site profiles contain an alias, expected machine ID, source directory and transfer method.
Keep the profiles outside Git.
Use an encrypted publisher disk and a local journal keyed by run ID and revision.
A second operator can deliver files to its inbox without receiving write credentials.
Keep a verified backup of the small exports and receipts on separate approved storage.
Retain the site copy until both publication and backup are confirmed.
Raw evidence follows the site's own retention policy.

Take two ideas from Harbor.
[Upload](https://docs.harborframework.com/harbor-hub/upload) lets an operator retry the same directory and skip work already uploaded.
[View job results](https://docs.harborframework.com/results/view-job-results) separates browsing a job from inspecting its trials.
Here, a run contains trials, and each trial contains measured loads.
Keep the existing [ATIF evidence](../guides/methods.md#atif-v2-trajectories) local.
The hosted viewer needs neither a Harbor installation nor a file browser.

## Data the runner must preserve

### Changes at the existing interfaces

| Current behavior | Proposed change |
| --- | --- |
| [Shell runner](../../scripts/run_all.sh) writes a result directory, trial events and a report. A failed sweep can still produce a report. | Record planned steps before execution and terminal outcomes on normal exit, failure and cancellation. Preserve the existing telemetry cleanup. Capture each attempt before a retry overwrites a file. |
| [Plan runner](../../app/plan_run.py) writes `run.json` and copies the selected repeat's files to the root. | Call the same exporter after terminal save, including early failures. Read repeat directories once. Use `repeats.json` to identify the displayed repeat. Ignore the root copies when counting time. |
| [Evidence records](../../bench/evidence/records.py) use `run.id` for a trial and `run.run_id` for its parent. A checkpoint can have a finish timestamp. | Keep those identities in a source map. Add the parent UUID without breaking existing readers. Require an explicit terminal record. After a hard stop, an operator must confirm the process has stopped before sealing a partial run. |
| [Local discovery](../../app/jobs.py) looks for reports in direct child directories. [Run detail](../../app/results.py) can include samples, logs and setup. | Add an offline Python export module with adapters for native, legacy and ledger inputs. Build a new object from approved fields. Keep SQLite, full reports and raw files local. |

Define one shared validation contract in JSON Schema.
The exporter, importer and publisher use it.
The web build generates its reader types and tests from the same examples.
An unsupported major version stays in the queue until the reader supports it.
Deploy a compatible reader before enabling a new writer.

### Version 1 contract

| Record | Required information |
| --- | --- |
| Run | Schema and exporter versions, UUID, safe display ID, origin, time and precision, machine snapshot, recorded USD/GPU-hour and price status, requested domains, terminal state, missing steps, selected repeat, source fingerprint |
| Domain | ASR, TTS, OCR, Socratic or Short answer, completion state, selected trial and load IDs or a reason for no selection, measured GPU-seconds and coverage |
| Trial | Trial ID, repeat and attempt, model and revision, approved dataset label and size, input type, mode, GPU allocation, available protocol and input digests |
| Load | Stable ID, load value and unit, planned, issued, completed, failed, measured seconds, GPU count, total throughput and unit, timing statistics, quality and its scope |
| Catalog row | Run ID and display label, start time and precision, machine label, domains, status, recorded cost and coverage, detail digest and stored bytes |

Use UTC with an explicit offset for instants.
Keep date-only values as dates and unknown times as null.
Keep the measurement time, export time and publication time distinct.
Use a stable order and deterministic JSON encoding.
Exclude transfer timestamps from the content digest.
Use the SHA-256 of canonical uncompressed content as the revision.
Keep transfer checksums separate.

Allow only bounded identifiers, approved labels, finite numbers, enumerated states and typed arrays.
Reject unknown fields, duplicate keys, unsafe paths, symbolic links, impossible counts and files over the size limits.
Check the site against the machine ID.
Keep the local source map for audit.
Exclude prompts, replies, transcripts, audio, pages, request records, logs, shell commands, arbitrary HTML, host addresses, identities, credentials and environment values.
Test the export with planted sensitive strings inside nested fields.

A run is **Done** when every requested domain finished.
**Partial** means at least one requested domain did not finish.
Preserve failure and cancellation reasons as safe codes, even when no load completed.
Show a missing-domain note and omit domains with no observations from the metric table.
A completed sweep can have failed requests.
Keep that count separate from execution status.
Use **Unknown** for historical completion without a plan or equivalent evidence.
Keep demos, fixtures and synthetic smoke tests out of production.

## Revamp the existing app

Keep [`web/index.html`](../../web/index.html), [`main.jsx`](../../web/src/main.jsx), `HashRouter` and [`App.jsx`](../../web/src/App.jsx) as the single path into the application.
Replace the sidebar with the three top tabs from the mockups.
Open **Run results** by default and keep it selected when the reader opens a run.
Cloudflare Access handles sign-in before the app loads.
Remove the startup request to `/api/state`, the session provider and role-specific navigation.
The same routes and controls appear in development, staging and production.

### Page changes

| Existing UI | Change in the same app | Route |
| --- | --- | --- |
| [HistoryPage](../../web/src/pages/HistoryPage.jsx) and the Results run picker | Make the history table the single run list. Use **Refresh** and local pagination. Keep preview, ranking and comparison in this view. The baseline is a display choice only. | `#/results` |
| [ResultsPage](../../web/src/pages/ResultsPage.jsx) and `DetailPage` | Combine the overview and domain tables in ResultsPage. Reuse the price input and Reset. Remove the separate detail screen, sample outputs, traces, logs and report downloads. | `#/results/:uuid` |
| [DataPage](../../web/src/pages/DataPage.jsx) | Replace live dataset browsing and media requests with the rendered README and section links. | `#/data` |
| [MachinePage](../../web/src/pages/MachinePage.jsx) | Replace the current host check, setup buttons and price editor with one table for all registered machines. | `#/machine` |
| RunPage, RunStatus, ComparePage, Login, UsersPage and AccountPage | Remove these routes, imports, page files and unused styles. Keep execution and monitoring on the CLI. | None |

Redirect `#/` and `#/history` to `#/results`.
Redirect `#/detail/:uuid` to `#/results/:uuid` on the dashboard hostname.
For old folder-based IDs, show a link to the run list.
Do not guess which machine produced a folder name.
Update links in the operator guide because bookmarks on retired GPU hosts cannot redirect once those servers stop.

### One implementation for all five domains

Use one overview table and one load table with a column definition per domain.
Keep labels, units, precision and missing-value rules in those definitions.
Changing domain tabs selects rows from the loaded run.
Changing the price updates the overview, totals and load rows together without a network request.
Keep filters, page and measurement selections in the URL so browser Back restores the view.
Include a digest prefix in each measurement reference to detect a revised run.
Keep the price override in memory and clear it when the run changes.

- Retain [`ui.jsx`](../../web/src/ui.jsx) formatters, loading and error states and [`load.js`](../../web/src/load.js) protection against stale responses.
  Adapt the existing table styles for keyboard navigation and horizontal scrolling on small screens.
- Reduce [`api.js`](../../web/src/api.js) to the [read requests](#private-read-interface) for summaries, measurements and detail.
  Remove mutation methods, arbitrary file access and the demo switch.
  Bundle the approved dataset and machine views at build time so both remain usable if the run catalog is unavailable.
- Replace the student cost functions in [`cost.js`](../../web/src/cost.js) with the [measured cost calculations](#gpu-time-run-cost-and-unit-cost).
  Python records the selected load, GPU time and coverage.
  React applies the price and formats the result.
  Check that the default detail total matches the catalog row for the same revision.

### One build and deployment

Keep [`npm run build`](../../web/package.json) as the only production UI build.
Generate the two static views from the repository inputs before Vite writes `web/dist`.
Deploy that directory and the Worker together as one release.
Replace the [Vite proxy](../../web/vite.config.js) to FastAPI with a proxy to the local Worker.
For offline development, give the local Worker a temporary catalog made from synthetic exports.
Use the same request paths, validation and React code as production.
Keep test data outside `web/dist` and remove `build:demo`, `VITE_DEMO` and the simulated browser backend.
The CLI demo plan remains available for CPU tests.

### Retire the local server without breaking runs

1. **Separate runner setup.** [`scripts/nightly.sh`](../../scripts/nightly.sh) uses the environment prepared by [`scripts/setup_runner.sh`](../../scripts/setup_runner.sh).
   Provide an independent Python setup step and test a clean host without Node.js, FastAPI or a listening web server.
   Keep `python -m app.plan_run` and `python -m app.nightly` working.
2. **Preserve local state.** [Nightly execution](../../app/nightly.py) still uses job reservations, SQLite, saved prices, baselines and result summaries for alerts.
   Keep those Python dependencies and their tests.
   Reconcile saved machine price overrides with the registry before switching new runs to the agreed prices.
   Preserve historical prices and keep user records and local databases off R2.
3. **Verify the replacement.** Run the updated app in staging against the pilot catalog.
   Keep the last released local version frozen until operators verify the new dashboard and one full scheduled run.
   Use the previous release for rollback without maintaining a second UI branch or build mode.
4. **Cut over.** Drain active jobs and stop the per-host web servers.
   Retire the FastAPI routes in [`app/main.py`](../../app/main.py), web-only authentication, the web launcher and unused dependencies after checking imports.
   Verify that sites using containers have switched to the runner image built in change 06.
   Update the [web guide](../guides/web.md), [repository map](repository.md) and CI in the same change.

## What the team sees

| View | Source and behavior |
| --- | --- |
| **Benchmark data** | Render [the datasets README](../datasets/README.md) at build time with tables. Generate jumps from its level-two headings. Resolve relative links against the file in GitHub at the deployed commit. Disable raw HTML and unsafe URL schemes. |
| **Run results** | Show linked run ID, start in IST, machine, domains, total at the recorded price and status. Sort by measured start descending with UUID as tie-breaker. Put undated history last. Backfills keep their historical position. |
| **Best runs** | [Rank matching measurements](../guides/web.md#explore-and-compare-results) across all pages. Show the leading pair, the difference and the full group on request. |
| **Compare runs** | Inspect two to four runs side by side. Change the baseline or measured load locally. Suppress relative differences for incompatible measurements. |
| **Run details** | Show machine and GPU snapshot, start, GPU time, editable price and total. Show one overview row per measured domain, with the selected load. Below it show a tab per domain with model, dataset, quality and all loads grouped by trial and repeat. |
| **Machines** | Generate rows from [the machine registry](../../config/spec.yaml) at build time. Add GPU count, type, memory per GPU, approved display alias, CPU, logical CPUs, RAM and price status. Keep hostname matching rules private. Show **Not set** for missing fields and **Placeholder** for the current Ryzen price. |

A README or machine change triggers a tested asset deployment.
With R2, a result sync requires no build or deployment.
With a snapshot, release a new build after the sync.
Changing today's price never rewrites history.
Use the historical snapshot for retired machines such as Adani.
Do not infer hardware counts from example screens.

Omit latency targets, pass/fail colors and student costs.
Handle empty history, unavailable storage, expired login and missing records explicitly.

### Metric mapping

Use p95 for overview latencies.
Display time to first token (TTFT) and end-to-end latency in seconds and time per output token (TPOT) in milliseconds.
Show the total rate across the GPUs used.
Preserve the original measurement window and units.

| Domain | Detailed measurements and evidence | Cost unit |
| --- | --- | --- |
| ASR | Clients or batch, latency p95/p99, input audio seconds/s, word and character error rates (WER and CER). Keep offline batch-one latency separate from batch throughput. | 1,000 input audio minutes |
| TTS | Clients, first audio p95 in the TTFT column with the label **First audio**, latency p95, playback speed with statistic, generated audio seconds/s and transcription WER/CER. Distinguish waveform delivery from token estimates. | 1,000 generated audio minutes |
| OCR | Workers, page latency p95/p99, pages/s, CER with matched-region coverage and WER when scored. | 1,000 pages |
| Socratic | Students, TTFT, TPOT, latency, output tokens/s, cache hit fraction and tutor judge score with rubric status. | 1 million output tokens |
| Short answer | Clients, TTFT, TPOT, latency, output tokens/s and answer score when available. Identify ShareGPT explicitly. | 1 million output tokens |

Show completed/issued and planned counts where known.
Use failed/issued for the failure fraction when both are known and issued is positive.
Preserve missing counts and unissued requests separately.
Show **n/a** for inapplicable timing, **Not scored** for missing quality and **Unavailable** for missing measurements.
Preserve measured zero.
Store rates such as WER as fractions and convert CSV percentages once.
Keep the denominator and score scope.
Never apply an aggregate score to every load or average percentiles.

Extract the existing selection rules from [the cost report](../../bench/reporting/cost.py) and [tutor selection](../../bench/reporting/decision.py) into shared Python functions.
Record the chosen load ID when generating the report, including the public benchmark choice.
Keep its criteria internal.
For a trial without a report choice, show **No selected load** and all detail rows.
For multiple models, use the plan's explicit primary model or an unambiguous report choice.
Otherwise let the reader select a trial in memory.
Never combine one trial's best rate with another's latency.

Use [media measurements](../../bench/reporting/media.py) for served ASR, waveform TTS and OCR.
Keep token-only TTS estimates clearly labeled and omit a delivered-audio unit cost for them.
Do not present a minimum playback speed as a percentile.
Keep full-context, mixed-service and unsupported tests in the migration ledger until their interpretation is approved.

### GPU time, run cost and unit cost

The dashboard needs two different calculations.
Let `P` be the recorded USD per GPU-hour or the reader's temporary price.

```text
GPU-seconds       = measured wall seconds × GPUs assigned during the window
Domain cost       = sum of distinct measured GPU-seconds in that domain × P / 3600
Run cost          = sum of domain costs
Unit cost at load = P × GPUs assigned × units in the price basis / (3600 × aggregate rate)
```

Use 60,000 audio seconds, 1,000 pages or 1,000,000 output tokens for the price basis.
If the allocation changes, use summed GPU-seconds divided by measured output and multiply by the price basis and `P / 3600`.
Exclude utilization, student volume, idle time, setup, warmup and external judge fees.
Label the total **Measured run cost**.
This measures the benchmark windows and does not estimate a rental invoice.

- Count each timed attempt once, including measured failures and repeats.
  Use the runner's allocation and measurement duration, such as `measurement.duration_s` or `wall_s`.
  Never multiply by installed GPU count, workers or clients.
- Give every timed window an ID.
  Link latency, throughput and quality to it instead of summing duplicate measurements.
  Split changes in allocation into intervals.
  Count simultaneous work on distinct cards separately.
  For a shared card, require a documented allocation or mark domain cost incomplete.
- If any required interval is missing, label the known subtotal and leave the full total unavailable.
  Unknown price or GPU count cannot produce a recorded cost.
  Missing or nonpositive throughput cannot produce a unit cost.
- Recalculate all costs from unrounded quantities in browser memory.
  Accept finite nonnegative prices, including zero.
  Reset restores the recorded value or its missing state.
  Navigation clears edits and the list always shows the recorded basis.

**Check against C-DAC.**
The [tuning ledger](../reports/cdac-a100/data/cdac-tuning.csv) records trial `az44` with 44 clients, 1,788 completions, one GPU, 56.859293 seconds and 447.58277 input audio seconds/s.
At an illustrative $0.20/GPU-hour, this load costs **$0.0032** and its unit cost is **$0.0074 per 1,000 minutes**.
At $0.40 both unrounded costs double.
The overview's ASR run cost also includes the other measured ASR loads in that run.
The mockup combines measurements from different trials for illustration.
Preserve the real run boundaries when importing them.

## Cloudflare design

Use one Worker with [Static Assets](https://developers.cloudflare.com/workers/static-assets/routing/worker-script/) and the existing `web/dist` output.
A separate Pages project would add a second deployment and routing policy.
Keep Python, GPU drivers, SQLite and SSH on the operator side.
R2 holds the published data and a small ordered catalog.
Add a query database only if measured search or write requirements exceed this design.

### Private read interface

- Put the custom hostname behind Cloudflare Access with an explicit team allowlist.
  Run the Worker first for every path and [validate the Access token](https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/authorization-cookie/validating-json/) with the expected issuer, audience, signature and expiry before serving assets or data.
  Disable the [workers.dev route](https://developers.cloudflare.com/workers/configuration/routing/workers-dev/) and [version URLs](https://developers.cloudflare.com/workers/versions-and-deployments/version-urls/).
- Use one private Standard bucket per environment.
  Disable [public R2 access](https://developers.cloudflare.com/r2/buckets/public-buckets/) and direct bucket domains.
  Give the Worker an **Object Read only** credential scoped to its bucket.
  Use [signed S3 reads](https://developers.cloudflare.com/r2/examples/aws/aws4fetch/) with a fixed endpoint and [Worker secrets](https://developers.cloudflare.com/workers/configuration/secrets/).
  A native [R2 binding](https://developers.cloudflare.com/r2/api/workers/workers-api-reference/) also exposes write methods.
  Choosing the S3 interface enforces read-only access at the storage layer and requires credential rotation.
- Give the publisher a separate bucket-scoped [Object Read & Write credential](https://developers.cloudflare.com/r2/api/tokens/) in its secret store.
  Restrict access to this machine and keep deployment and analytics credentials separate.
  Test revocation, rotation and denied writes in staging.
- Accept only GET and HEAD.
  Return 405 for mutations and 404 for unknown routes.
  Apply same-origin access, a restrictive content security policy and `private, no-store` to data.
  Do not forward raw keys, redirects, signed URLs, tokens, record bodies or upstream errors to clients or logs.

| Request | Result |
| --- | --- |
| `/api/v1/runs` with optional opaque cursor | Up to 10 rows, generation, publication time and navigation cursors. Bind cursor positions to that generation. On change return 409 and offer a refresh. |
| `/api/v1/runs?view=explore` | One compressed measurement array per request. Read the count, generation, publication time and next cursor from response headers. Reject mixed generations. Older catalogs fall back to summary pages. |
| `/api/v1/runs/{uuid}` | Current approved run detail after exact UUID validation and catalog membership check. Return 404 for withdrawn or unknown IDs. |
| Asset paths | Serve the built shell, dataset page, machine projection and hashed assets. Keep unknown API paths out of the shell fallback. |

A missing referenced object or invalid catalog is a storage error.
Return 503 with a retry action and record the generation for diagnosis.
Treat an initialized empty catalog as a valid empty list.

### Object layout and commit order

```text
v1/current.json                    generation, page, lookup and measurement digests
v1/pages/<digest>.json             up to 100 summary rows in display order
v1/lookup/<digest>.json            one UUID partition mapping IDs to detail digests
v1/metrics/<digest>.json.gz        comparison measurements for up to 500 runs
v1/details/<digest>.json.gz        one approved run with all loads
rollback/<generation>.json         previous catalog root for maintenance only
```

Use the first byte of the UUID to select one of 256 lookup partitions.
Use random version 4 UUIDs for new runs so that the first byte distributes entries across partitions.
Read the root and one ordered page for the first 10 rows.
Read the root, one partition and one detail for a deep link.
Keep pages in multiples of ten except the last page.
Split full pages on a ten-row boundary and update only affected pages and partitions.
For example, when 10 new runs arrive, prepend one page instead of shifting every older row.
Keep page counts in the root so that the reader can locate each ten-row slice.
Cap the root, summary pages and lookup partitions at 128 KiB each.
Test a larger partition count or a different index before reaching this limit.
For cross-run analysis the browser reads the full measurement index once per list load or refresh.
The pilot needs two object reads, one root and one measurement file.
The browser fetches full details only when a reader opens a run.
It never lists bucket contents.
The publisher builds measurement files from the oldest records first, with up to 500 runs or about 1 MiB of JSON before compression.
A single larger run stays intact.
The publisher verifies the projected fields against the approved run documents during catalog verification.
Budget checks, rollback retention and cleanup include these files.
Monitor total transfer size and browser memory as the catalog grows.
Move filtering to the server if full index downloads become too costly.

1. Serialize publish, restore and cleanup on the designated publisher.
   Read the root and its ETag, then compute the new catalog and its incremental storage cost locally.
   Enforce the [free-tier budget](#free-tier-budget-and-cleanup) before any write.
2. A matching UUID and digest is a successful retry.
   A changed digest under the same ID requires an explicit correction against the expected prior revision and an audit reason.
   A fresh benchmark always gets a new UUID.
3. Upload missing immutable objects with `If-None-Match: *`.
   Use deterministic gzip for detail, store the compressed bytes without automatic HTTP decoding, and verify stored bytes by reading them back.
   Verify existing objects on conflicts.
   Keep ETags for concurrency control and SHA-256 for content checks.
4. Save the old root under `rollback/`.
   Replace `current.json` last with `If-Match` for the ETag read in step 1.
   Initialize an empty root with `If-None-Match: *`.
   This single conditional write makes the whole batch visible.
   R2 provides [strong consistency and atomic conditional writes](https://developers.cloudflare.com/r2/reference/consistency/).
5. After a timeout, reread the root and reconcile the exact desired revisions.
   On 412, reload, merge independent changes, repeat the space check and retry.
   Stop on conflicting corrections.
   Back off with jitter for 429 and transient errors.
   Batch imports to respect the [one write per second per key limit](https://developers.cloudflare.com/r2/platform/limits/).
   Keep unresolved work pending.

Stream the precompressed detail with the correct JSON and gzip headers and [manual encoding](https://developers.cloudflare.com/workers/runtime-apis/response/) for gzip-capable clients.
Support an identity response through bounded decompression when required.
Measure Worker CPU with both paths, including authentication and signing.

## Free-tier budget and cleanup

Cloudflare's [R2 pricing rules](https://developers.cloudflare.com/r2/pricing/) include **10 GB-month of Standard storage**, **1 million Class A operations** and **10 million Class B operations** per month.
Cloudflare averages daily storage peaks over the billing period.
This allowance does not stop writes at 10 GB.
Deleting an upload later that day cannot erase the peak.
Keep all project buckets on Standard and count test data, metadata, old revisions and unrelated account usage.

### Size the data before uploading

Use decimal GB for the account budget.
One local measurement grouped the 146 C-DAC tuning rows by trial, removed empty fields and encoded compact sorted JSON.
The 130 groups used **140,182 bytes** before compression and **73,839 bytes** with one gzip stream per group at level 6.
This measures a ledger sample.
Measure the actual export and catalog during the pilot before setting a retention forecast.

| Planning example | Stored payload |
| --- | ---: |
| 10 runs/day for 365 days at 25 KiB compressed per run | 0.093 GB |
| 100 runs/day for 365 days at the same size | 0.934 GB |
| 10,000 historical runs at 100 KiB each | 1.024 GB |

These scenarios exclude index and metadata overhead.
Set an initial limit of 256 KiB compressed and 2 MiB decoded per run.
Quarantine larger files with a size breakdown.
Preserve all loads locally and review the format before accepting a larger record.
Keep assets in the Worker deployment.
Do not upload raw archives, per-request files, repeated reports or a second uncompressed detail.

### Enforce a ceiling before writing

1. Infrastructure allocates a project budget after checking every bucket.
   Use the smaller of this allocation and the remaining space below **8,000,000,000 bytes** after reserving other projects' maximum usage.
   The remaining 2 GB covers uncertainty and growth outside this project.
   If other writers have no agreed cap, coordinate the allocation first.
2. Track confirmed bytes in the publisher journal, including abandoned uploads.
   Reconcile with paginated object listings and [account analytics](https://developers.cloudflare.com/r2/platform/metrics-analytics/) for payload, metadata and operation counts.
   Use the larger current estimate, add pending immutable objects, index changes, rollback copies and a metadata margin.
   Give no credit for planned deletions.
   Reject writes on missing or stale accounting until reconciled.
3. Warn at 70% of the allocation.
   At 85%, pause backfills and run a cleanup preview.
   Refuse any batch that would exceed the ceiling.
   Keep pending exports on disk and continue serving the last catalog.
   A shared account requires equivalent controls for other writers to prevent overages.
   For example, if other projects reserve 3 GB and the allocation is 5 GB, a 4.9 GB project must reject a 0.2 GB batch even if cleanup is due tonight.
4. Check usage daily and before large imports.
   Track daily peaks, billing-period totals and projected operation counts.
   Count PUT and LIST as Class A, GET and HEAD as Class B.
   At 10,000 list views and 10,000 detail views per day the normal read path uses about **1.5 million Class B reads in 30 days** before retries and maintenance.
   Avoid polling and prefetching every detail.
   Warn at 70% of the available operation budget, suspend bulk work at 85% and enforce a conservative request budget at the edge before exhaustion.
   Include other applications and leave room for delayed metrics.
   If using [Workers Free](https://developers.cloudflare.com/workers/platform/limits/), budget 100,000 requests/day and 10 ms CPU per invocation, including requests routed through the Worker for authentication.

### Cleanup and recovery

| Data | Proposed retention and action |
| --- | --- |
| Current run details and indexes | Keep while referenced. No age-based expiration. Review the forecast monthly. |
| Old catalog roots | Keep 30 days under `rollback/` with a prefix-specific [R2 lifecycle rule](https://developers.cloudflare.com/r2/buckets/object-lifecycles/). Expiration can be delayed. |
| Superseded details, old pages and interrupted uploads | Weekly, find objects absent from the live root and every retained rollback root. Protect pending batches. Require at least seven days since creation and two consecutive unreferenced scans before deletion. |
| Pilot and staging data | Use synthetic records where possible. Expire disposable staging batches after seven days in a separate test bucket. Reset its test catalog with the batch. |
| Publisher and site queues | Remove acknowledged copies after 30 days only after checking the independent backup. Keep pending items. Alert on local disk pressure. |

Run cleanup in preview mode first.
Show counts, bytes and retention reasons per prefix.
Under the publisher lock, recheck the root generation and protected set before deleting the reviewed keys.
Abort on unknown schemas, changed roots, missing references or unresolved uploads.
Verify all surviving references and update the journal afterward.
Never apply a blanket expiration to the production bucket.

For a bad release, verify the previous root and its objects, then publish its contents as a new generation.
For a single bad run, withdraw its index entries while preserving newer runs.
Prevent rollback from reintroducing withdrawn data.
For sensitive material, block access immediately and purge affected content, rollback references and backup copies under the incident policy.
Rebuild a lost bucket from verified exports and the approved revision ledger.
If live history alone fills the allocation, pause and review compression or an explicit archive policy with the data owner.
Never silently drop older runs.

## Migration of existing results

**A partial backfill is feasible now.**
The inventory below covers this checkout on 23 December 2026 at base commit `fb0fa51`, including local ignored files.
It excludes remote-only directories and the contents of archives.
The VPN, jump host, live R2 account usage and effective site export permissions were outside this local review.
No source files were changed.
The counts describe overlapping evidence and cannot be added to obtain a run count.

| Source | Observed evidence | Import decision |
| --- | --- | --- |
| Local `results/` | 9,442 regular files, 495,047,146 bytes. Includes source copies, logs, media and test outputs. | Scan locally. Never sync the tree directly. |
| Run folders | 10 reports. Only two have `run.json` and both use the demo engine. None of the ten reports records a protocol version. | Exclude both demos. Review eight legacy reports for usable fields, including empty results and retries. |
| Workload JSON | 282 files with a top-level string `bench`, 263 distinct file hashes. 197 have version 1 run records, 11 version 2 and 74 neither. Seven other JSON files failed parsing. | Deduplicate copies, inspect nested aggregates separately and quarantine parse errors. A workload file can cover several loads. |
| C-DAC, 16 December | Local `cn14-sweep-*/metrics.json` and [tuning ledger](../reports/cdac-a100/data/cdac-tuning.csv) have 146 unique trial/load pairs across 130 trial labels. All pairs match on completed count, duration and rate within 0.000001. | First pilot. Match `ok` to `completed`, `wall_s` to `window_s` and `rate` to `rate`. Check GPU allocation, launch time, units and grouping before publication. |
| C-DAC, 15 December and earlier | The [run ledger](../reports/cdac-a100/data/cdac-runs.csv) has 96 rows. 59 match a source key in local `cdac-20261215-r1/current.json`. Of those, 43 also match the nested trial ID. | The nested file needs its own adapter. Verify the remaining matches against [site evidence](../reports/cdac-a100/reproduction.md) during an approved VPN session. |
| Intel B70 | 33 of 63 [run ledger](../reports/intel-b70/data/intel-runs.csv) rows resolve to 24 local files by exact source path under `intel-benchmark/`. The [serving ledger](../reports/intel-b70/data/intel-serving.csv) contains another 190 rows to reconcile. | Check trial, load, precision, timing definition and retries before accepting a path match. Collect missing exports through the jump host. One Intel-folder report selected C-DAC via `default_machine`. Hold it for review. |
| Adani L40S and Ryzen | Local L40S results include standalone summaries and a historical Adani report. The current registry omits Adani. No dedicated Ryzen folder was identified. | Check the [L40S report](../reports/adani-l40s/README.md) against native records. Preserve the historical machine and price source. Request a Ryzen inventory at the next site sync. |

### Backfill procedure

1. Run the proposed `python -m bench.publish inventory --root results --dry-run` locally and at each site.
   Inventory the actual configured result roots as well.
   Emit a private ledger of source fingerprints, evidence type, candidate IDs, sizes, sensitive fields, coverage and rejection reasons.
   Never execute archived scripts.
2. Prefer original terminal records, then native workload files, then verified aggregate ledgers.
   Assign each source measurement one disposition among imported, duplicate, excluded, unsupported, corrupt and awaiting evidence.
   Reconcile ledger totals by site, workload and date.
   Keep failed attempts distinct from copied evidence.
3. Preserve known parent IDs through a persistent mapping.
   For older records derive a deterministic UUID from the site namespace and reviewed original run identity.
   Use stable trial IDs and load IDs for joins.
   Without a trustworthy parent, publish a clearly labeled standalone historical trial only after review.
   Never merge by folder name, calendar day or similar metrics alone.
   Preserve this mapping when better evidence arrives so a correction replaces the same record.
4. Flag missing prices, ambiguous time zones, default machine fallbacks, unmatched counts and changed units.
   Keep unknown values null.
   Never run today's report against old files to manufacture past prices or selections.
   A verified ledger can supply missing aggregate values with explicit provenance.
5. Review the dry-run byte forecast, exclusions and one sample per domain with the site owner.
   Import an approved batch to staging, reconcile every row and repeat the same import.
   The second pass must create zero additional records and objects.
   Publish the approved batch, verify through the Worker and keep the original evidence intact.

## Implementation and execution order

**Rollout checklist**

The local pilot and container checks are complete.
The next stages are an Access-protected snapshot, a live site collection test and the R2 switch after activation.
Build and test the complete read path locally before provisioning production resources.
Keep the last working release available to operators while the existing React app changes in place.
The first release must support a new run, an interrupted transfer, a safe retry and a verified restore.
The historical import can continue in batches after launch.

### 1. Agree on the contract and protect existing behavior

The benchmark and data owners review the [decisions](#decisions-for-review) and [version 1 contract](#version-1-contract).
Confirm how to group runs, choose a primary model, charge measured attempts and handle unknown prices.
Record site export permissions, the Access group, the publisher owner and the R2 allocation before transferring real data.
Work with synthetic data while site permissions are pending.

Record the current release revision, CLI exit codes, selected loads, offline reports and nightly alert behavior.
Use these as regression checks.
Keep a private backup of the local database and configuration before changing a site.

### 2. Deliver one run end to end on a laptop

Treat each numbered change as a reviewable unit.
Paths for new modules are proposals.
The **Needs** column shows which changes can proceed independently.

| Change | Needs | Implementation | Completion test |
| --- | --- | --- | --- |
| 01 · Contract | Design review | Add versioned schemas for detail, catalog and read responses under `contracts/`. Add synthetic examples with expected values for each domain. | Python and JavaScript accept the same valid records and reject unknown fields, unsafe content and invalid counts. |
| 02 · Runner setup | Existing behavior recorded | Separate Python setup from `scripts/run_app.sh`. Update `scripts/nightly.sh` and the runner dependency list. | A clean CPU host runs the demo plan and nightly tests without starting a web server. Saved prices and alerts still work. |
| 03 · Offline export | 01 | Add `bench/publish/` with a CLI, native adapters, validation and deterministic compression. Share load selection with `bench/reporting/`. Start with one ASR load and one incomplete run. | Exporting the same evidence twice produces the same revision. No raw fields survive. Missing evidence stays unknown. |
| 04 · Local catalog | 01 | Implement the publisher journal, immutable detail objects, ordered pages, lookup partitions and conditional root replacement against a temporary directory. | A repeated batch adds nothing. A simulated crash before root replacement leaves the old catalog readable. |
| 05 · Worker reads | 01, 04 | Add the Worker under `web/worker/` and expose the two versioned read routes using the temporary catalog for tests. Keep local test storage and identity outside production configuration. | List and detail work from a catalog produced by 04. Invalid IDs, hidden revisions and write methods are denied. |
| 06 · Existing React app | 02, 03, 05 | Apply the [page changes](#page-changes) in `web/src/`. Connect the history list, detail, price control and two static tabs. Replace the demo build and update Vite, CI and the container together. | Run the local demonstration below with one production UI build. No GPU, FastAPI server or Cloudflare account is needed. |

Update [the Docker context](../../.dockerignore) in 01 and 03 as the schemas and export package land.
The current [Dockerfile](../../Dockerfile) copies only `web/` into its UI build stage.
In 06, move the UI build to CI so it can read the dataset README and machine registry.
Remove Node.js and Uvicorn startup from the new runner image.
Keep the frozen release for existing web hosts.
Test the resulting runner image with [the offline image check](../../tests/check_image.sh).

**First demonstration.**
Export one synthetic ASR run into a temporary inbox.
Publish it to the temporary catalog and open its detail from **Run results**.
Double the price, reset it and return to the list.
Publish a second, partial run and refresh the same browser tab.
Verify that the partial run appears first, the original link still works and the UI build did not change.
Stop the publisher and check both records again.
Production publication must reject both fixtures.

### 3. Complete the runner, transfer and storage work

After 01, the benchmark team can prepare the remaining workload fixtures while the web team works on the read path.
After 04, infrastructure can develop the R2 adapter and failure tests locally.
Use the same publisher and Worker interfaces for the local demonstration and staging.

| Change | Needs | Implementation | Completion test |
| --- | --- | --- | --- |
| 07 · All workloads | 02, 03 | Extend export to all five domains. Add run IDs, attempt windows, terminal records and ready files to `scripts/run_all.sh` and `app/plan_run.py`. Expose an explicit export command for standalone runs and retry. | Test completed, partial, failed, cancelled, repeated and interrupted runs. An export failure preserves the run exit code. Retrying requires no inference. |
| 08 · Collection | 04, 07 | Implement `collect`, `publish --pending`, `sync` and `status` for local folders and SSH site profiles. Persist checksums, receipts and pending work. | Disconnect mid-file and after publication. Resume without duplicate rows. Publish with the source offline and acknowledge on reconnect. |
| 09 · R2 and retention | 04, 05 | Add signed reads, conditional writes, storage accounting, budget checks, cleanup preview, withdrawal and restore. Prepare staging configuration for separate credentials and Access. | Simulate quota exhaustion, a lost response, concurrent root updates and stale accounting. No upload crosses the configured ceiling. A cleanup preview protects all referenced objects. |
| 10 · Complete UI | 06, 07 | Implement all domain columns, coverage labels, repeat selection, navigation and registry fields. Replace remaining obsolete browser tests. | Check all five mockups, including keyboard and mobile use. Test zero price, missing scores, IST, stale responses and two pages of results. |
| 11 · Historical importer | 03, 04 | Add `inventory --dry-run`, persistent source mapping and the C-DAC ledger adapter. Extend it to Intel and Adani after reviewing each source format. | Reconcile 146 C-DAC loads across 130 trial labels. Check `az44` against the [cost example](#gpu-time-run-cost-and-unit-cost). Report every excluded or unresolved source. |

### 4. Prove the release in staging

Complete 01–10 and the C-DAC part of 11 before the real-data pilot.
Infrastructure and the publisher run these checks in order.

1. Measure current account usage and reserve space for staging and production together.
   Configure the private staging bucket, credentials, Access policy and lifecycle rules.
   Initialize an empty catalog and deploy the Worker and UI before enabling uploads.
2. Load synthetic records in isolated staging.
   Verify access denial, page boundaries, read counts, CPU use and blocked writes.
   Exercise the [cleanup and recovery procedure](#cleanup-and-recovery) against disposable data.
   Restore into an empty test bucket and compare every referenced digest.
3. Start with a clean staging catalog and import the approved C-DAC sample.
   Reconcile measurements and run grouping separately.
   Reimport the batch and require zero new objects.
   Record compressed bytes, index overhead, operation counts and projected monthly growth.
4. Site operators test C-DAC through the VPN, Intel through the jump host and a direct or offline handoff.
   Confirm the catalog remains readable after disconnection.
   For an unavailable site, record the gap and defer that site's activation.
5. Run one complete scheduled benchmark on the pilot host.
   Verify local reservations, alerts, terminal export, receipt and dashboard totals.
   Confirm that no second web process or manual file editing was necessary.

### 5. Release and migrate in batches

| Order | Owner | Action and evidence required to continue |
| --- | --- | --- |
| 1 | Infrastructure | Create the private production bucket and empty root. Deploy the tested Worker and UI release with production settings. Confirm authenticated access and denied writes before publishing data. |
| 2 | Publisher | Publish one approved recent run. Verify its revision, detail, recorded price, totals and backup. Confirm visibility within one minute of publication. |
| 3 | Site operators | Enable regular collection for verified sites one at a time. Check receipts and pending age after the next cycle. Leave disconnected sites queued. |
| 4 | Data owners | Backfill C-DAC, Intel, then Adani and any recovered Ryzen runs. Apply the [backfill procedure](#backfill-procedure) and budget check to every batch. Record unresolved sources without blocking new runs. |
| 5 | Maintainers | Complete the [single-app cutover](#retire-the-local-server-without-breaking-runs) on each verified site. Retire web-only Python routes, launcher and dependencies after the last site switches. Update operator instructions and check the next nightly cycle. |

**Stop and recover.**
If access control fails, block the hostname and suspend publication.
If counts, prices or checksums differ, stop the affected batch and preserve its inputs.
Restore the last verified catalog or withdraw the affected records.
If the UI fails, redeploy the previous compatible release.
For a first deployment, keep operators on the frozen local release until the pilot passes.
If storage accounting fails, leave new exports queued and serve the last verified generation.
Resume only after repeating the failed check and reconciling receipts.

### Verification before release

Run these existing checks from the repository root in a prepared environment.
Add the new contract, publisher and local Worker tests to the Python and npm test suites as their modules land.
The image check uses committed files from `HEAD`.

```bash
python -m unittest discover -s tests
bash tests/test_end_to_end.sh
(cd web && npm ci && npm test && npm run build)
bash tests/check_image.sh
```

Update [the existing CPU checks](../../.github/workflows/benchmark.yml) to build the UI once and test that artifact against the local Worker.
Check that the three tabs work without FastAPI and that browsing issues only the two allowed types of data request.
Verify that price edits cause no requests and that a delayed response for run A cannot overwrite run B.
Replace obsolete web and demo tests with schema, export, import, price and route tests.
Retain CLI, scheduling and nightly alert coverage.
Use synthetic data in CI.
Keep production credentials out of pull request jobs.
Test with a separate R2 bucket for actual conditional writes, read-only permissions and lifecycle behavior.

Before launch, verify that unauthenticated access, alternate hostnames, raw keys, write methods and revoked IDs cannot return data.
Check that list requests use two R2 reads and detail requests use three under normal conditions.
Measure CPU, object sizes, operation counts and catalog growth with a simulated year of runs.
Target visibility within one minute of a successful publish without a redeploy.
Test a 30-day rollback window, interrupted cleanup and a restore to an empty bucket.
Record the first pilot's storage projection and remaining migration gaps in the review.
