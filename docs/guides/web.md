# Read-only benchmark dashboard

Use the same React app locally and on Cloudflare.
Run benchmarks on the GPU machines from the command line.
The dashboard has no run controls, credentials for the machines or route to a job server.
Keep the old local job database for scheduled runs and alerts.

| Mode | Where results live | When new results appear |
| --- | --- | --- |
| Local Worker with mock R2 | Persistent Wrangler storage on this computer | Refresh after a mock sync |
| Local | Private directory on the publisher | Refresh after publication with `scripts/run_app.sh` running |
| Worker snapshot | Verified aggregate files in the Worker release | Rebuild and deploy after publication |
| Worker with R2 | Private Standard bucket | Refresh after publication |

## Run the complete local Cloudflare stack

Use Node 22.19 or later and uv.
From the repository root, run the following command.

```bash
BENCH_PORT=8000 scripts/run_local_cloudflare.sh
```

Open [Run results](http://127.0.0.1:8000/#/results).
If you omit `BENCH_PORT`, use [port 8787](http://127.0.0.1:8787/#/results).
The launcher prepares missing dependencies, builds the same React app, starts Wrangler and initializes an empty bucket.
It copies the current verified local catalog when available.
Otherwise it loads the three reviewed C-DAC and Intel ledgers, which contain 326 records.
The original private Adani folder brought the pilot to 327.
The [expanded local catalog](../reference/r2-dashboard.md#hosted-release-options) includes 218 additional historical entries from private archives.
A fresh checkout needs a copy of that verified catalog or the private exports to show all 545 entries.
Stop with Ctrl-C and use the same command to resume.
Existing mock data takes precedence over the original import.

Use a second terminal from the repository root.

```bash
source .venv/bin/activate
python -m bench.publish --mock-r2 status
python -m bench.publish --mock-r2 verify
python -m bench.publish --mock-r2 cleanup
```

To publish another finished run, supply a directory of sealed exports.
Use the site ID that matches the files.

```bash
python -m bench.publish --mock-r2 sync --site cdac --source /private/path/to/ready
```

Refresh the open tab.
There is no rebuild for new measurements.
For a VPN handoff, use `--mock-r2 collect` while connected and `--mock-r2 publish --pending` after disconnecting.
Keep `--mock-r2` before the subcommand for all operations against this bucket.
It places profiles, receipts, the simulated budget and persistent state under `.bench-publish/mock-r2/`.
Changing `BENCH_PUBLISH_HOME` changes the parent directory.
Keep the mock state separate from a live bucket.
Mock receipts identify the target as `simulation` and cannot confirm a production backup.

Wrangler uses [local R2 simulation](https://developers.cloudflare.com/r2/local-development/) with an experimental S3 endpoint.
The publisher signs requests with temporary local credentials.
The development Worker reads the same bucket through a binding.
No Cloudflare account, real bucket or production key is necessary.
Keep Wrangler on loopback.
The simulator exposes development endpoints and has no Access login.
Never tunnel this port, publish the temporary configuration or deploy the mock entry point.
Production uses `web/worker/index.js`, checks the hostname and Access token, and signs reads with separate credentials.

### Verify the integration

With the publisher environment active, use a separate temporary bucket for tests.

```bash
(cd web && npm ci && npm test && npm run check:worker)
python -m unittest discover -s tests -p check_mock_r2.py
```

The integration checks start their own Wrangler processes.
They test fresh initialization, offline handoff, read-only browsing, quota refusal, lost responses, restore, withdrawal, and repeat import.
Set `BENCH_DEMO_RUN` to a completed local CPU demo directory to include that record in the disposable test.
Do not use a live result directory for this option.

## Preview without a Cloudflare account

From the repository root, use Python 3.13 and Node 22.19 or later.
If the repository already has a virtual environment, skip the first command.

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements-publish.txt
python -m bench.publish import-ledger docs/reports/cdac-a100/data/cdac-tuning.csv --dry-run
python -m bench.publish import-ledger docs/reports/cdac-a100/data/cdac-tuning.csv
python -m bench.publish publish --pending
python -m bench.publish verify
scripts/run_app.sh
```

Open [the local dashboard](http://127.0.0.1:8000/#/results).
Keep the preview on loopback because it has no login.
Use `BENCH_PORT` to select another local port.
The launcher rebuilds `web/dist` and reads the current local catalog.
Use `python -m bench.publish publish --pending` with an empty queue to initialize a blank catalog.

## Explore and compare results

**Run results** opens on [Charts](#compare-models-across-hardware).
Select [All runs](http://127.0.0.1:8000/#/results?view=all) to see ten entries per page, newest first.
Use **Next**, **Previous** or the page selector.
Search across the full catalog by run ID, machine, workload, model or dataset.
Use **More filters** for source, dataset, inclusive IST dates, load type, load, GPU count and measurement limits.
Choose a workload before you set a throughput limit because throughput units vary.
Enter error limits as percentages and p95 latency in seconds.
All load filters must match one measurement.
Missing values fail a numeric filter.

Each row shows one matching measurement.
The app prefers a selected load from the reported repeat, then the first matching measured load.
A plus sign shows how many other entries match in the same run.
Open **Preview** to inspect all loads and repeats.
Use the arrows to browse the filtered list and **Add to comparison** to select the current load.
Press Escape to close the preview.

**Best runs** shows the best observed value in each group with at least two distinct qualifying runs.
Choose the highest throughput or the lowest latency, first response time, time per output token, error rate or unit cost.
Select the run count to see the full ranking.
Select **Compare pair** to compare the top two with the second as the baseline.
For example, open [ASR at 32 clients](http://127.0.0.1:8000/#/results?view=best&domain=asr&axis=clients&load=32) with the pilot catalog.

- Groups match workload, model, dataset, mode, GPU count, load type and load.
  Recorded model revisions and protocol IDs must also match.
  Machines can differ.
- Only the reported repeat contributes to rankings.
  The app excludes demos, partial runs, known failures, shortfalls in completed requests, token estimates, missing group labels and missing metric values.
  Unit cost requires a recorded price.
  Equal values keep the newest run first.
- Historical groups can lack a final status or detailed protocol.
  Their rankings show observations only.
  Filter by **Complete** to require a recorded successful status.

Select two to four runs across pages or filters and choose **Compare**.
Use **Set baseline** to move a run to the first column.
The percentage is the change from that baseline.
Different settings, unavailable values and a zero baseline suppress the percentage.
The comparison can still show raw measurements.
Filters, selections and comparisons stay in the URL.
A withdrawn or revised measurement cannot silently replace a saved comparison.

To upgrade an older catalog, check the pending queue and run `python -m bench.publish publish --pending`.
The first upgrade reads each detail once to build the compressed measurement index.
Rebuild any static snapshot after the upgrade.
The local Cloudflare launcher upgrades its simulated bucket on startup.

### Compare models across hardware

Open [Charts](http://127.0.0.1:8000/#/results?view=charts) under **Run results**.
Each plot shows one model and workload across the filtered catalog.
The default view groups throughput by hardware.
Points spread horizontally within a hardware column to make overlapping observations visible.
Their height shows the measured value.
A hollow marker indicates a partial run.
The chart omits missing values and token estimates.
A plot marked **log scale** uses equal distances for equal ratios.

- Select **Focus** to expand a model and workload.
  Filter by dataset, GPU count and load for a closer comparison.
- Change the X axis to **Latency p95** for a scatterplot or **Date (IST)** for a timeline.
  The load axis separates clients, workers, batches and other load types.
- Hover over a point for values or select it to preview the exact load.
  With the keyboard, use Tab to focus a plot, the arrow keys to move and Enter to open a preview.
  Use **Add to comparison** to compare up to four runs.
- **Compare matched** selects one eligible observation per machine for a shared configuration using the Best runs criteria.
  If no configuration matches, **Compare peaks** or **Compare lows** shows the best eligible Y value per machine for a common dataset.
  These observations can differ in load, GPU count or protocol.
  Check the hardware and load rows before you interpret the result.

## Inspect a run

Open a record to inspect measured GPU time, costs, repeats and per-load metrics.
A price edit applies only to the open view.
A dash means that the inputs are insufficient.
A date without a time has day precision.
Historical entries can represent trial groups from a ledger.
Use **Machines** for configured hardware and **Benchmark data** for input definitions.

## Run on a site

Follow the [setup guide](getting-started.md) to prepare the hardware.
Refresh the benchmark environment with `scripts/00_prep_machine.sh` for shell sweeps.
For plans, set up the Python runner once.

```bash
source scripts/env.sh
scripts/setup_runner.sh
export BENCH_OUTBOX="$HOME/.bench-publish/ready"
"$VENVS/app/bin/python" -m app.plan_run plans/quick.yaml --machine cdac
# Alternatively, run a shell sweep.
MACHINE=cdac QUICK=1 scripts/run_all.sh
```

Use the actual site ID.
The runner assigns a UUID before the run.
It writes a compressed aggregate to the outbox after the run ends.
Keep logs, inputs, model output and request traces on site.
Demo plans do not enter the automatic queue.
If export fails, correct the cause and retry with `python -m bench.publish export RUN_DIRECTORY`.
After a hard stop, confirm that all writers have stopped before using `python -m bench.publish finish RUN_DIRECTORY --state failed`.

## Collect and publish

Keep one publisher computer and one private state directory per target.
The default local state is `.bench-publish/` in the checkout.
Set `BENCH_PUBLISH_HOME` to use an absolute path on private storage.
Back up this directory separately.
Keep cloud credentials out of site configuration.

For SSH, install rsync at both ends.
Use verified host keys and configure the jump host under the existing Intel SSH alias.
Save the site aliases and absolute outbox paths in `.bench-publish/sites.json`.
Replace the example values with paths approved for export.

```json
{
  "intel": "intel-proximal:/approved/outbox",
  "cdac": "cdac:/approved/outbox"
}
```

```bash
# Intel through the jump host
python -m bench.publish sync --site intel
# C-DAC while connected to the VPN
python -m bench.publish collect --site cdac
# After disconnecting
python -m bench.publish publish --pending --dry-run
python -m bench.publish publish --pending
python -m bench.publish status
python -m bench.publish verify
```

For an approved offline transfer, use `sync --site cdac --source /private/path/to/ready`.
Only transfer the ready files.
A sync publishes the entire pending batch.
A dry run of publication leaves that batch on disk.
A receipt records successful catalog publication on this computer.
It does not confirm a Worker deployment.
On an approved writable site, add `--return-receipts` to the next `collect` or `sync`.
It copies prior receipts for verified files into `.receipts/` inside the ready directory.
Use ordinary collection for a read-only site.
Inspect `rejected/` under the target state directory after a validation failure.
For ledger imports, `sources/` records the file hash, source line numbers, assigned IDs and exclusions.
Collection leaves the remote originals in place.
Check the backup and release before clearing site files under the site's retention policy.

## Import older results

Run `python -m bench.publish inventory --root results --dry-run` to count candidate files.
Review the machine, completion status, price source, devices and duplicates before importing.
Use the same stable key for each retry of a historical folder.

```bash
python -m bench.publish import-ledger docs/reports/cdac-a100/data/cdac-runs.csv
python -m bench.publish import-ledger docs/reports/intel-b70/data/intel-serving.csv
python -m bench.publish export results/final-run-all-20261203/adani \
  --machine adani --legacy-key adani-20261203 --media-gpus 1 --outbox .bench-publish/pending
python -m bench.publish publish --pending
python -m bench.publish verify
```

The Adani command requires the private folder on the publisher.
Run it only if available.
Together with the C-DAC tuning pilot, these inputs produced 327 historical entries with 429 measured loads.
The C-DAC run ledger excluded 16 rows.
Do not load the entire Intel run ledger on top of the expanded catalog.
Several Gemma and media measurements are already present.
Use the private source mapping to check any remaining candidates before import.
An exact replay is safe.
For a correction, isolate one pending revision, compare it with the saved original and use `publish --expected PREVIOUS_DIGEST`.

## Release a snapshot without R2

Create a Cloudflare Access self-hosted application on a dedicated hostname in the team's zone.
Allow only the intended group.
Keep the hostname behind Access for every path.
Copy `web/wrangler.jsonc` to the ignored `web/wrangler.local.json`.
Keep the Worker entry point, asset binding, `run_worker_first` and disabled preview routes.
Add these top-level settings, replacing the example values and the existing `vars` section.

```json
{
  "routes": [{"pattern": "bench.example.org", "custom_domain": true}],
  "vars": {
    "STORAGE": "snapshot",
    "ACCESS_HOST": "bench.example.org",
    "ACCESS_TEAM": "team-slug",
    "ACCESS_AUD": "application-audience"
  }
}
```

Set `ACCESS_HOST` to the exact hostname from the route.
Use the team slug without the domain suffix.
The Worker checks the [Access JWT](https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/authorization-cookie/validating-json/) before it serves the app or data.
Missing configuration denies access.
Use an authenticated deployment account scoped to the intended zone and Worker.

```bash
cd web
npm ci
npm test
npm run snapshot
npx wrangler deploy --dry-run --config wrangler.local.json
# After checking the release and destination
npx wrangler deploy --config wrangler.local.json
```

Each update requires a fresh `npm run snapshot` and deployment.
Run the snapshot command last because a normal build clears the catalog from `dist`.
It verifies the current release, rejects demo records and caps the catalog at 19,500 referenced objects.
Allow space for the UI within the [Workers asset limits](https://developers.cloudflare.com/workers/static-assets/platform/limits/).
Use only the [Worker asset binding](https://developers.cloudflare.com/workers/static-assets/binding/).
Serving the build directory from a public static host would expose the catalog.
Check that anonymous requests require Access, authenticated reads work, writes return 405 and direct `/_catalog/` requests return 404.
Compare the displayed count and a sample detail with the local release.
Withdrawals need a new deployment.
Check prior releases before rollback because they can contain withdrawn data.

## Switch to R2 after activation

Keep the bucket private.
Use separate bucket-scoped read/write credentials for the publisher and read-only credentials for the Worker.
Set `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` in the publisher's protected environment.
Use a new state directory, for example `.bench-publish/r2`.
Pause publication while copying a verified local catalog.

Review the account's [storage and request allowances](https://developers.cloudflare.com/r2/pricing/) before writes.
Create `.bench-publish/r2/budget.json` with the following fields.

| Field | Value |
| --- | --- |
| `bucket` | Exact bucket name |
| `checked_at` | UTC Unix seconds at the last usage check, valid for 24 hours |
| `limit_bytes` | Project allocation in bytes |
| `other_reserved_bytes` | Current use and expected growth in other buckets |
| `operations_fraction` | Greater of the fractions of the monthly Class A and Class B allowances used |

The publisher limits projected storage to the lesser of the project allocation and 8,000,000,000 bytes less the other reservation.
It adds 1 KiB per object for planning.
It warns at 70%, blocks backfills at 85% and blocks writes when the recorded request fraction reaches 85%.
The manual check cannot guarantee a zero bill.
Reader requests, full verification and other account activity also use the allowance.

```bash
# From the repository root, with R2_BUCKET set to the private bucket name
python -m bench.publish --home .bench-publish/r2 --bucket "$R2_BUCKET" seed .bench-publish/catalog --dry-run
python -m bench.publish --home .bench-publish/r2 --bucket "$R2_BUCKET" seed .bench-publish/catalog
python -m bench.publish --home .bench-publish/r2 --bucket "$R2_BUCKET" verify
```

Seeding preserves the active generation, IDs and withdrawal list.
It omits rollback files and refuses to overwrite another release.
Keep the original backup.
Copy the site configuration to the R2 state directory.
Reconcile receipts before replaying old queues that contain corrections or withdrawals.
Use the same global `--home` and `--bucket` arguments for subsequent R2 commands.

Set `STORAGE` to `r2` and add `R2_ACCOUNT_ID` and `R2_BUCKET` to the Worker variables.
Set the Worker's own `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` with `npx wrangler secret put NAME --config wrangler.local.json`.
Never put secret values in the configuration.
Run `npm run build` in `web/` to remove the snapshot before deploying with the same configuration.
Repeat the Access checks and compare the results with the source.
After the switch, only UI or configuration changes need a new deployment.

## Recovery and cleanup

Use `status` to check pending files, site contacts, published count and object bytes.
Run `verify` before recovery.
Use `withdraw RUN_UUID` to remove an entry from the active catalog.
Use `restore GENERATION` to recover a previous release while preserving withdrawals.
Pause other publishers during maintenance.
Keep backups on separate private storage.

Run `cleanup` to preview unreferenced objects and inspect `cleanup.json` in the publisher directory.
Run `cleanup --apply` only after checking the proposed deletions.
The command checks the current generation and candidate list again.
It protects the active release and rollback roots younger than 30 days.
Unreferenced data must be at least seven days old.
If live data fills the allocation, pause new imports.
Never apply a blanket age rule to current details.

## Tutor quality: the judge model

Set `judge: true` in the plan and configure `JUDGE_BASE_URL`, `JUDGE_MODEL` and any required `JUDGE_API_KEY` on the runner.
Provide test conversations in `$INPUTS/tutor_judge/conversations.jsonl`.
The rubric in `config/judge.yaml` is a draft.
Keep conversations and responses private.
The demo engine skips judging.

## Nightly run with alerts

Run `scripts/setup_runner.sh` before scheduling `scripts/nightly.sh`.
Use the same runner identity, `BENCH_MACHINE`, `BENCH_RESULTS`, `BENCH_DB` and `BENCH_OUTBOX` on each invocation.
Keep `BENCH_ALERT_WEBHOOK` in the protected runner environment.
Without a webhook the script logs alerts locally.
Review `nightly` and the quality floors in `config/spec.yaml`.

```cron
0 1 * * * cd /path/to/proximal-benchmarking && DATA_ROOT=/data scripts/nightly.sh >> /data/tokenfactory/nightly.log 2>&1
```

The dashboard shows a terminal result only after collection and publication.
See the [architecture and rollout plan](../reference/r2-dashboard.md) for the remaining site checks.
