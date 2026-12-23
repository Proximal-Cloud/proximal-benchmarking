# Read-only benchmark dashboard

Use the same React app locally and on Cloudflare.
Run benchmarks on the GPU machines from the command line.
The dashboard has no run controls, credentials for the machines or route to a job server.
Keep the old local job database for scheduled runs and alerts.

| Mode | Where results live | When new results appear |
| --- | --- | --- |
| Local | Private directory on the publisher | Refresh after publication with `scripts/run_app.sh` running |
| Worker snapshot | Verified aggregate files in the Worker release | Rebuild and deploy after publication |
| Worker with R2 | Private Standard bucket | Refresh after publication |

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

**Run results** lists ten entries per page.
Use **Older** or **Newer** to change pages.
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
Keep the Intel run ledger separate until overlapping sources and machine assignments are reconciled.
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
    "ACCESS_TEAM": "team-slug",
    "ACCESS_AUD": "application-audience"
  }
}
```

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
