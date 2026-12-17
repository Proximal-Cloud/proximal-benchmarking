#!/usr/bin/env bash
# Nightly benchmark run with alerts (see app/nightly.py).
#
#   scripts/nightly.sh                    # runs the plan named under `nightly:` in config/spec.yaml
#   scripts/nightly.sh plans/quick.yaml   # another plan
#
# Schedule it with cron on the benchmark server, for example at 01:00 every night:
#   0 1 * * *  cd /path/to/proximal-benchmarking && DATA_ROOT=/data scripts/nightly.sh >> /data/tokenfactory/nightly.log 2>&1
#
# BENCH_ALERT_WEBHOOK   incoming-webhook address of the alert channel. It is a secret: set it
#                       in the server's environment (for example in the crontab), not in this repo.
# BENCH_MACHINE / BENCH_RESULTS / BENCH_DB   as for scripts/run_app.sh; use the same values, and the
#                       same OS user, so the web app lists the run while it is going, holds its
#                       GPUs in the queue and can cancel it.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
APP_ENV=${APP_ENV:-$VENVS/app}
[ -x "$APP_ENV/bin/python" ] || { echo "!! no app environment in $APP_ENV: start scripts/run_app.sh once first"; exit 2; }
exec "$APP_ENV/bin/python" -m app.nightly "$@"
