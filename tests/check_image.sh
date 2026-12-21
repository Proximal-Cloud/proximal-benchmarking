#!/usr/bin/env bash
# Use an isolated context. Never create dummy secrets in the checkout.
set -euo pipefail
context=$(mktemp -d)
git archive HEAD | tar -x -C "$context"
mkdir -p "$context"/{bench-inputs,results}
for file in .env .runtime config/local.yaml config/credentials.json web/.env.production app/secret.py bench-inputs/private.json results/session.json; do
  echo context-test-sentinel > "$context/$file"
done
docker build --output "type=local,dest=$context/export" -f - "$context" <<'DOCKER'
FROM scratch
COPY . /
DOCKER
if grep -r -l context-test-sentinel "$context/export" --exclude=check_image.sh; then
  echo "A private file entered the Docker context" >&2
  exit 1
fi
test -f "$context/export/tests/fixtures/asr.json"
image=$(docker build -q "$context")
docker run --rm --network none "$image" python -m app.plan_run plans/demo.yaml
