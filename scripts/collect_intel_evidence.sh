#!/usr/bin/env bash
# Package the Intel XPU evidence for a vendor escalation. Run this on the Intel
# machine, from the repo checkout, right after a fault:
#
#   scripts/collect_intel_evidence.sh
#   scripts/collect_intel_evidence.sh --since "2026-11-23 12:40" --until "2026-11-23 15:30"
#   scripts/collect_intel_evidence.sh --runs results/intel-benchmark
#   scripts/collect_intel_evidence.sh --artifacts-only --host b70-ws-6 --runs results/intel-benchmark
#
# It writes results/intel-evidence-<host>-<UTC>.tar.gz plus a .sha256 file.
# --artifacts-only packages the saved runs and dumps without reading the live
# machine, for a package built on another host.
# Root-only reads are skipped when
# `sudo -n` is not available. Re-run those parts by hand if they are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

SINCE=""; UNTIL=""; RUNS=""; HOST=""; ARTIFACTS_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --since) SINCE=${2:?--since needs a value}; shift 2 ;;
    --until) UNTIL=${2:?--until needs a value}; shift 2 ;;
    --runs)  RUNS=${2:?--runs needs a directory}; shift 2 ;;
    --host)  HOST=${2:?--host needs a name}; shift 2 ;;
    --artifacts-only) ARTIFACTS_ONLY=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (try --help)"; exit 2 ;;
  esac
done

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
HOST=${HOST:-$(hostname -s)}
OUT="results/intel-evidence-$HOST-$STAMP"
[[ "$HOST" =~ ^[a-zA-Z0-9._-]+$ ]] || { echo "Invalid host label: $HOST" >&2; exit 2; }
if [ -n "$RUNS" ]; then
  RUNS=$(cd "$RUNS" && pwd -P) || exit 2
fi
mkdir -p results
mkdir "$OUT"
mkdir "$OUT"/{01-kernel,02-dumps,03-xpu,04-stack,05-host,06-runs}
: > "$OUT/00-collection.log"

cap() { # cap <file> <command...>  (a failing command is noted, not fatal)
  local f=$1; shift
  printf '%s: %s\n' "$f" "$*" >> "$OUT/00-collection.log"
  "$@" > "$OUT/$f" 2>&1 || echo "!! failed: $* (see $f)" >> "$OUT/00-collection.log"
}

have_sudo() { sudo -n true 2>/dev/null; }

cap_sudo() { # cap_sudo <file> <command...>
  local f=$1; shift
  if [ "$(id -u)" = 0 ]; then cap "$f" "$@"
  elif have_sudo; then cap "$f" sudo -n "$@"
  else { echo "skipped: needs passwordless sudo"; echo "\$ sudo $*"; } > "$OUT/$f"
       echo "!! skipped (no passwordless sudo): sudo $*" >> "$OUT/00-collection.log"
  fi
}

cat > "$OUT/00-README.txt" <<'EOF'
Intel XPU evidence package

00-summary.txt   what happened; fill in the blank lines before sending
01-kernel/       kernel log, boot log window, cmdline, IOMMU and xe messages
02-dumps/        Xe devcoredumps, text format as the kernel writes them
03-xpu/          xpu-smi version, discovery (text and JSON), stats, card map
04-stack/        OS, xe module and firmware, dpkg, Python stack, container digests
05-host/         CPU, memory, swap, BIOS and board (dmidecode)
06-runs/         benchmark logs and metrics from the --runs directory

00-collection.log records the capture commands.
The devcoredump in 02-dumps/ is the file the kernel names in its log line:
  Check your /sys/class/drm/cardN/device/devcoredump/data
EOF

{
  echo "Intel XPU evidence package"
  echo "collected: $STAMP (UTC) on $HOST"
  echo "repo: $(git rev-parse --short HEAD 2>/dev/null || echo '-') on $(git branch --show-current 2>/dev/null || echo '-')"
  if [ "$ARTIFACTS_ONLY" = 1 ]; then
    echo "Mode: saved artifacts only. See 00-missing-live-captures.txt."
  else
    echo "kernel: $(uname -sr)"
  fi
  echo
  echo "Fill in before sending:"
  echo "  Symptom:"
  echo "  Repro command:"
  echo "  Expected:"
  echo "  Actual:"
} > "$OUT/00-summary.txt"

if [ "$ARTIFACTS_ONLY" = 1 ]; then
  cat > "$OUT/00-missing-live-captures.txt" <<'EOF'
This package was built from saved artifacts only. These captures were not
taken, and need the Intel machine:

  01-kernel/  journalctl -k -b --no-pager -o short-precise
  03-xpu/     xpu-smi --version; xpu-smi discovery -j; xpu-smi discovery; xpu-smi stats
  04-stack/   modinfo xe; dpkg -l | grep -Ei 'linux-firmware|intel|level-zero|oneapi';
              lspci -vv; Python stack versions; docker image digests
  05-host/    free -h; swapon --show; lscpu; dmidecode -t system -t bios -t baseboard

To add them, run on that machine:
  scripts/collect_intel_evidence.sh --host <host> --runs results/intel-benchmark
EOF
  echo "artifacts-only: live captures skipped, see 00-missing-live-captures.txt" >> "$OUT/00-collection.log"
fi

# ---------------------------------------------------------------- 01 kernel
if [ "$ARTIFACTS_ONLY" = 0 ]; then
  cap 01-kernel/uname.txt uname -a
  cap 01-kernel/os-release.txt cat /etc/os-release
  cap 01-kernel/cmdline.txt cat /proc/cmdline
  cap 01-kernel/dmesg-full.log journalctl -k -b --no-pager -o short-precise
  cap 01-kernel/dmesg-tail.log dmesg
  grep -iE 'DMAR|IOMMU|xe [0-9a-f]{4}:|coredump|Engine reset|Timedout job|CAT error' \
    "$OUT/01-kernel/dmesg-full.log" > "$OUT/01-kernel/gpu-faults.log" 2>/dev/null || true
  if [ -n "$SINCE" ]; then
    args=(--since "$SINCE" --no-pager -o short-precise)
    [ -n "$UNTIL" ] && args+=(--until "$UNTIL")
    cap 01-kernel/kernel-window.log journalctl -k "${args[@]}"
  fi
  cap 01-kernel/xe-modinfo.txt modinfo xe
fi

# ---------------------------------------------------------------- 02 dumps
# A devcoredump is deleted after the kernel timeout (5 minutes by default),
# so copy it as soon as the log line appears.
if [ "$ARTIFACTS_ONLY" = 0 ]; then
  for d in /sys/class/drm/card[0-9]*/device/devcoredump/data; do
    [ -e "$d" ] || continue
    card=$(echo "$d" | sed -E 's#.*/(card[0-9]+)/.*#\1#')
    if { if [ -r "$d" ]; then cat "$d"; else sudo -n cat "$d"; fi; } > "$OUT/02-dumps/$card-xe.txt" 2>/dev/null && [ -s "$OUT/02-dumps/$card-xe.txt" ]; then
      gzip -f "$OUT/02-dumps/$card-xe.txt"
      echo "== live dump: $card" >> "$OUT/00-collection.log"
    else
      rm -f "$OUT/02-dumps/$card-xe.txt"
      echo "!! live dump not copied (needs sudo): $d" >> "$OUT/00-collection.log"
    fi
  done
fi
# Dumps saved earlier, next to the run that produced them.
while IFS= read -r -d '' f; do
  dest="$OUT/02-dumps/${f#results/}"
  mkdir -p "$(dirname "$dest")"
  cp -p "$f" "$dest"
done < <(find results \( -name 'intel-evidence-*' -prune \) -o \
  \( -type f \( -name '*-xe.txt' -o -name '*-xe.txt.gz' \) -print0 \) 2>/dev/null)

# ---------------------------------------------------------------- 03 xpu-smi
if [ "$ARTIFACTS_ONLY" = 0 ]; then
  cap 03-xpu/xpu-smi-version.txt sh -c 'xpu-smi --version || xpu-smi -v'
  cap 03-xpu/xpu-smi-discovery.json xpu-smi discovery -j
  cap 03-xpu/xpu-smi-discovery.txt xpu-smi discovery
  cap 03-xpu/xpu-smi-stats.txt xpu-smi stats
  {
    for d in /sys/class/drm/card[0-9]*; do
      [ -e "$d/device" ] || continue
      printf '%s -> %s  PCI ID %s  driver %s\n' \
        "$(basename "$d")" "$(basename "$(readlink -f "$d/device")")" \
        "$(cat "$d/device/device" 2>/dev/null)" "$(basename "$(readlink -f "$d/device/driver")" 2>/dev/null)"
    done
  } > "$OUT/03-xpu/card-map.txt"
fi

# ---------------------------------------------------------------- 04 stack
if [ "$ARTIFACTS_ONLY" = 0 ]; then
  cap 04-stack/module-params.txt sh -c 'for p in /sys/module/xe/parameters/*; do [ -e "$p" ] && echo "$(basename "$p")=$(cat "$p")"; done'
  cap 04-stack/dpkg-intel.txt sh -c "dpkg -l | grep -Ei 'linux-firmware|intel|level-zero|levelzero|oneapi|ocloc|igc'"
  cap 04-stack/lspci.txt lspci -nnk
  cap 04-stack/lspci-vv.txt lspci -vv
  cap 04-stack/docker-images.txt sh -c 'docker image ls --digests'
  if [ -x "$VENVS/vllm/bin/python" ]; then
    cap 04-stack/python-stack.txt "$VENVS/vllm/bin/python" -c '
import platform, torch
print("python", platform.python_version())
print("torch", torch.__version__)
print("torch.version.xpu", getattr(torch.version, "xpu", None))
print("torch.xpu.device_count", torch.xpu.device_count() if hasattr(torch, "xpu") else "n/a")
for m in ("vllm", "intel_extension_for_pytorch", "oneccl_bindings_for_pytorch"):
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "not importable:", type(e).__name__)
'
    cap 04-stack/python-packages.txt "$VENVS/vllm/bin/python" -m pip list --format=freeze
  fi
  cap 04-stack/firmware.txt sh -c 'ls -l /lib/firmware/xe/ 2>/dev/null | head -40'
fi

# ---------------------------------------------------------------- 05 host
if [ "$ARTIFACTS_ONLY" = 0 ]; then
  cap 05-host/meminfo.txt free -h
  cap 05-host/swap.txt swapon --show
  cap 05-host/cpu.txt lscpu
  cap 05-host/limits.txt sh -c 'ulimit -a; sysctl vm.overcommit_memory vm.overcommit_ratio kernel.pid_max 2>/dev/null'
  cap 05-host/thp.txt cat /sys/kernel/mm/transparent_hugepage/enabled
  cap_sudo 05-host/dmidecode.txt dmidecode -t system -t bios -t baseboard
fi

# ---------------------------------------------------------------- 06 runs
if [ -n "$RUNS" ]; then
  while IFS= read -r -d '' f; do
    case "$f" in *-xe.txt|*-xe.txt.gz) continue ;; esac
    dest="$OUT/06-runs/${f#"$RUNS"/}"
    mkdir -p "$(dirname "$dest")"
    cp -p "$f" "$dest"
  done < <(find "$RUNS" \( -name 'intel-evidence-*' -o -name '.git' -o -name '.env' -o -name '.env.*' \
    -o -name '*.token' -o -name '.hf_token' -o -name 'token' \) -prune -o -type f -size -5242880c -print0)
else
  echo "No --runs directory given: 06-runs/ is empty. Pass --runs results/<run> to include its logs." \
    > "$OUT/06-runs/README.txt"
fi

# ---------------------------------------------------------------- package
( cd "$OUT" && find . -type f ! -name 'manifest.sha256' -exec sha256sum {} + > manifest.sha256 )
TAR="$OUT.tar.gz"
tar -czf "$TAR" -C "$(dirname "$OUT")" "$(basename "$OUT")"
sha256sum "$TAR" > "$TAR.sha256"

echo "== package: $TAR ($(du -h "$TAR" | cut -f1))"
echo "== checksum: $(cut -d' ' -f1 "$TAR.sha256")"
[ -s "$OUT/00-collection.log" ] && { echo "== capture log: $OUT/00-collection.log"; }
echo "== Fill in 00-summary.txt inside the package before you send it."
