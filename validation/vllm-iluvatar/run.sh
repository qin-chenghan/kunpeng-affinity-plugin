#!/usr/bin/env bash
set -uo pipefail

suite_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$suite_dir/../.." && pwd)"
local_config="$suite_dir/config.env"
template_config="$suite_dir/config.env.example"
if [[ -n "${KUNPENG_AFFINITY_VALIDATION_CONFIG:-}" ]]; then
  config_file="$KUNPENG_AFFINITY_VALIDATION_CONFIG"
elif [[ -f "$local_config" ]]; then
  config_file="$local_config"
else
  config_file="$template_config"
fi
read_only=0
dry_run=0

usage() {
  cat <<'EOF'
Usage: ./validation/vllm-iluvatar/run.sh [options]

Options:
  --config PATH  Load a different validation configuration.
  --read-only    Skip installation, binding, service, and performance stages.
  --dry-run      Print the selected stages without executing them.
  -h, --help     Show this help.
EOF
}

while (($#)); do
  case "$1" in
    --config)
      if (($# < 2)); then
        echo "--config requires a path" >&2
        exit 2
      fi
      config_file="$2"
      shift 2
      ;;
    --read-only)
      read_only=1
      shift
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$config_file" ]]; then
  echo "validation config not found: $config_file" >&2
  exit 2
fi

# The configuration is a repository-owned shell environment file. Keep it to
# assignments and comments; command-line overrides are intentionally avoided.
# shellcheck disable=SC1090
source "$config_file"

: "${PYTHON_BIN:=python3.11}"
: "${IXSMI_BIN:=ixsmi}"
: "${SYSFS_ROOT:=/sys}"
: "${PROBE_DEVICE:=0}"
: "${VISIBILITY_ENV:=CUDA_VISIBLE_DEVICES}"
: "${REORDER_VISIBLE_DEVICES:=1,0}"
: "${SPAWN_VISIBLE_DEVICES:=0}"
: "${AFFINITY_BDFS:=}"
: "${KUNPENG_AFFINITY_MODE:=auto}"
: "${KUNPENG_AFFINITY_PROVIDER:=iluvatar-runtime-pci}"
: "${KUNPENG_AFFINITY_CPU_POLICY:=node}"
: "${KUNPENG_AFFINITY_DIAGNOSTIC_LEVEL:=detail}"
: "${KUNPENG_AFFINITY_VLLM_FORCE_GENERIC:=1}"
: "${VLLM_WORKER_MULTIPROC_METHOD:=spawn}"
: "${RUN_TOPOLOGY_PROBE:=1}"
: "${RUN_PROVIDER_PROBE:=1}"
: "${RUN_REORDER_PROBE:=1}"
: "${RUN_SOURCE_INSTALL:=1}"
: "${RUN_EXPLICIT_PRIORITY:=0}"
: "${RUN_NATIVE_PRIORITY:=1}"
: "${RUN_GENERIC_RUNTIME:=1}"
: "${RUN_AUTO_FALLBACK_RUNTIME:=1}"
: "${EXPLICIT_NUMA_NODES:=}"
: "${RUN_REAL_SERVICE:=0}"
: "${RUN_PERFORMANCE:=0}"
: "${MODEL_PATH:=}"
: "${SERVED_MODEL:=}"
: "${VISIBLE_DEVICES:=0}"
: "${TENSOR_PARALLEL_SIZE:=1}"
: "${SERVICE_HOST:=127.0.0.1}"
: "${SERVICE_PORT:=8000}"
: "${SERVICE_START_TIMEOUT:=600}"
: "${MAX_MODEL_LEN:=4096}"
: "${GPU_MEMORY_UTILIZATION:=0.9}"
: "${DTYPE:=auto}"
: "${QUANTIZATION:=}"
: "${ENABLE_CHUNKED_PREFILL:=1}"
: "${ASYNC_SCHEDULING:=0}"
: "${COMPILATION_CONFIG:=}"
: "${VLLM_ENFORCE_CUDA_GRAPH:=}"
: "${VLLM_RPC_TIMEOUT:=}"
: "${SERVICE_EXTRA_ARGS_FILE:=}"
: "${BENCH_INPUT_LEN:=2048}"
: "${BENCH_OUTPUT_LEN:=128}"
: "${BENCH_REQUESTS:=32}"
: "${BENCH_CONCURRENCY:=8}"
: "${BENCH_WARMUPS:=4}"
: "${BENCH_MODES:=off on}"
: "${ENABLE_ENVIRONMENT_CHANGES:=0}"
: "${RESULT_DIR:=}"

is_enabled() {
  case "$1" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    0|false|FALSE|no|NO|off|OFF) return 1 ;;
    *)
      echo "invalid boolean value: $1" >&2
      exit 2
      ;;
  esac
}

resolve_command() {
  local value="$1"
  if [[ "$value" == */* ]]; then
    [[ -x "$value" ]] || return 1
    printf '%s\n' "$value"
    return
  fi
  command -v -- "$value"
}

case "$VISIBILITY_ENV" in
  CUDA_VISIBLE_DEVICES|ILUVATAR_VISIBLE_DEVICES) ;;
  *)
    echo "VISIBILITY_ENV must be CUDA_VISIBLE_DEVICES or ILUVATAR_VISIBLE_DEVICES" >&2
    exit 2
    ;;
esac

if ((dry_run)); then
  python_bin="$PYTHON_BIN"
  ixsmi_bin="$IXSMI_BIN"
else
  python_bin="$(resolve_command "$PYTHON_BIN")" || {
    echo "Python interpreter is not executable: $PYTHON_BIN" >&2
    exit 2
  }
  ixsmi_bin="$(resolve_command "$IXSMI_BIN")" || {
    echo "Iluvatar utility is not executable: $IXSMI_BIN" >&2
    exit 2
  }
fi

if [[ -z "$RESULT_DIR" ]]; then
  RESULT_DIR="/tmp/kunpeng-affinity-validation-$(date +%Y%m%d-%H%M%S)-$$"
elif [[ "$RESULT_DIR" != /* ]]; then
  RESULT_DIR="$repo_root/$RESULT_DIR"
fi
mkdir -p "$RESULT_DIR"
RESULT_DIR="$(cd -- "$RESULT_DIR" && pwd)"

declare -a summary_names=()
declare -a summary_states=()
declare -a summary_logs=()
current_stage="not started"

print_summary() {
  echo
  echo "Validation summary"
  echo "------------------"
  local index
  for ((index = 0; index < ${#summary_names[@]}; index++)); do
    printf '%-32s %-8s %s\n' \
      "${summary_names[index]}" \
      "${summary_states[index]}" \
      "${summary_logs[index]}"
  done
  echo "Result directory: $RESULT_DIR"
}

record_skip() {
  summary_names+=("$1")
  summary_states+=("SKIP")
  summary_logs+=("$2")
}

run_stage() {
  local stage_id="$1"
  local stage_name="$2"
  shift 2
  local log_file="$RESULT_DIR/${stage_id}.log"
  current_stage="$stage_name"
  echo
  echo "==> $stage_name"
  if ((dry_run)); then
    summary_names+=("$stage_name")
    summary_states+=("DRY-RUN")
    summary_logs+=("$log_file")
    return 0
  fi

  (set -euo pipefail; "$@") 2>&1 | tee "$log_file"
  local command_status=${PIPESTATUS[0]}
  summary_names+=("$stage_name")
  summary_logs+=("$log_file")
  if ((command_status == 77)); then
    summary_states+=("SKIP")
    return 0
  fi
  if ((command_status != 0)); then
    summary_states+=("FAIL($command_status)")
    print_summary
    echo "Stopped at stage: $stage_name" >&2
    exit "$command_status"
  fi
  summary_states+=("PASS")
}

run_with_visibility() {
  local visible_devices="$1"
  shift
  env \
    -u CUDA_VISIBLE_DEVICES \
    -u ILUVATAR_VISIBLE_DEVICES \
    "${VISIBILITY_ENV}=${visible_devices}" \
    "$@"
}

stage_preflight() {
  cd "$repo_root"
  echo "repo_root=$repo_root"
  echo "config_file=$config_file"
  echo "python_bin=$python_bin"
  echo "ixsmi_bin=$ixsmi_bin"
  echo "sysfs_root=$SYSFS_ROOT"
  echo "visibility_env=$VISIBILITY_ENV"
  echo "affinity_bdfs=${AFFINITY_BDFS:-<automatic PCI candidates>}"
  uname -a
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git status --short --branch
    git log -1 --oneline --decorate
  else
    echo "git_metadata=unavailable"
  fi
  "$python_bin" - <<'PY'
import importlib.metadata as metadata
import sys

print(f"python_executable={sys.executable}")
print(f"python_version={sys.version}")
if sys.version_info[:2] != (3, 11):
    raise SystemExit(
        f"Python 3.11 is required for vLLM + Iluvatar validation, "
        f"found {sys.version_info.major}.{sys.version_info.minor}"
    )
try:
    distribution = metadata.distribution("vllm")
except metadata.PackageNotFoundError as exc:
    raise SystemExit("vLLM is not installed in the selected Python environment") from exc
version = distribution.version
if version.split("+", 1)[0] != "0.23.0":
    raise SystemExit(f"vLLM 0.23.0 is required, found {version}")
print(f"vllm_version={version}")
print(f"vllm_location={distribution.locate_file('')}")
PY
  [[ -d "$SYSFS_ROOT/bus/pci/devices" ]]
  "$ixsmi_bin" -L
  "$ixsmi_bin"
  if ((!read_only)) && is_enabled "$ENABLE_ENVIRONMENT_CHANGES" && \
     { is_enabled "$RUN_EXPLICIT_PRIORITY" || \
       is_enabled "$RUN_NATIVE_PRIORITY" || \
       is_enabled "$RUN_GENERIC_RUNTIME" || \
       is_enabled "$RUN_AUTO_FALLBACK_RUNTIME" || \
       is_enabled "$RUN_REAL_SERVICE" || \
       is_enabled "$RUN_PERFORMANCE"; }; then
    command -v numactl
  fi
  if is_enabled "$RUN_REAL_SERVICE" || is_enabled "$RUN_PERFORMANCE"; then
    [[ -n "$MODEL_PATH" && -e "$MODEL_PATH" ]]
    [[ "$TENSOR_PARALLEL_SIZE" =~ ^[1-9][0-9]*$ ]]
  fi
}

stage_topology_probe() {
  cd "$repo_root"
  AFFINITY_BDFS="$AFFINITY_BDFS" \
    PYTHON_BIN="$python_bin" ./scripts/probe-host.sh
}

stage_provider_single() {
  cd "$repo_root"
  PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$python_bin" demo/iluvatar_provider_probe.py \
      --ixsmi "$ixsmi_bin" \
      --sysfs-root "$SYSFS_ROOT" \
      --device "$PROBE_DEVICE"
}

stage_provider_all() {
  cd "$repo_root"
  PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$python_bin" demo/iluvatar_provider_probe.py \
      --ixsmi "$ixsmi_bin" \
      --sysfs-root "$SYSFS_ROOT" \
      --json
}

stage_provider_reorder() {
  cd "$repo_root"
  run_with_visibility "$REORDER_VISIBLE_DEVICES" \
    env PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$python_bin" demo/iluvatar_provider_probe.py \
      --ixsmi "$ixsmi_bin" \
      --sysfs-root "$SYSFS_ROOT" \
      --json
}

stage_source_install() {
  cd "$repo_root"
  PYTHON_BIN="$python_bin" ./scripts/install-source.sh
  PYTHON_BIN="$python_bin" ./scripts/verify-source.sh
}

stage_runtime_case() {
  local case_name="$1"
  shift
  cd "$repo_root"
  run_with_visibility "$SPAWN_VISIBLE_DEVICES" \
    env \
      PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
      KUNPENG_AFFINITY_CPU_POLICY="$KUNPENG_AFFINITY_CPU_POLICY" \
      KUNPENG_AFFINITY_DIAGNOSTIC_LEVEL="$KUNPENG_AFFINITY_DIAGNOSTIC_LEVEL" \
      "$python_bin" validation/vllm-iluvatar/verify_vllm_runtime.py \
        "$case_name" --provider "$KUNPENG_AFFINITY_PROVIDER" \
        --ixsmi "$ixsmi_bin" "$@"
}

stage_real_service() {
  cd "$repo_root"
  env \
    PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    PYTHON_BIN="$python_bin" MODEL_PATH="$MODEL_PATH" SERVED_MODEL="$SERVED_MODEL" \
    VISIBLE_DEVICES="$VISIBLE_DEVICES" VISIBILITY_ENV="$VISIBILITY_ENV" \
    TENSOR_PARALLEL_SIZE="$TENSOR_PARALLEL_SIZE" \
    SERVICE_HOST="$SERVICE_HOST" SERVICE_PORT="$SERVICE_PORT" \
    SERVICE_START_TIMEOUT="$SERVICE_START_TIMEOUT" MAX_MODEL_LEN="$MAX_MODEL_LEN" \
    GPU_MEMORY_UTILIZATION="$GPU_MEMORY_UTILIZATION" DTYPE="$DTYPE" \
    QUANTIZATION="$QUANTIZATION" ENABLE_CHUNKED_PREFILL="$ENABLE_CHUNKED_PREFILL" \
    ASYNC_SCHEDULING="$ASYNC_SCHEDULING" COMPILATION_CONFIG="$COMPILATION_CONFIG" \
    VLLM_ENFORCE_CUDA_GRAPH="$VLLM_ENFORCE_CUDA_GRAPH" VLLM_RPC_TIMEOUT="$VLLM_RPC_TIMEOUT" \
    SERVICE_EXTRA_ARGS_FILE="$SERVICE_EXTRA_ARGS_FILE" \
    BENCH_INPUT_LEN="$BENCH_INPUT_LEN" BENCH_OUTPUT_LEN="$BENCH_OUTPUT_LEN" \
    BENCH_REQUESTS="$BENCH_REQUESTS" BENCH_CONCURRENCY="$BENCH_CONCURRENCY" \
    BENCH_WARMUPS="$BENCH_WARMUPS" BENCH_MODES="$BENCH_MODES" \
    KUNPENG_AFFINITY_PROVIDER="$KUNPENG_AFFINITY_PROVIDER" \
    KUNPENG_AFFINITY_CPU_POLICY="$KUNPENG_AFFINITY_CPU_POLICY" \
    KUNPENG_AFFINITY_DIAGNOSTIC_LEVEL="$KUNPENG_AFFINITY_DIAGNOSTIC_LEVEL" \
    KUNPENG_AFFINITY_IXSMI="$ixsmi_bin" RESULT_DIR="$1" \
    validation/vllm-iluvatar/run_vllm_service.sh "$2"
}

echo "Kunpeng affinity Iluvatar validation"
echo "Configuration: $config_file"
echo "Result directory: $RESULT_DIR"
if ((read_only)); then
  echo "Mode: read-only"
elif is_enabled "$ENABLE_ENVIRONMENT_CHANGES"; then
  echo "Mode: full validation"
else
  echo "Mode: read-only stages; environment-changing stages are disabled"
fi

run_stage 00-preflight "Environment preflight" stage_preflight

if is_enabled "$RUN_TOPOLOGY_PROBE"; then
  run_stage 01-topology "Linux topology probe" stage_topology_probe
else
  record_skip "Linux topology probe" "disabled by config"
fi

if is_enabled "$RUN_PROVIDER_PROBE"; then
  run_stage 02-provider-single "Iluvatar Provider single device" stage_provider_single
  run_stage 03-provider-all "Iluvatar Provider all devices" stage_provider_all
else
  record_skip "Iluvatar Provider single device" "disabled by config"
  record_skip "Iluvatar Provider all devices" "disabled by config"
fi

visible_count=0
if ((!dry_run)) && is_enabled "$RUN_REORDER_PROBE"; then
  visible_count="$("$python_bin" -c 'from vllm.platforms import current_platform; print(f"KUNPENG_VISIBLE_DEVICE_COUNT={current_platform.device_count()}")' 2>/dev/null | awk -F= '/^KUNPENG_VISIBLE_DEVICE_COUNT=[0-9]+$/ { value=$2 } END { if (value == "") exit 1; print value }')" || {
    echo "cannot determine visible device count for reorder validation" >&2
    exit 2
  }
  [[ "$visible_count" =~ ^[0-9]+$ ]] || {
    echo "vLLM returned a non-numeric visible device count: $visible_count" >&2
    exit 2
  }
fi
if is_enabled "$RUN_REORDER_PROBE" && ((dry_run || visible_count >= 2)); then
  run_stage 04-provider-reorder "Iluvatar Provider visibility reorder" stage_provider_reorder
elif is_enabled "$RUN_REORDER_PROBE"; then
  record_skip "Iluvatar Provider visibility reorder" "fewer than two devices visible"
else
  record_skip "Iluvatar Provider visibility reorder" "disabled by config"
fi

allow_environment_changes=0
if ((!read_only)) && is_enabled "$ENABLE_ENVIRONMENT_CHANGES"; then
  allow_environment_changes=1
fi

if is_enabled "$RUN_SOURCE_INSTALL" && ((allow_environment_changes)); then
  run_stage 05-source-install "Editable install and entry points" stage_source_install
elif is_enabled "$RUN_SOURCE_INSTALL"; then
  record_skip "Editable install and entry points" "ENABLE_ENVIRONMENT_CHANGES is disabled"
else
  record_skip "Editable install and entry points" "disabled by config"
fi

if is_enabled "$RUN_EXPLICIT_PRIORITY" && ((allow_environment_changes)); then
  [[ -n "$EXPLICIT_NUMA_NODES" ]] || { echo "EXPLICIT_NUMA_NODES is required" >&2; exit 2; }
  run_stage 06-explicit-priority "vLLM explicit-node priority" \
    stage_runtime_case explicit --explicit-nodes "$EXPLICIT_NUMA_NODES"
elif is_enabled "$RUN_EXPLICIT_PRIORITY"; then
  record_skip "vLLM explicit-node priority" "ENABLE_ENVIRONMENT_CHANGES is disabled"
else
  record_skip "vLLM explicit-node priority" "disabled by config"
fi

if is_enabled "$RUN_NATIVE_PRIORITY" && ((allow_environment_changes)); then
  run_stage 07-native-priority "vLLM native-node priority" stage_runtime_case native
elif is_enabled "$RUN_NATIVE_PRIORITY"; then
  record_skip "vLLM native-node priority" "ENABLE_ENVIRONMENT_CHANGES is disabled"
else
  record_skip "vLLM native-node priority" "disabled by config"
fi

if is_enabled "$RUN_GENERIC_RUNTIME" && ((allow_environment_changes)); then
  run_stage 08-generic-runtime "vLLM generic real runtime" stage_runtime_case generic
elif is_enabled "$RUN_GENERIC_RUNTIME"; then
  record_skip "vLLM generic real runtime" "ENABLE_ENVIRONMENT_CHANGES is disabled"
else
  record_skip "vLLM generic real runtime" "disabled by config"
fi

if is_enabled "$RUN_AUTO_FALLBACK_RUNTIME" && ((allow_environment_changes)); then
  run_stage 09-auto-fallback "vLLM real native-to-generic fallback" stage_runtime_case auto-fallback
elif is_enabled "$RUN_AUTO_FALLBACK_RUNTIME"; then
  record_skip "vLLM real native-to-generic fallback" "ENABLE_ENVIRONMENT_CHANGES is disabled"
else
  record_skip "vLLM real native-to-generic fallback" "disabled by config"
fi

if is_enabled "$RUN_REAL_SERVICE" && ((allow_environment_changes)); then
  run_stage 10-real-service "vLLM real model service" \
    stage_real_service "$RESULT_DIR/real-service" functional
elif is_enabled "$RUN_REAL_SERVICE"; then
  record_skip "vLLM real model service" "ENABLE_ENVIRONMENT_CHANGES is disabled"
else
  record_skip "vLLM real model service" "disabled by config"
fi

if is_enabled "$RUN_PERFORMANCE" && ((allow_environment_changes)); then
  run_stage 11-performance "vLLM real performance comparison" \
    stage_real_service "$RESULT_DIR/performance" performance
elif is_enabled "$RUN_PERFORMANCE"; then
  record_skip "vLLM real performance comparison" "ENABLE_ENVIRONMENT_CHANGES is disabled"
else
  record_skip "vLLM real performance comparison" "disabled by config"
fi

print_summary
