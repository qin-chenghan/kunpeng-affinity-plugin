#!/usr/bin/env bash
set -euo pipefail

case_name="${1:-}"
case "$case_name" in
  functional|performance) ;;
  *) echo "usage: $0 functional|performance" >&2; exit 2 ;;
esac

: "${PYTHON_BIN:=python3.11}"
: "${MODEL_PATH:?MODEL_PATH is required}"
: "${SERVED_MODEL:=$(basename -- "$MODEL_PATH")}"
: "${VISIBLE_DEVICES:=0}"
: "${VISIBILITY_ENV:=CUDA_VISIBLE_DEVICES}"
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
: "${RESULT_DIR:?RESULT_DIR is required}"
: "${KUNPENG_AFFINITY_PROVIDER:=iluvatar-runtime-pci}"
: "${KUNPENG_AFFINITY_CPU_POLICY:=node}"
: "${KUNPENG_AFFINITY_DIAGNOSTIC_LEVEL:=detail}"
: "${KUNPENG_AFFINITY_IXSMI:=ixsmi}"

mkdir -p "$RESULT_DIR"
case "$VISIBILITY_ENV" in
  CUDA_VISIBLE_DEVICES|ILUVATAR_VISIBLE_DEVICES) ;;
  *) echo "VISIBILITY_ENV must be CUDA_VISIBLE_DEVICES or ILUVATAR_VISIBLE_DEVICES" >&2; exit 2 ;;
esac

server_pid=""
cleanup() {
  if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM -- "-$server_pid" 2>/dev/null || kill -TERM "$server_pid" 2>/dev/null || true
    for _ in {1..30}; do
      kill -0 "$server_pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$server_pid" 2>/dev/null || kill -KILL "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

wait_for_server() {
  local elapsed=0
  while ((elapsed < SERVICE_START_TIMEOUT)); do
    kill -0 "$server_pid" 2>/dev/null || return 1
    if curl --noproxy '*' -sf --max-time 2 \
      "http://${SERVICE_HOST}:${SERVICE_PORT}/health" >/dev/null; then
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done
  return 1
}

capture_processes() {
  local text_output="$1"
  local json_output="$2"
  "$PYTHON_BIN" - "$server_pid" "$text_output" "$json_output" <<'PY'
import collections
import json
import pathlib
import subprocess
import sys

root = int(sys.argv[1])
text_output = pathlib.Path(sys.argv[2])
json_output = pathlib.Path(sys.argv[3])
rows = subprocess.check_output(["ps", "-e", "-o", "pid=,ppid=,comm=,args="], text=True).splitlines()
parents = {}
records = {}
for row in rows:
    fields = row.strip().split(None, 3)
    if len(fields) < 3:
        continue
    pid, ppid = map(int, fields[:2])
    parents.setdefault(ppid, []).append(pid)
    records[pid] = row.strip()
selected = []
pending = [root]
while pending:
    pid = pending.pop()
    if pid in selected:
        continue
    selected.append(pid)
    pending.extend(parents.get(pid, ()))
payload = []
for pid in sorted(selected):
    record = records.get(pid, "process record unavailable")
    item = {"pid": pid, "process_record": record}
    status = pathlib.Path(f"/proc/{pid}/status")
    if status.exists():
        for line in status.read_text(errors="replace").splitlines():
            key, separator, value = line.partition(":")
            if separator and key in {"Name", "Cpus_allowed_list", "Mems_allowed_list"}:
                item[key.lower()] = value.strip()
    numa_maps = pathlib.Path(f"/proc/{pid}/numa_maps")
    policies = collections.Counter()
    if numa_maps.exists():
        for line in numa_maps.read_text(errors="replace").splitlines():
            fields = line.split()
            if len(fields) >= 2:
                policies[fields[1]] += 1
    item["numa_policy_counts"] = dict(sorted(policies.items()))
    payload.append(item)

json_output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
with text_output.open("w", encoding="utf-8") as stream:
    for item in payload:
        stream.write(f"===== PID={item['pid']} =====\n")
        stream.write(f"{item['process_record']}\n")
        stream.write(f"Name: {item.get('name', '<unavailable>')}\n")
        stream.write(f"Cpus_allowed_list: {item.get('cpus_allowed_list', '<unavailable>')}\n")
        stream.write(f"Mems_allowed_list: {item.get('mems_allowed_list', '<unavailable>')}\n")
        stream.write(f"numa_policy_counts: {item['numa_policy_counts']}\n")
PY
}

verify_clean_baseline() {
  local baseline="$RESULT_DIR/launcher-affinity.txt"
  {
    grep -E '^(Cpus_allowed_list|Mems_allowed_list):' /proc/self/status
    numactl --show
  } >"$baseline"
  local policy
  policy="$(awk -F: '/^policy:/ {gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2}' "$baseline")"
  if [[ "$policy" != default ]]; then
    echo "performance launcher has inherited NUMA policy '$policy'; start from an unbound shell" >&2
    cat "$baseline" >&2
    exit 2
  fi
}

server_args=(
  -m vllm.entrypoints.openai.api_server
  --model "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL"
  --host "$SERVICE_HOST"
  --port "$SERVICE_PORT"
  --trust-remote-code
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --distributed-executor-backend mp
  --pipeline-parallel-size 1
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
  --data-parallel-size 1
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
)
[[ -n "$QUANTIZATION" ]] && server_args+=(--quantization "$QUANTIZATION")
[[ "$ENABLE_CHUNKED_PREFILL" == 1 ]] && server_args+=(--enable-chunked-prefill)
[[ "$ASYNC_SCHEDULING" == 1 ]] && server_args+=(--async-scheduling)
[[ -n "$COMPILATION_CONFIG" ]] && server_args+=(--compilation-config "$COMPILATION_CONFIG")
if [[ -n "$SERVICE_EXTRA_ARGS_FILE" ]]; then
  [[ -f "$SERVICE_EXTRA_ARGS_FILE" ]] || { echo "missing SERVICE_EXTRA_ARGS_FILE" >&2; exit 2; }
  parsed_args="$RESULT_DIR/service-extra-args.nul"
  "$PYTHON_BIN" - "$SERVICE_EXTRA_ARGS_FILE" "$parsed_args" <<'PY'
import pathlib
import shlex
import sys

source = pathlib.Path(sys.argv[1])
target = pathlib.Path(sys.argv[2])
payload = bytearray()
for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
    try:
        arguments = shlex.split(line, comments=True, posix=True)
    except ValueError as exc:
        raise SystemExit(f"{source}:{line_number}: {exc}") from exc
    for argument in arguments:
        payload.extend(argument.encode("utf-8"))
        payload.append(0)
target.write_bytes(payload)
PY
  while IFS= read -r -d '' argument; do
    server_args+=("$argument")
  done <"$parsed_args"
fi

run_service() {
  local mode="$1"
  local mode_dir="$RESULT_DIR/$mode"
  mkdir -p "$mode_dir"
  local -a mode_args=("${server_args[@]}")
  local -a environment=(
    "${VISIBILITY_ENV}=$VISIBLE_DEVICES"
    "VLLM_WORKER_MULTIPROC_METHOD=spawn"
    "KUNPENG_AFFINITY_PROVIDER=$KUNPENG_AFFINITY_PROVIDER"
    "KUNPENG_AFFINITY_CPU_POLICY=$KUNPENG_AFFINITY_CPU_POLICY"
    "KUNPENG_AFFINITY_DIAGNOSTIC_LEVEL=$KUNPENG_AFFINITY_DIAGNOSTIC_LEVEL"
    "KUNPENG_AFFINITY_IXSMI=$KUNPENG_AFFINITY_IXSMI"
  )
  if [[ -n "$VLLM_ENFORCE_CUDA_GRAPH" ]]; then
    environment+=("VLLM_ENFORCE_CUDA_GRAPH=$VLLM_ENFORCE_CUDA_GRAPH")
  fi
  [[ -n "$VLLM_RPC_TIMEOUT" ]] && environment+=("VLLM_RPC_TIMEOUT=$VLLM_RPC_TIMEOUT")
  if [[ "$mode" == off ]]; then
    environment+=("KUNPENG_AFFINITY_MODE=off")
  else
    environment+=("KUNPENG_AFFINITY_MODE=strict")
    mode_args+=(--numa-bind)
  fi

  printf '%q ' env -u CUDA_VISIBLE_DEVICES -u ILUVATAR_VISIBLE_DEVICES \
    -u KUNPENG_AFFINITY_VLLM_FORCE_GENERIC \
    "${environment[@]}" "$PYTHON_BIN" "${mode_args[@]}" >"$mode_dir/command.txt"
  printf '\n' >>"$mode_dir/command.txt"
  setsid env -u CUDA_VISIBLE_DEVICES -u ILUVATAR_VISIBLE_DEVICES \
    -u KUNPENG_AFFINITY_VLLM_FORCE_GENERIC \
    "${environment[@]}" "$PYTHON_BIN" "${mode_args[@]}" >"$mode_dir/server.log" 2>&1 &
  server_pid=$!
  echo "$server_pid" >"$mode_dir/server.pid"
  if ! wait_for_server; then
    tail -n 100 "$mode_dir/server.log" >&2 || true
    return 1
  fi

  curl --noproxy '*' -sf --max-time 120 \
    -H 'Content-Type: application/json' \
    -X POST "http://${SERVICE_HOST}:${SERVICE_PORT}/v1/completions" \
    -d "{\"model\":\"$SERVED_MODEL\",\"prompt\":\"Explain NUMA affinity in one paragraph.\",\"temperature\":0,\"seed\":1,\"max_tokens\":64}" \
    >"$mode_dir/request.json"
  capture_processes "$mode_dir/processes.txt" "$mode_dir/processes.json"

  if [[ "$mode" == on ]]; then
    grep -q "installed vLLM subprocess hook" "$mode_dir/server.log"
    if grep -q "decision=delegate source=native generic_attempted=false" "$mode_dir/server.log"; then
      decision_source=native
      if grep -q "decision=commit source=generic" "$mode_dir/server.log"; then
        echo "native service path unexpectedly committed generic nodes" >&2
        return 1
      fi
    elif grep -q "decision=commit source=generic generic_attempted=true" "$mode_dir/server.log"; then
      decision_source=generic
      grep -q "decision=delegate source=generic generic_attempted=false transaction=reused" \
        "$mode_dir/server.log"
    else
      echo "on service has no accepted native or generic decision evidence" >&2
      return 1
    fi
    {
      echo "decision_source=$decision_source"
      grep -E \
        'installed vLLM subprocess hook|decision=(delegate|commit) source=(explicit|native|generic)|selected NUMA nodes=' \
        "$mode_dir/server.log" || true
    } >"$mode_dir/decision-evidence.txt"
  fi

  if [[ "$case_name" == performance ]]; then
    "$PYTHON_BIN" -m vllm.entrypoints.cli.main bench serve \
      --backend openai --base-url "http://${SERVICE_HOST}:${SERVICE_PORT}" \
      --endpoint /v1/completions --model "$SERVED_MODEL" --tokenizer "$MODEL_PATH" \
      --dataset-name random --random-input-len "$BENCH_INPUT_LEN" \
      --random-output-len "$BENCH_OUTPUT_LEN" --num-warmups "$BENCH_WARMUPS" \
      --num-prompts "$BENCH_REQUESTS" --max-concurrency "$BENCH_CONCURRENCY" \
      --trust-remote-code --ignore-eos --top-p 1 --top-k -1 --temperature 0 --seed 42 \
      --save-result --save-detailed --result-dir "$mode_dir" \
      --result-filename benchmark.json >"$mode_dir/benchmark.log" 2>&1
    [[ -s "$mode_dir/benchmark.json" ]]
  fi

  cleanup
  server_pid=""
}

if [[ "$case_name" == functional ]]; then
  run_service on
else
  verify_clean_baseline
  read -r -a bench_modes <<<"$BENCH_MODES"
  if [[ "${#bench_modes[@]}" -ne 2 ]] || \
     [[ " ${bench_modes[*]} " != *" off "* ]] || \
     [[ " ${bench_modes[*]} " != *" on "* ]]; then
    echo "BENCH_MODES must contain exactly 'off on' or 'on off'" >&2
    exit 2
  fi
  for mode in "${bench_modes[@]}"; do
    run_service "$mode"
  done
  "$PYTHON_BIN" - "$RESULT_DIR" >"$RESULT_DIR/comparison.txt" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
off = json.loads((root / "off/benchmark.json").read_text())
on = json.loads((root / "on/benchmark.json").read_text())
fields = (
    ("ttft_mean_ms", "mean_ttft_ms"),
    ("ttft_p50_ms", "median_ttft_ms"),
    ("ttft_p99_ms", "p99_ttft_ms"),
    ("tpot_mean_ms", "mean_tpot_ms"),
    ("tpot_p50_ms", "median_tpot_ms"),
    ("output_throughput_tok_s", "output_throughput"),
    ("e2e_mean_s", "mean_e2el_ms"),
)
for label, key in fields:
    if key not in off or key not in on:
        print(f"{label}: unavailable ({key} is absent from benchmark JSON)")
        continue
    before, after = float(off[key]), float(on[key])
    if key == "mean_e2el_ms":
        before /= 1000
        after /= 1000
    if before == 0:
        print(f"{label}: off={before:.3f} on={after:.3f} delta=unavailable")
        continue
    print(f"{label}: off={before:.3f} on={after:.3f} delta={(after / before - 1) * 100:+.2f}%")
PY
  cat "$RESULT_DIR/comparison.txt"
fi
