# vLLM 真实环境验证流程

本目录用于在目标 vLLM 运行环境中验证插件。脚本不绑定主机、容器、模型、端口或设备数量；这些信息全部通过 `config.env` 配置。

验证分为四类：

1. 设备与拓扑：读取真实 Runtime、UUID、BDF、sysfs 和 NUMA CPU 集合。
2. 优先级与绑核：调用已安装 vLLM 的 `configure_subprocess`，实际启动子进程，检查 CPU affinity 和 memory policy。
3. 模型服务：启动真实 vLLM 服务，执行一次请求并采集 EngineCore、Worker 的进程证据。
4. 性能对比：使用相同服务参数和相同负载分别运行未绑核与插件绑核。

源码单测位于仓库 `tests/`，仅用于开发回归，不属于本目录的环境验收流程。

## 1. 前置条件

目标环境需要具备：

- Python 3.11 与 vLLM 0.23.0 运行环境；
- 可用的设备驱动和 `ixsmi`；
- `numactl` 与 `libnuma`；
- 可读取的 `/sys/bus/pci/devices` 和 `/sys/devices/system/node`；
- 已挂载的模型目录，用于模型服务和性能阶段。

容器必须允许设置 CPU affinity 和 NUMA memory policy。若 `numactl --membind` 因权限失败，应先修正容器能力，再执行验收。

## 2. 配置

在仓库根目录执行：

```bash
cp validation/vllm-iluvatar/config.env.example validation/vllm-iluvatar/config.env
```

`config.env` 被 Git 忽略。至少确认以下配置：

```bash
PYTHON_BIN=python3.11
IXSMI_BIN=ixsmi
VISIBLE_DEVICES=0,1,2,3
SPAWN_VISIBLE_DEVICES=0,1,2,3
TENSOR_PARALLEL_SIZE=4
MODEL_PATH=/path/to/model
ENABLE_ENVIRONMENT_CHANGES=1
```

脚本使用 `CUDA_VISIBLE_DEVICES`。如环境要求使用 `ILUVATAR_VISIBLE_DEVICES`，设置：

```bash
VISIBILITY_ENV=ILUVATAR_VISIBLE_DEVICES
```

### 2.1 执行阶段

| 配置项 | 作用 |
|---|---|
| `RUN_TOPOLOGY_PROBE` | 检查真实 PCIe、BDF、NUMA 和 CPU 集合。 |
| `RUN_PROVIDER_PROBE` | 检查 Runtime 设备、UUID、BDF 和拓扑映射。 |
| `RUN_REORDER_PROBE` | 检查可见设备重排后的逻辑设备顺序。 |
| `RUN_SOURCE_INSTALL` | 安装当前源码并检查 vLLM 插件入口。 |
| `RUN_EXPLICIT_PRIORITY` | 验证用户显式 NUMA 节点优先。 |
| `RUN_NATIVE_PRIORITY` | 在框架 native 查询有效时验证 native 路径优先。 |
| `RUN_GENERIC_RUNTIME` | 强制 generic 路径并验证真实子进程绑核。 |
| `RUN_AUTO_FALLBACK_RUNTIME` | 在 native 无结果时验证自动回退 generic。 |
| `RUN_REAL_SERVICE` | 启动真实模型服务并采集进程证据。 |
| `RUN_PERFORMANCE` | 运行未绑核与插件绑核性能对比。 |

`RUN_NATIVE_PRIORITY` 仅在当前 vLLM 平台能返回完整 native NUMA 列表时执行；否则记为 `SKIP`。

`RUN_AUTO_FALLBACK_RUNTIME` 仅在 native 查询无可用结果时执行；若 native 已返回有效列表，记为 `SKIP`。

### 2.2 显式节点优先级

启用显式节点用例时，按可见逻辑设备顺序提供一个 NUMA 节点：

```bash
RUN_EXPLICIT_PRIORITY=1
EXPLICIT_NUMA_NODES=0,0,1,1
```

节点数量必须与 `SPAWN_VISIBLE_DEVICES` 暴露的设备数量一致。该用例同时设置 generic 低优先级毒针；显式配置仍能成功启动并完成真实绑核，才判定通过。

### 2.3 模型服务参数

常用参数均可在 `config.env` 中设置：

- `MODEL_PATH`、`SERVED_MODEL`；
- `VISIBLE_DEVICES`、`TENSOR_PARALLEL_SIZE`；
- `MAX_MODEL_LEN`、`GPU_MEMORY_UTILIZATION`；
- `DTYPE`、`QUANTIZATION`；
- `ENABLE_CHUNKED_PREFILL`、`ASYNC_SCHEDULING`；
- `COMPILATION_CONFIG`；
- `VLLM_ENFORCE_CUDA_GRAPH`、`VLLM_RPC_TIMEOUT`。

额外 vLLM 参数可写入 `SERVICE_EXTRA_ARGS_FILE`。该文件按 shell 参数语法解析，可一行写一个参数，也可写一组“选项 值”：

```text
--block-size 16
--max-num-seqs 32
--disable-log-requests
```

不要在该文件中写 shell 命令、重定向或环境变量赋值。

### 2.4 性能负载

```bash
BENCH_INPUT_LEN=2048
BENCH_OUTPUT_LEN=128
BENCH_REQUESTS=32
BENCH_CONCURRENCY=8
BENCH_WARMUPS=4
BENCH_MODES="off on"
```

`BENCH_MODES` 可改为 `"on off"`，用于检查执行顺序是否影响结果。两种模式除以下差异外使用完全相同的服务参数和 benchmark 参数：

- `off`：`KUNPENG_AFFINITY_MODE=off`，不传 `--numa-bind`；
- `on`：`KUNPENG_AFFINITY_MODE=strict`，传 `--numa-bind`，按正常优先级完成节点选择。当前目标平台的 native 查询无可用结果时，进入插件 generic 节点映射。

模型服务和性能阶段不会设置 `KUNPENG_AFFINITY_VLLM_FORCE_GENERIC`。该开关只用于独立的 `RUN_GENERIC_RUNTIME` 验证用例。

性能阶段启动前会记录启动 shell 的 CPU/NUMA 状态，并要求 `numactl --show` 的 policy 为 `default`。若 shell 继承了旧任务留下的 `membind`，脚本直接停止，不生成 off/on 对比。

## 3. 执行

检查配置和阶段，不执行：

```bash
./validation/vllm-iluvatar/run.sh --dry-run
```

只执行不会安装插件、启动绑核子进程或模型服务的阶段：

```bash
./validation/vllm-iluvatar/run.sh --read-only
```

执行 `config.env` 中启用的完整流程：

```bash
./validation/vllm-iluvatar/run.sh
```

也可指定独立配置文件：

```bash
./validation/vllm-iluvatar/run.sh --config /path/to/config.env
```

## 4. 验收证据

运行时优先级与 generic 用例必须同时满足：

- vLLM 插件入口实际加载；
- Hook 实际安装；
- 每个可见设备均启动真实 Worker 子进程；
- EngineCore 路径实际启动子进程；
- Worker 的 `Cpus_allowed_list` 对应各自 NUMA 节点；
- EngineCore 的 CPU 集合对应其覆盖的 NUMA 节点并集；
- `numactl --show` 的 memory policy 为 `bind`；
- `membind` 与期望节点一致。

模型服务阶段还必须满足：

- `/health` 成功；
- `/v1/completions` 请求成功；
- 日志包含 Hook 安装，并记录正常优先级选择的 `source=native` 或 `source=generic`；
- native 路径不得出现 generic 提交；generic 路径必须记录提交和 Worker 事务复用；
- 保存服务主进程、EngineCore 和 Worker 的 CPU/NUMA 证据。

性能阶段输出以下指标：

- TTFT mean、p50、p99；
- TPOT mean、p50；
- output throughput；
- E2E mean；若当前 benchmark JSON 不提供该字段，则明确标记 unavailable。

## 5. 输出目录

未设置 `RESULT_DIR` 时，每次运行写入独立目录：

```text
/tmp/kunpeng-affinity-validation-<timestamp>-<pid>/
```

主要文件包括：

- 环境、拓扑、Provider 和插件安装日志；
- explicit、native、generic、auto-fallback 运行时结果；
- 模型服务命令、服务日志、请求响应和进程证据；
- `decision-evidence.txt` 决策摘要和 `processes.json` 结构化进程证据；
- off/on benchmark 原始 JSON；
- `comparison.txt` 性能对比。

任一必选阶段失败时流程立即停止，已生成的原始日志保留在结果目录。
