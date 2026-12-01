# Validation Assignments

测试任务按框架与加速器场景划分，不使用机器编号作为脚本名、测试名或行为分支。主机、容器、模型、端口、设备列表和结果目录必须由本地配置提供，不写入仓库。

所有报告必须包含命令、返回码、原始证据路径和明确的未验证边界。不得修改插件、框架、sysfs 或测试条件来制造通过结果。

## 1. vLLM 0.23.0 + Iluvatar

这是当前重点验证场景，目标运行环境使用 Python 3.11。通用入口：

```bash
cp validation/vllm-iluvatar/config.env.example \
  validation/vllm-iluvatar/config.env
# 在 config.env 中填写当前环境参数
./validation/vllm-iluvatar/run.sh --dry-run
./validation/vllm-iluvatar/run.sh
```

### 1.1 环境与拓扑

- 记录插件 commit、Python、vLLM、Runtime 和驱动版本。
- 从真实 Runtime 获取逻辑设备、UUID 和 BDF。
- 从真实 sysfs 获取 PCIe 路径、NUMA node、node cpulist、online CPUs 和当前进程 allowed CPUs。
- 验证可见设备重排后，UUID/BDF/NUMA 映射仍按逻辑设备顺序输出。

### 1.2 优先级与执行链

分别验证：

1. 用户显式 `numa_bind_nodes` 优先，generic Provider 不执行。
2. vLLM native 返回完整设备节点列表时，native 优先，插件不提交节点。
3. native 无可用结果时，插件 generic 路径映射全部可见设备并提交节点。
4. validation-only forced-generic 仅用于独立诊断用例，不用于正式服务或性能数据。

每个运行时用例必须实际经过 vLLM `configure_subprocess`，启动 Worker 和 EngineCore 子进程，并检查：

- `Cpus_allowed_list`；
- `Mems_allowed_list`；
- `numactl --show` 的 policy、cpubind、nodebind、membind；
- explicit/native 路径无插件事务；
- generic 路径存在已提交事务。

### 1.3 真实模型服务

- 使用实际模型和可见设备启动 vLLM 服务。
- on 模式使用 `--numa-bind` 和正常优先级，不设置 forced-generic。
- 完成 `/health` 和至少一次真实推理请求。
- 保存服务命令、完整服务日志、响应、EngineCore/Worker 进程树、CPU affinity 和 memory policy。

### 1.4 性能对比

- off：插件 mode=off，不传 `--numa-bind`。
- on：插件 strict，传 `--numa-bind`。
- 除上述差异外，模型、设备、TP、图模式、服务参数、负载和 benchmark 参数必须相同。
- 启动前确认测试 shell 的 NUMA policy 为 `default`，阻止残留 membind 污染。
- 分别执行 `off on` 与 `on off` 顺序复测。
- 保存原始 benchmark JSON，不仅保留汇总百分比。

报告必须分开给出：服务能起、Hook 生效、绑定生效、性能变化。

## 2. SGLang 0.5.18 + Ascend

该场景后续建设通用验证目录 `validation/sglang-ascend/`。在通用实现完成前，不重新引入以主机编号命名的脚本。

### 2.1 Provider 与拓扑

- 从 `ASCEND_RT_VISIBLE_DEVICES` 获取有序可见设备。
- 从实际 Ascend sysfs 表获得物理设备 ID 与 BDF。
- 对所有可见设备完成 BDF、PCIe 路径、NUMA node 和有效 CPU 集合分析。
- 不允许按设备枚举行号猜测 BDF。

### 2.2 优先级与执行链

分别验证：

1. 用户显式 NUMA node 优先。
2. SGLang native NUMA 查询有效时 native 优先。
3. native 无结果时进入插件 generic Provider。
4. 原始 SGLang 子进程绑核执行器实际运行。

### 2.3 真实服务

- 使用 SGLang 0.5.18 与实际 Ascend 模型服务。
- 先执行单设备场景，再执行独立的多设备 TP 场景。
- 保存插件注册、SGLang Applied hook、节点决策、Worker CPU affinity、memory policy 和请求结果。

## 3. 证据等级

| 等级 | 含义 | 可证明内容 |
|---|---|---|
| L0 | 本地单元测试 | 分支逻辑、输入校验、接口契约 |
| L1 | 真实框架包和真实系统接口，启动短生命周期子进程 | Hook 与框架 subprocess 执行链 |
| L2 | 真实设备、真实模型服务 | 对应框架和设备场景的服务与绑核结果 |
| L3 | 可重复的 off/on 与顺序复测 | 对应固定负载下的性能变化 |

低等级证据不能替代高等级结论。性能数据必须建立在服务、Hook 和绑定均已通过的基础上。
