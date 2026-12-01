# 验证场景矩阵

## 1 文档用途

本文档定义鲲鹏 GPU 亲和性插件的正式验证场景和证据范围。测试按“推理框架 + 加速器”划分，不使用服务器编号、主机名、容器名或固定部署路径作为场景标识。

模型路径、设备列表、并行度、端口和结果目录由目标环境的本地配置提供，不写入仓库。

## 2 场景总览

| 场景 | 框架版本 | 目标 Python | Provider | 当前重点 |
|---|---|---|---|---|
| vLLM + Iluvatar | vLLM 0.23.0 | Python 3.11 | Iluvatar Runtime Provider、vLLM Platform Provider | 当前主要验收场景 |
| SGLang + Ascend | SGLang 0.5.18 | 目标服务使用的 Python 3.11 环境 | Ascend sysfs Provider | 后续完整验收场景 |

## 3 vLLM + Iluvatar

### 3.1 环境要求

- vLLM 0.23.0 及其目标设备运行时；
- Python 3.11；
- 可用的设备管理工具、`numactl` 和 `libnuma`；
- 可读取的 PCIe、NUMA 和 CPU sysfs；
- 独立可用的模型、设备和服务端口。

### 3.2 功能覆盖

1. 从实际 Runtime 获取逻辑设备、UUID 和 BDF。
2. 从 Linux sysfs 解析 PCIe 父链、NUMA node 和可用 CPU 集合。
3. 验证可见设备重排后的逻辑设备映射顺序。
4. 验证用户显式节点配置优先。
5. 验证完整 native 结果优先，generic Provider 不执行。
6. 验证 native 无结果时进入 generic Provider。
7. 通过 vLLM 原始 `configure_subprocess` 和 `numactl` wrapper 启动 Worker、EngineCore。
8. 检查子进程 CPU affinity 和 memory policy。
9. 启动真实模型服务并完成推理请求。
10. 在相同服务与负载配置下执行未绑核/绑核性能对比。

### 3.3 拓扑覆盖

验证数据应覆盖以下拓扑类型，不依赖具体服务器：

- 设备直连 PCIe Root Port；
- 设备位于一级或多级 PCIe Switch 后；
- 多个设备位于同一 NUMA node；
- 可见设备跨多个 NUMA node；
- 当前进程 CPU affinity 小于系统 online CPU 集合。

### 3.4 验证入口

通用脚本位于：

```text
validation/vllm-iluvatar/
```

环境差异仅写入 Git 忽略的 `config.env`。正式服务和性能阶段不使用 validation-only forced-generic 开关。

## 4 SGLang + Ascend

### 4.1 环境要求

- SGLang 0.5.18 及目标 Ascend Runtime；
- 与目标服务一致的 Python、PyTorch 和 torch-npu 环境；
- 可读取的 Ascend 设备映射 sysfs、PCIe sysfs 和 NUMA sysfs；
- 独立可用的模型、设备和服务端口。

### 4.2 功能覆盖

1. 按 `ASCEND_RT_VISIBLE_DEVICES` 的有序设备列表构建设备上下文。
2. 从 Ascend sysfs 映射物理设备 ID 和 BDF。
3. 对全部可见设备执行 BDF、PCIe、NUMA 和 CPU 集合分析。
4. 验证用户显式 NUMA node 优先。
5. 验证 SGLang native NUMA 查询有效时 native 优先。
6. 验证 native 无结果时进入 generic Provider。
7. 验证 SGLang 原始子进程绑核执行器实际运行。
8. 检查 Worker CPU affinity 和 memory policy。
9. 分别验证单设备服务和多设备 TP 服务。
10. 完成真实推理请求后再开展性能对比。

### 4.3 验证入口

后续通用脚本统一放置于：

```text
validation/sglang-ascend/
```

在该目录完成前，不引入依赖特定服务器、容器名或固定路径的临时脚本。

## 5 证据分层

| 等级 | 证据 | 可证明内容 |
|---|---|---|
| L0 | 单元测试、fixture、Mock Runtime | 代码分支、输入校验和接口契约 |
| L1 | 真实框架包、真实系统接口、短生命周期子进程 | Hook 与框架 subprocess 执行链 |
| L2 | 真实设备和真实模型服务 | 对应场景的服务可用性与实际绑核 |
| L3 | 可重复的未绑核/绑核与执行顺序复测 | 固定负载下的性能变化 |

低等级证据不能代替高等级结论。性能报告必须同时引用服务启动、Hook、节点决策、进程绑核和原始 benchmark 数据。

## 6 报告要求

每次正式验收至少记录：

- 插件 commit；
- 框架、Python、Runtime 和驱动版本；
- 模型、可见设备、TP/DP/PP 配置；
- 服务参数和 benchmark 参数；
- 设备到 BDF、NUMA node 和 CPU 集合的映射；
- 服务能起、Hook 生效、绑定生效、性能变化四项独立结论；
- 命令、返回码、结果目录和原始证据文件；
- 未验证或被环境阻塞的边界。
