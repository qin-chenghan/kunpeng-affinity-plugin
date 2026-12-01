# 测试环境矩阵

## 1 文档用途

本文档统一记录鲲鹏 GPU 亲和性插件各测试环境的硬件、操作系统、NUMA、PCIe 拓扑、设备 Runtime、推理框架和验证范围。

本文只记录已有命令输出、验证报告或用户明确提供的信息。尚未取得证据的字段标记为“待确认”，不根据 CPU 型号、BDF 编号或机器名称推断 GPU 拓扑、Runtime 版本或应用兼容性。

NUMA 内存容量和空闲内存属于采集时状态，不作为机器的固定硬件属性；性能测试时如需要，应在具体测试报告中单独记录。

## 2 环境总览

| 环境 | 主机与 NUMA | 加速器 | PCIe 拓扑 | 当前登记的应用场景 | 信息状态 |
|---|---|---|---|---|---|
| 84 | Kunpeng 920 7280Z；2 Socket；4 NUMA；320 CPU | 1× NVIDIA A100 PCIe 40GB | 单卡简单路径，无可见 PCIe Switch；GPU 位于 node1 | NVIDIA A100 基础单卡场景；框架和模型信息待补 | 硬件拓扑已确认 |
| 165 | Kunpeng 920 5250；4 Socket；8 NUMA；192 CPU | 8× Ascend 910B4-1；当前 Qwen3-32B-W8A8 TP=4 使用 4 个设备 | 4 条独立 PCIe 分支，无可见 PCIe Switch；设备实际协商为 16 GT/s x16 | Ascend sysfs Provider、多 NUMA、TP=4 | 硬件、软件版本和目标场景已确认；运行时占用另行记录 |
| 184 | Kunpeng 920 7280Z；2 Socket；4 NUMA；320 CPU | 既有现场记录为 2 张物理 Iluvatar 卡、4 个 Runtime 逻辑设备；本次采集确认 4 个可见 BDF | 两条多级 PCIe Bridge/Switch 分支，包含 PEX88048；设备为 16 GT/s x16 | Iluvatar Runtime Provider；vLLM 单卡和后续 TP=4 场景 | 硬件、容器和框架版本已确认；CoreX 驱动字符串待补 |
| 122 | Kunpeng 920 7270Z；2 Socket；4 NUMA；256 CPU | Iluvatar BI-V150，14 个 Runtime 逻辑设备；物理卡数待确认 | 已确认完整多级 PEX88048 Switch 树；14 个设备均位于 node3、16 GT/s x16 | 应用场景待定义 | 主机、设备身份、拓扑和 NUMA/链路信息已确认；Runtime 版本待补 |

## 3 环境详细信息

### 3.1 环境 84

#### 主机与 NUMA

| 项目 | 值 |
|---|---|
| 主机标识 | 84；主机名待以现场输出为准 |
| 操作系统 | openEuler 24.03 LTS-SP3 |
| 内核 | `6.6.0+` |
| 架构 | `aarch64` |
| CPU | Kunpeng 920 7280Z |
| CPU 拓扑 | 2 Socket；80 核/Socket；2 threads/core；320 逻辑 CPU |
| 在线 CPU | `0-319` |
| NUMA 节点 | 4 |
| NUMA CPU | node0=`0-79`；node1=`80-159`；node2=`160-239`；node3=`240-319` |
| NUMA 距离 | 本地 10；node0/1 为 12；node2/3 为 12；跨区域距离为 35、37、40 |

#### 加速器与 PCIe

| 项目 | 值 |
|---|---|
| 加速器 | NVIDIA A100-PCIE-40GB |
| PCI BDF | `0000:41:00.0` |
| PCI ID | `10de:20f1` |
| GPU NUMA | node1；对应 CPU `80-159` |
| PCIe 链路 | 16 GT/s，x16；当前链路与能力一致 |
| 驱动 | `nvidia`，版本 `595.84` |
| Runtime UUID | `GPU-a4e7039b-5bb1-ffda-ff7c-04b3b7d1e59a` |
| PCIe Switch | `lspci -tv` 未显示中间 PCIe Switch 或多级下游 Bridge |

#### 应用与验证

- 当前已确认硬件属于单卡、简单 PCIe 拓扑场景。
- NVIDIA Runtime 身份、BDF 和 NUMA 归属已确认。
- vLLM/SGLang 版本、模型、TP/DP 配置和插件真实服务验证范围待补充。

### 3.2 环境 165

#### 主机与 NUMA

| 项目 | 值 |
|---|---|
| 主机标识 | 165 |
| 主机名 | `localhost.localdomain` |
| 操作系统 | openEuler 22.03 LTS-SP4 |
| 内核 | `5.10.0-281.0.0.184.oe2203sp4.aarch64` |
| 架构 | `aarch64` |
| CPU | Kunpeng 920 5250 |
| CPU 拓扑 | 4 Socket；48 核/Socket；1 thread/core；192 逻辑 CPU |
| 在线 CPU | `0-191` |
| NUMA 节点 | 8 |
| NUMA CPU | node0=`0-23`；node1=`24-47`；node2=`48-71`；node3=`72-95`；node4=`96-119`；node5=`120-143`；node6=`144-167`；node7=`168-191` |
| NUMA 距离 | 本地 10；同一局部组距离 11；跨组距离 24、25、32、37 等，以现场矩阵为准 |

#### 加速器与 PCIe

| PCIe 分支 | 设备 BDF | NUMA |
|---|---|---:|
| `0000:00` | `0000:01:00.0`、`0000:02:00.0` | 0 |
| `0000:40` | `0000:41:00.0`、`0000:42:00.0` | 2 |
| `0000:80` | `0000:81:00.0`、`0000:82:00.0` | 4 |
| `0000:c0` | `0000:c1:00.0`、`0000:c2:00.0` | 6 |

| 项目 | 值 |
|---|---|
| 加速器 | 8× Ascend 910B4-1 |
| PCIe 拓扑 | 4 条独立 PCIe 分支，每条包含 2 个设备 |
| PCIe Switch | `lspci -tv` 未显示中间 PCIe Switch 或多级下游 Bridge |
| 设备身份映射 | Ascend 驱动 sysfs `devdrv_sysfs_bdf_to_devid` |
| PCIe 链路 | 8 个设备均为 Gen5 32 GT/s x16 链路能力；实际协商为 16 GT/s x16 |
| 驱动与设备节点 | Ascend driver 25.5.1；`devdrv_device_driver`；`/dev/davinci0` 至 `/dev/davinci7` |
| CANN/驱动 | CANN Driver 25.5.1；CANN 8.0.RC3；来源为本次只读环境采集 |

设备索引映射如下；`devid` 与 `npu-smi` 的 NPU index 一致：

| NPU index/devid | BDF | NUMA | 设备节点 |
|---:|---|---:|---|
| 0 | `0000:c1:00.0` | 6 | `/dev/davinci0` |
| 1 | `0000:c2:00.0` | 6 | `/dev/davinci1` |
| 2 | `0000:81:00.0` | 4 | `/dev/davinci2` |
| 3 | `0000:82:00.0` | 4 | `/dev/davinci3` |
| 4 | `0000:01:00.0` | 0 | `/dev/davinci4` |
| 5 | `0000:02:00.0` | 0 | `/dev/davinci5` |
| 6 | `0000:41:00.0` | 2 | `/dev/davinci6` |
| 7 | `0000:42:00.0` | 2 | `/dev/davinci7` |

#### 应用与验证

| 项目 | 值 |
|---|---|
| 模型 | Qwen3-32B-W8A8 |
| 当前权威并行方式 | TP=4 |
| 实际设备使用 | 4 个设备；整机 8 卡未全部使用 |
| SGLang | `sglang-serve-new` 容器内实际为 `0.5.18`；此前 `0.5.17.dev386+gc5bd3d7dc` 结果保持为独立历史记录 |
| Python/PyTorch/torch-npu | Python 3.11.15；PyTorch 2.10.0+cpu；torch-npu 2.10.0 |
| 容器 | `sglang-serve-new`；镜像标识 `quay.io/ascend/sglang:v0.5.18-cann9.0.0-910b` |
| Provider | Ascend sysfs Provider |
| 已覆盖能力 | 短 BDF 解析、逻辑设备到 BDF、BDF 到 NUMA、普通 Engine TP=4 服务路径 |
| 尚缺证据 | 本次环境采集不验证插件 Hook、逐 rank CPU affinity、memory policy、性能或服务兼容性 |

### 3.3 环境 184

#### 主机与 NUMA

| 项目 | 值 |
|---|---|
| 主机标识 | 184；主机名 `controller` |
| 操作系统 | openEuler 22.03 LTS-SP4 |
| 内核 | `5.10.0-326.0.0.227.oe2203sp4.aarch64` |
| 架构 | `aarch64` |
| CPU | Kunpeng 920 7280Z |
| CPU 拓扑 | 2 Socket；80 核/Socket；2 threads/core；320 逻辑 CPU |
| 在线 CPU | `0-319` |
| NUMA 节点 | 4 |
| NUMA CPU | node0=`0-79`；node1=`80-159`；node2=`160-239`；node3=`240-319` |
| NUMA 距离 | 本地 10；node0/1 为 12；node2/3 为 12；跨区域距离为 35、37、40 |

#### 加速器与 PCIe

| PCIe 分支 | 设备 BDF | NUMA |
|---|---|---:|
| `0000:40` | `0000:45:00.0`、`0000:48:00.0` | 1 |
| `0000:aa` | `0000:af:00.0`、`0000:b2:00.0` | 3 |

| 项目 | 值 |
|---|---|
| 物理设备 | 既有现场记录为 2 张 Iluvatar 物理卡；本次只读采集未重新核验物理卡分组 |
| Runtime 设备 | 4 个可见逻辑/PCIe 设备；本次采集不单独推导物理卡与逻辑设备关系 |
| Runtime | CoreX 5.0.0 |
| PCIe 拓扑 | 两条多级 PCIe Bridge/Switch 分支 |
| 可见 Switch | `0000:49:00.0`、`0000:b3:00.0` 分支可见 Broadcom/LSI PEX88048 |
| 设备身份映射 | Iluvatar UUID 通过 `ixsmi` 关联到 PCI BDF |
| PCIe 链路 | `0000:45:00.0`、`0000:48:00.0`、`0000:af:00.0`、`0000:b2:00.0` 均为 16 GT/s x16 |
| GPU NUMA | `45/48` 位于 node1；`af/b2` 位于 node3 |
| 驱动与设备节点 | `iluvatar`；分别对应 `/dev/iluvatar0` 至 `/dev/iluvatar3` |

#### 应用与验证

| 项目 | 值 |
|---|---|
| vLLM | `0.23.0+corex.5.0.0` |
| Python/PyTorch | Python 3.12.11；PyTorch 2.10.0 |
| SGLang | 未安装 |
| 插件 | `kunpeng-affinity` 0.1.0.dev0，editable 安装于容器内源码路径 |
| 容器 | `corex5-v0.23.0`；镜像 `corex:5.0.0` |
| 已形成报告的场景 | vLLM TP=1、单 GPU、真实服务和通用路径验证 |
| 后续权威场景 | Qwen3-32B TP=4，需以对应实测报告作为最终状态依据 |
| Provider | Iluvatar Runtime Provider |
| 已覆盖能力 | UUID/BDF 映射、可见性重排、多级 PCIe 父链、BDF 到 NUMA |
| 尚缺证据 | CoreX 驱动 Runtime 的独立版本字符串；TP=4 权威场景的完整服务验证记录 |

### 3.4 环境 122

#### 主机与 NUMA

| 项目 | 值 |
|---|---|
| 主机标识 | 122；主机名 `localhost.localdomain` |
| 操作系统 | openEuler 22.03 LTS-SP3 |
| 内核 | `5.10.0-182.0.0.95.oe2203sp3.aarch64` |
| 架构 | `aarch64` |
| CPU | Kunpeng 920 7270Z |
| CPU 拓扑 | 2 Socket；64 核/Socket；2 threads/core；256 逻辑 CPU |
| 在线 CPU | `0-255` |
| NUMA 节点 | 4 |
| NUMA CPU | node0=`0-63`；node1=`64-127`；node2=`128-191`；node3=`192-255` |
| NUMA 距离 | 本地 10；node0/1 为 12；node2/3 为 12；跨区域距离为 35、37、40 |

#### 加速器、PCIe 与应用

| 项目 | 值 |
|---|---|
| 加速器 | Iluvatar BI-V150；`ixsmi` 暴露 14 个 Runtime 逻辑设备（PCI ID `1e3e:0003`，驱动 `iluvatar`） |
| 设备身份 | 14 个 Runtime 逻辑设备，UUID 与 `ixsmi` BDF 一一对应 |
| minor number | `ixsmi` 返回 0-13；对应设备节点尚未单独核对 |
| PCIe 拓扑 | 完整 `lspci -tv` 已确认 14 个 Iluvatar 设备均位于一棵多级 PCIe Bridge/Switch 树下，树中可见多个 Broadcom/LSI PEX88048；具体每个逻辑设备对应的物理卡分组仍待确认 |
| 物理卡数量 | 待确认（不能由 184 的双逻辑设备规律推断） |
| 各 BDF 的 NUMA 归属 | 已确认 14 个 BDF 均为 NUMA node3 |
| 各 BDF 的 PCIe 链路速率/宽度 | 已确认 14 个 BDF 均为 16 GT/s、x16；链路状态与能力一致 |
| CoreX / Runtime 版本 | 待确认 |
| vLLM/SGLang 版本、模型、TP/DP 配置和插件验证范围 | 待确认 |

已确认的 14 个设备映射（`ixsmi`，UUID 与 BDF 一一对应）：

| ixsmi index | minor | BDF | UUID |
|---:|---:|---|---|
| 0 | 0 | `0000:89:00.0` | `GPU-da3565b3-6421-5311-9d2d-463a6b0f26d2` |
| 1 | 1 | `0000:8c:00.0` | `GPU-28f128b2-f2e8-50a5-957d-844fb2cc9e6a` |
| 2 | 2 | `0000:92:00.0` | `GPU-2d8156c5-04af-594d-8a11-a0b8d80a74b8` |
| 3 | 3 | `0000:95:00.0` | `GPU-e44cb873-fe70-5be1-87a1-808383512196` |
| 4 | 4 | `0000:9d:00.0` | `GPU-b18ac078-8726-5979-85ca-159b7af5f922` |
| 5 | 5 | `0000:a0:00.0` | `GPU-752a0d11-5782-5911-936a-dbf0f6fb5006` |
| 6 | 6 | `0000:ae:00.0` | `GPU-0ef6256d-fa22-5816-9c55-0bed903bd1da` |
| 7 | 7 | `0000:b1:00.0` | `GPU-322fec21-ec5d-51ab-9dd4-190cd6b1d593` |
| 8 | 8 | `0000:b7:00.0` | `GPU-40fc56c9-19ac-5d6d-9513-9f22c937bceb` |
| 9 | 9 | `0000:ba:00.0` | `GPU-0e9f9ebe-1d6b-5876-93bd-636411799073` |
| 10 | 10 | `0000:c9:00.0` | `GPU-beb21051-1736-5b8f-9929-f7ab46cb7f38` |
| 11 | 11 | `0000:cc:00.0` | `GPU-7daba0e4-a358-5861-9abc-70d2530099ee` |
| 12 | 12 | `0000:d6:00.0` | `GPU-9049212e-08ce-5bc5-8162-1497660beaf6` |
| 13 | 13 | `0000:d9:00.0` | `GPU-a7741fcc-74cc-52ae-8524-945da1e2d562` |

尚待补充的信息：

- 各逻辑设备对应的物理卡分组；
- 各 BDF 对应的建议 CPU 集合（当前仅有 NUMA 归属，未定义插件绑定策略）；
- CoreX / Iluvatar Runtime 版本；
- vLLM/SGLang 版本、模型、TP/DP 配置和插件验证范围。

## 4 统一分类

| 分类 | 环境 | 证据 |
|---|---|---|
| 简单单卡 PCIe | 84 | A100 `0000:41:00.0` 直接位于 bus 41，下游未显示 PCIe Switch；NUMA node1 已确认 |
| 多卡直接 PCIe 分支 | 165 | 8 个 Ascend 设备分布在 4 条独立分支，每条 2 个设备；未显示 PCIe Switch |
| 多级 PCIe Switch | 184、122 | 184 的两条 GPU 分支已确认；122 的完整多级 PEX88048 树和 14 个设备分支已确认 |

## 5 证据文档

- 84：用户提供的 `lspci -tv`、A100 BDF/NUMA/链路/驱动查询输出。
- 165：用户提供的 `lspci -tv`、主机 NUMA 输出、Ascend Provider 现场验证记录，以及 2026-10-20 只读环境采集报告。
- 184：用户提供的 `lspci -tv`、主机 NUMA 输出、Iluvatar vLLM 自验证报告，以及 2026-10-20 只读环境采集报告。
- 122：用户提供的主机、NUMA 输出，完整 `lspci -tv`，`lspci -D -nnk`、`ixsmi -L` 及 query 输出，以及 14 个 BDF 的 NUMA/链路查询；物理卡分组和 Runtime 版本待补。
- vLLM 现有报告：[vllm-tp1-self-validation-report.md](vllm-tp1-self-validation-report.md)。
- SGLang 现有记录：[sglang-ascend-tp4-validation-progress.md](sglang-ascend-tp4-validation-progress.md)。
