# 面向 ViT + LLM + CNN 的推荐 12/6nm 感知多模态 NPU 基线

> **芯片架构立项评审基线文档 | NPU ARCHITECTURE & PPA BASELINE**  
> 需求分析、$2 \times 1024$ MAC 微架构概要设计与 TSMC N12 / N6 工艺映射评估报告

---

## 文档控制信息

| 文档属性 | 规格与说明 | 文档属性 | 规格与说明 |
| :--- | :--- | :--- | :--- |
| **项目名称 / 简称** | **Rime-reality-NPU**（简称 **`RR-NPU`**） | **官方代码仓库** | `https://github.com/openrime/Rime-reality-NPU.git` |
| **文档编号** | `NPU-ARCH-BL-2026-001` | **文档版本** | `v1.1`（新增 RAFT 与 Gemma 4 E2B） |
| **参考 RTL 基线** | `openasic-org/OpenNPU` v1.1.0 (`rtl_160m/`) | **目标工艺节点** | TSMC N12 (`12FFC+`) / TSMC N6 |
| **目标业务域** | 3D 空间几何 + 光流运动感知 + 视觉基础模型 + 端侧多模态 LLM | **编制日期** | 2026 年 12 月 25 日 |
| **核心规格锚点** | $2 \times 1024$ MAC · 64-lane VPU · 6 MB SRAM | **评审状态** | 待架构委员会 / 立项评审会签 |

### 核心立项 KPI 速览

| 计算核心基线 | 片上存储配置 | 推荐 N12 甜点 | 高端 N6 基线 |
| :---: | :---: | :---: | :---: |
| **$2 \times 1024$ MAC** | **6 MB SRAM** | **700 MHz / ~0.62 W** | **1.0 GHz / ~0.49 W** |
| 核内 $4 \times 256$ 分簇 · 多精度 | $2 \times 1\text{ MB}$ L1 + $4\text{ MB}$ 共享 L2 | 2.87 TOPS · ~9.1 $\text{mm}^2$ · 低 NRE | 4.10 TOPS · ~4.2 $\text{mm}^2$ · 4.2 eTOPS/W |

### 核心立项结论（Executive Summary）

1. **开源基线可行性**：基于 `openasic-org/OpenNPU`（v1.1.0，`rtl_160m/`）开展 ASIC 化改造工程风险可控；保留单核 256-PE 黄金验证体系，扩展至 $2 \times 1024$ MAC 逻辑双核（核内 $4 \times 256$ 分簇），可兼顾物理实现、算子利用率与工具链复用。
2. **需求聚焦与增量适配**：在原有 ResNet、MobileCLIP、ZipDepth、DINOv3、VGGT-Mobile、Gemma-1.5B 基础上，**新增 RAFT（光流）与 Gemma 4 E2B（2.3B 有效参数多模态 LLM）**。核心架构（$2 \times 1024$ MAC + 64-lane VPU + 6 MB SRAM）保持不变，仅需在 DMA/VPU 侧以极小面积（N6 约 +0.08 $\text{mm}^2$ / N12 约 +0.15 $\text{mm}^2$）补齐 **2D GridSample（双线性查表采样）** 与 `sigmoid/tanh` 复用通路，即可无痛吃下 RAFT；Gemma 4 E2B 凭借 **PLE（逐层嵌入）** 与 **Shared KV Cache** 特性，在端侧 32 GB/s 带宽下可直接跑出 **17–22 tok/s**。
3. **工艺路线建议**：若目标为机器人/具身智能/边缘计算/车载视觉且首代出货 $< 500$ 万颗，首选 **TSMC N12 @ 700 MHz**（~9.1 $\text{mm}^2$、~0.62 W、NRE 节省 60%–70%、Die Cost 与 N6 几乎打平）；若目标为 AR/AI 眼镜等 0.5 W 强功耗墙穿戴设备或千万级大出货量，则切入 **TSMC N6 @ 1.0 GHz**（~4.2 $\text{mm}^2$、~0.49 W、4.2 eTOPS/W）。

---

## 1. 设计背景、立项目标与架构选型依据

### 1.1 立项背景与 OpenNPU 开源基线评估

端侧智能硬件正加速向“高精深度 + 光流运动估计 + 3D 空间几何 + 视觉基础模型 + 原生多模态小语言模型”的融合感知演进。本基线以开源通用 NPU 仓库 `openasic-org/OpenNPU`（v1.1.0）为起点，评估并定义一套面向商业 ASIC 流片的 12nm/6nm 感知多模态 NPU 规格。

经对 OpenNPU v1.1.0 架构与工程结构的摸底分析，该仓库具备良好的 ASIC 移植基础，工程改造工作量处于高度可控区间：

* **纯 SystemVerilog 与无板卡仿真闭环**：核心代码隔离于 `rtl/`（140/280 MHz）与 `rtl_160m/`（160/320 MHz），与 ZCU102 板级工程解耦，原生支持 Verilator 周期级仿真与 `lint/smoke` 流程，无不可移植的加密硬核依赖。
* **优选 `rtl_160m/` 作为改造基线**：`rtl_160m/` 已完成一轮关键组合路径切分，在 0-ULP 精度与编译产物上与原版完全等价，更利于 ASIC 综合收敛高频时序。
* **高价值软件栈与黄金验证基线**：仓库配套零特化 PyTorch/ONNX 编译器（`opennpu compile`）、非循环二进制符号验证器（`opennpu verify`）以及覆盖 13 个领域、38 个实测 workload 的 0-ULP 校验体系。只要前期在单簇 256-PE 级锁死 64-byte Wire-ABI，即可大幅压缩验证周期。

### 1.2 算力扩展路线多维权衡（为什么收敛至 $2 \times 1024$ MAC）

OpenNPU 原版单阵列规模为 256 MAC（1 GHz 单时钟域下理论峰值为 0.512 TOPS）。面向 4 TOPS 级多模态边缘算力目标，项目前期对单核硬扩（Scale-Up）与多核复制（Scale-Out）共六种候选构型进行了系统性 PPA（6nm @ 50% 利用率、6 MB 总 SRAM 口径）与工程代价权衡：

| 候选扩展方案 | 工作频率 / 算力 | 6nm 总面积 | 6nm 纯核功耗 / 能效 | OpenNPU 改造与 P&R 评价 | 目标负载适配结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$1 \times 4096$ MAC**<br>*(单核硬扩 16×)* | 1.0 GHz<br>8.19 TOPS | 大（绕线膨胀） | 满载优，小算子崩盘 | 近乎重写；0 周期可变形态 Mux 与归约树在 1 GHz 时序崩溃 | **淘汰**：边缘模型 Padding 浪费严重，编译器全毁 |
| **$16 \times 256$ PE**<br>*(极细粒度多核)* | 1.0 GHz<br>8.19 TOPS | 大（控制/SRAM 碎裂） | 访存复用率偏低 | 16 节点组播 NoC 拥塞；直接复制原版 SRAM 会致容量爆炸 | **淘汰**：仅适合多路小流，不匹配大模型 |
| **$8 \times 256$ PE**<br>*(最小改动多核)* | 1.0 GHz<br>4.10 TOPS | 4.2 – 5.0 $\text{mm}^2$ | 0.50 – 0.75 W<br>中位 3.3 eTOPS/W | 单核改造最小；但顶层 8 核互联拥塞、L1 仅 256 KB 偏碎 | **备选**：仅用于极低前端人力的验证性流片 |
| **$4 \times 512$ PE**<br>*(通用均衡甜点)* | 1.0 GHz<br>4.10 TOPS | 3.7 – 4.4 $\text{mm}^2$ | 0.42 – 0.62 W<br>中位 4.0 eTOPS/W | $2 \times 2$ 对称布局后端极佳；支持 4 路异构小 CNN 并发 | **次选**：适合安防 IPC / 轻量 CNN 多路并发 |
| **$4 \times 1024$ PE**<br>*(降频降压版)* | 0.5 GHz<br>4.10 TOPS | 4.7 – 5.7 $\text{mm}^2$ | 0.30 – 0.44 W<br>中位 5.6 eTOPS/W | 0.60 V 低压签核复杂（LVF 悲观度大、SRAM $V_{\min}$ 需双电源轨） | **特定场景**：仅限极端毫瓦级电池穿戴设备 |
| **$2 \times 1024$ MAC**<br>*(本基线推荐)* | 1.0G / 700M<br>4.10 / 2.87 TOPS | **3.9 – 4.6 $\text{mm}^2$**<br>*(含混合精度与采样)* | **0.42 – 0.58 W (N6)**<br>中位 **4.2 eTOPS/W** | 核内 $4 \times 256$ 分簇防拥塞；左核-中 L2-右核极简互联；单核 1 MB L1 | **最优解**：维度契合 ViT/LLM/RAFT，兼顾最小面积与最高复用率 |

### 1.3 需求边界界定与架构减负收益

本基线继续明确 **排除高分辨率像素级图像恢复网络（如 NAFNet）**，保留 6 MB SRAM、64-lane VPU 与 1/4 速 BF16 的紧凑黄金配置；针对新增的 **RAFT** 与 **Gemma 4 E2B**，仅做精准的增量硬件补齐（2D GridSample 采样单元），不引入整体面积与功耗膨胀。

---

## 2. 业务需求范围与目标模型算子画像

### 2.1 八大典型目标模型与硬件诉求映射

| 模型类别 | 代表模型 | 优先级 | 核心算子与访存特征 | 推荐精度策略 | 核心硬件诉求 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **标准密集 CNN** | ResNet-50 | 高（基线） | $3 \times 3$ / $1 \times 1$ 标准卷积、Residual Add；算术强度高 | 纯 INT8 | $32 \times 32$ 主阵列满载执行，验证基础卷积效率 |
| **轻量多模态编码** | MobileCLIP (S1/S2) | 高 | 重参数化混合结构（浅层 DW/PW Conv + 深层 MHSA）+ 文本编码 | INT8 主干 + 局部 W8A16 | 导出期折叠重参数化分支；VPU 并发消化浅层 DWConv 与 GELU |
| **轻量单目深度** | ZipDepth (NPU 版) | 高 | 6.1M 重参数化轻量化编解码 + Nearest/Bilinear 混合上采样 | 70% INT8 + 30% W8A16 | 解码端 W8A16 保护深度回归连续性；VPU 辅助双线性插值 |
| **光流运动估计** | **RAFT** *(新增)*<br>*(Small / Large)* | 高 | 特征编码 + **4D Correlation Volume** + **多尺度 2D 查表采样（GridSample）** + **ConvGRU 迭代更新**（6–12 次）+ Convex 上采样 | 编码/相关 INT8 + GRU/光流累加 W8A16/BF16 | **新增 2D GridSample（Gather+双线性插值）硬件单元**；VPU SFU 复用支持 `sigmoid/tanh`；L2 支撑按需分块相关计算 |
| **视觉基础大模型** | DINOv3 (ViT-S/B) | 高 | Patch-16 ViT、2D RoPE、SwiGLU、LayerNorm、高分辨率稠密特征 | 80% INT8 + 20% W8A16 | 1 MB 私有 L1 支撑 FlashAttention；硬件 SFU 加速 Softmax/Norm/RoPE |
| **3D 空间几何模型** | VGGT-Mobile | **核心难点** | 帧内 + 跨帧全局交替 Attention + DPT 稠密几何/位姿预测头 | 70% INT8 + 20% W8A16 + 10% BF16 头 | 6 MB L1+L2 防止多视角长序列溢出；原生 BF16 兜底 3D 几何精度 |
| **端侧多模态 LLM** | **Gemma 4 E2B** *(新增)* | 中/低 | 总参 5.1B / **有效激活 2.3B（PLE 逐层嵌入）**；512 滑窗+全局交替 Attention、双 RoPE、**Shared KV Cache**、视觉/音频编码器 | W4A8 (`W4-g32` 在线反量化) + 视觉编码器 W8A16 | 复用 `W4-g32` 与双 RoPE VPU；**PLE 查表放 CPU/DMA 异步预取**；Shared KV 大幅降低长上下文 DDR 压力 |
| **轻量纯文本 LLM** | Gemma-1.5B | 低 | RMSNorm、1D RoPE、GeGLU、GQA；Batch=1 Decode 极度受限带宽 | W4A8 (`W4-g32` 反量化) | 零新增面积复用 OpenNPU 原生 `W4-g32`；Decode 阶段支持单核 Power Gating |

### 2.2 核心技术瓶颈剖析与架构应对原则

* **瓶颈一（新增）：RAFT 的 4D 相关体访存与非规则 2D 查表采样（Correlation Lookup）**  
  RAFT 在 $1/8$ 分辨率下构建全对全 4D 相关金字塔（384×512 输入下 FP16 全量存储达 ~18 MB），且每次 ConvGRU 迭代需按动态光流偏移 $(x+u, y+v)$ 进行非规则 $9 \times 9$ 邻域双线性插值采样。  
  *架构对策*：
  1. **硬件补齐 2D GridSample**：在 DMA/L1 访存路径新增轻量级 **2D Gather + 双线性插值引擎**，避免采样算子回退至 CPU 导致帧率崩盘；
  2. **按需/分块相关计算（On-the-fly / Tiled Correlation）**：利用 4 MB 共享 L2 对相关体按块计算与缓存，避免 18 MB 全量 4D 矩阵反复冲刷片外 DDR；
  3. **ConvGRU 迭代防漂移**：光流残差累加与 GRU 门控使用 **W8A16**，VPU 利用已有 `exp2`/`rcp` 硬件顺带实现 `sigmoid/tanh`。
* **瓶颈二（新增）：Gemma 4 E2B 的 PLE 内存占用与多模态流水协同**  
  Gemma 4 E2B 总参数达 5.1B（Q4 约 3.1–3.4 GB 内存），但其中约 2.8B 为 **Per-Layer Embeddings（PLE）** 查表参数，单 Token 推理实际参与矩阵乘法的有效参数仅 **2.3B**（W4-g32 权重带宽仅 ~1.3 GB/tok），且尾部多层采用 **Shared KV Cache**。  
  *架构对策*：PLE 查表访存量极小（每 Token 仅读数百 KB），由 Host/DMA 异步从 DDR 查表预取注入 L1，不占用 NPU 宝贵的片上 SRAM；主干 2.3B 矩阵计算直接复用 OpenNPU `W4-g32` 与核级 Power Gating；内置视觉编码器（可变宽高比 + 2D RoPE）与 DINOv3 共享同一套硬件加速路径。
* **瓶颈三：VGGT-Mobile 多视角长序列 Attention 与 3D 几何回归精度**  
  通过单核 1 MB L1 + 共享 4 MB L2 保证 FlashAttention 片上闭环，并配置 1/4 速原生 BF16 精确覆盖几何回归头（算法侧严控 BF16 算子占比 $\le 10\%$）。
* **瓶颈四：DINOv3 激活异常值与密集非线性算子**  
  主阵列提供半速 W8A16 兜底敏感投影层，配合 64-lane BF16 VPU 与单周期流水硬件 SFU，彻底避免非矩阵算子拖死 PE 阵列。

---

## 3. 总体架构概要设计（$2 \times 1024$ MAC 基线）

本基线采用 **“逻辑双核、物理四簇、对称共享 L2、统一单时钟域”** 的微架构方案。整体拓扑如下：

```mermaid
flowchart TB
    subgraph NPU["NPU 子系统（总计 2048 MAC · 64-lane VPU · 6 MB SRAM · 统一单时钟域）"]
        SCHED["顶层硬件 Command Queue / 轻量级 RISC-V 调度核 (~50K 门)<br/>+ 双核硬件同步 (Hardware Barrier) · 支撑 RAFT 多迭代与 PLE 异步预取"]

        subgraph C0["NPU Core 0 (Always-On / 常开核)"]
            PE0["1024 MAC 可重构 PE 阵列 (4×256 物理分簇)<br/>0周期形态: 32×32 | 16×64 | 1×64×16K(W4-g32)<br/>精度: 1.0× INT8 | 0.5× W8A16 | 0.25× BF16"]
            VPU0["32-lane SIMD VPU (BF16/FP32/INT16/INT8)<br/>硬件 SFU (exp2/rcp/rsqrt → Softmax/Sigmoid/Tanh/RoPE)"]
            L10["1 MB 私有 L1 SRAM (双缓冲 + FlashAttention 常驻)<br/>Foundry Memory Compiler · MBIST/Repair"]
        end

        subgraph MID["中央共享存储与互联（对称极短走线）"]
            L2["4 MB 共享 L2 SRAM<br/>双核 TP=2 归约 · VGGT 多视角缓存 · RAFT 分块相关体"]
            XBAR["1-to-2 硬件组播 Crossbar<br/>单次读取 → 双核同步广播"]
            DMA["统一 DMA 引擎 + Seg-MMU + 2D GridSample 采样单元<br/>收敛为标准 128/256-bit AXI4 Master · 支持 RAFT 查表与 3×3 Unfold"]
        end

        subgraph C1["NPU Core 1 (Power-Gated / 可关断核)"]
            PE1["1024 MAC 可重构 PE 阵列 (4×256 物理分簇)<br/>0周期形态: 32×32 | 16×64 | 1×64×16K(W4-g32)<br/>精度: 1.0× INT8 | 0.5× W8A16 | 0.25× BF16"]
            VPU1["32-lane SIMD VPU (BF16/FP32/INT16/INT8)<br/>硬件 SFU (exp2/rcp/rsqrt → Softmax/Sigmoid/Tanh/RoPE)"]
            L11["1 MB 私有 L1 SRAM (双缓冲 + FlashAttention 常驻)<br/>Foundry Memory Compiler · MBIST/Repair"]
        end
    end

    SOC["SoC NoC / 128-bit 或 256-bit AXI4 总线 ↔ 外部 LPDDR4X / LPDDR5 (推荐有效带宽 ≥ 32 GB/s，容量 ≥ 6–8 GB)"]

    SCHED --> C0
    SCHED <--> MID
    SCHED --> C1
    C0 <--> XBAR
    C1 <--> XBAR
    L2 <--> XBAR
    XBAR <--> DMA
    DMA <--> SOC
```

### 3.1 计算阵列（PE Array）与多精度重构设计

* **物理分簇拓扑（每核 $4 \times 256$ PE）**：以 OpenNPU 验证成熟的 256-PE 为基本物理子簇，每核集成 4 个子簇构成 1024 MAC，规避高频核内绕线拥塞并支持单簇级黄金回归。
* **面向多模态负载的 0 周期三形态重构**：
  * **主力 GEMM / Conv 形态（$32 \times 32$）**：4 簇联动聚合，主导 ResNet、DINOv3、VGGT-Mobile、RAFT 相关矩阵乘与 Gemma Prefill。
  * **细粒度轻量化形态（$16 \times 64$ 或 $4 \times 16 \times 16$）**：抑制 MobileCLIP、ZipDepth 与 RAFT ConvGRU 窄通道层的 Padding 浪费。
  * **低优先级 Decode 形态（$1 \times 64 \times 16\text{K}$ 或 $4 \times 16 \times 16\text{K}$）**：挂载零额外乘法器开销的 `W4-g32` 在线反量化逻辑，服务 Gemma 4 E2B 与 Gemma-1.5B 自回归解码。
* **同阵列可重构多精度配比**：
  * **INT8 / W4A8**：满速 $1.0\times$（2048 MAC/cycle）。
  * **W8A16（INT8 权 $\times$ INT16/BF16 激活）**：半速 $0.5\times$（1024 MAC/cycle），覆盖 DINOv3 异常值、ZipDepth 解码与 RAFT ConvGRU 迭代累加。
  * **原生 BF16 / FP16**：四分之一速 $0.25\times$（512 MAC/cycle），专供 VGGT-Mobile 3D 几何回归头与极少数敏感层。

### 3.2 向量引擎（VPU）与硬件特殊函数单元（SFU）

* **均衡吞吐配比**：每核配置 **32-lane SIMD VPU**（总计 **64-lane**），维持 $32:1$ 配比，支持 BF16 / FP32 / INT16 / INT8，保持 `DMA ‖ PE ‖ VPU` 三级并发流水。
* **专用硬件 SFU 指令**：内置单周期流水的 `exp2`、`rcp`、`rsqrt` 硬件单元，直接支撑 Online Softmax、LayerNorm/RMSNorm、SwiGLU/GeGLU、1D/2D RoPE（含 Gemma 4 比例 RoPE）、双线性插值，并**零额外面积复用支持 RAFT ConvGRU 所需的 `sigmoid` 与 `tanh`**。

### 3.3 存储层级、互联布局与新增采样单元

* **两级 6 MB 片上 SRAM 体系**：划分为 **$2 \times 1\text{ MB}$ 私有 L1 SRAM** 与 **4 MB 共享 L2 SRAM**。
* **“左核 — 中央 L2 — 右核”对称布局**：配 2 端口 **1-to-2 硬件组播 Crossbar**，支持双核权重/激活广播。
* **DMA 增量升级（面向 RAFT）**：在统一 128/256-bit AXI4 DMA 引擎中集成轻量级 **2D GridSample（Gather + 双线性插值）与 $3 \times 3$ Unfold 辅助单元**，专门加速 RAFT 多尺度相关金字塔查表与 Convex 上采样，逻辑增量极小（N6 约 +0.08 $\text{mm}^2$，N12 约 +0.15 $\text{mm}^2$）。
* **核级电源门控（Power Gating）**：Core 1 规划独立可关断电源域；在 Gemma 4 E2B / Gemma-1.5B Decode 期间关断 Core 1，仅留 Core 0 运行。

### 3.4 片上硬件调度与软件工具链复用策略

* **片上硬件 Command Queue**：顶层集成硬件 Command Queue（或 ~50K 门轻量 RISC-V 调度核）与核间 Hardware Barrier，接管整帧多 Stage 自动调度及 **RAFT 6–12 次 ConvGRU 循环迭代**，彻底消除 Host 逐段下发开销。
* **编译器增量演进**：复用 OpenNPU 前端与 `opennpu verify`；导出期折叠 MobileCLIP/ZipDepth 重参数化分支；在 IR 层沉淀 **FlashAttention 融合模板**、**RAFT 分块相关体调度模板**、**Gemma 4 Shared KV Cache 复用逻辑** 与 **PLE 异步预取管线**。

---

## 4. 工艺映射与 PPA 深度评估（TSMC N12 vs. N6）

### 4.1 TSMC N6 与 N12 三档核心配置 PPA 全景对比

> **统一基准**：$2 \times 1024$ MAC + 64-lane VPU + 6 MB SRAM + W8A16/BF16 + 2D GridSample、85°C Typical、INT8 主导负载 **50% 有效利用率**，功耗口径为 NPU 纯核（不含片外 DDR）。

| 评估指标 | TSMC **N6 @ 1.0 GHz**<br>*(高性能 / 低功耗基线)* | TSMC **N12 @ 1.0 GHz**<br>*(工艺主频冲顶版)* | TSMC **N12 @ 700 MHz**<br>*(推荐高性价比甜点)* |
| :--- | :--- | :--- | :--- |
| **峰值算力 (INT8 / W8A16 / BF16)** | 4.096T / 2.048T / 1.024T | 4.096T / 2.048T / 1.024T | **2.867T / 1.434T / 0.717T** |
| **50% 利用率有效算力** | 2.048 eTOPS | 2.048 eTOPS | **1.434 eTOPS** |
| **典型工作电压** | 0.75 V *(低压 DVFS 可至 0.65 V)* | 0.80 – 0.85 V *(需 LVT/ULVT)* | **0.72 – 0.75 V** *(时序余量充裕)* |
| **逻辑面积** *(~9.5–11.5M 门)* | 0.90 – 1.15 $\text{mm}^2$ | 2.30 – 2.90 $\text{mm}^2$ | **2.20 – 2.65 $\text{mm}^2$** |
| **6 MB SRAM 宏单元面积** | 2.65 – 2.95 $\text{mm}^2$ | 5.40 – 6.20 $\text{mm}^2$ | **5.40 – 6.20 $\text{mm}^2$** |
| **NPU 子系统总面积** *(含 Halo/互联)* | **3.9 – 4.6 $\text{mm}^2$** *(中位 4.2)* | 8.6 – 10.3 $\text{mm}^2$ *(中位 9.4)* | **8.4 – 9.9 $\text{mm}^2$** *(中位 9.1)* |
| **50% 利用率纯核功耗** | **0.42 – 0.58 W** *(中位 0.49 W)*<br>*0.65V 低压：0.33 – 0.45 W* | 0.85 – 1.20 W *(中位 1.00 W)* | **0.52 – 0.72 W** *(中位 0.62 W)* |
| **纯核有效能效比 (eTOPS/W)** | **3.5 – 4.9** *(中位 4.2；低压 ~5.3)* | 1.7 – 2.4 *(中位 2.0)* | **2.0 – 2.7** *(中位 2.3)* |
| **功率密度（发热集中度）** | ~0.12 $\text{W/mm}^2$ | ~0.11 $\text{W/mm}^2$ | **~0.07 $\text{W/mm}^2$** *(散热极温和)* |
| **单颗 NPU 硅片成本 (Die Cost)** | 基准 $1.0\times$ | ~$0.95 - 1.05\times$ *(几乎打平)* | ~$0.95\times$ *(几乎打平)* |
| **Full Mask + IP + 签核 NRE 投入** | 基准 $1.0\times$ *(含多层 EUV)* | ~$0.30 - 0.40\times$ | **~$0.30 - 0.40\times$** *(节省 60%–70%)* |
| **后端时序收敛与签核难度** | 低 *(1.0 ns 余量足)* | 中偏高 *(需补 1 级流水线)* | **极低** *(1.43 ns 轻松签核)* |

### 4.2 工艺路线立项选型建议

* **首选 TSMC N12 @ 700 MHz（预留 800 MHz Boost）**：适用于具身智能/服务机器人、边缘计算盒、无人机、工业质检相机、车载辅驾视觉及年出货量 $< 500$ 万颗的第一代商业流片。以 1/3 的 NRE 投入和极低后端风险，换取 ~0.62 W 纯核功耗与几乎打平的单颗 Die Cost。
* **选择 TSMC N6 @ 1.0 GHz（0.65 V 低压优化）**：适用于 AR/AI 眼镜、轻量化头显、穿戴设备等对 0.5 W 功耗墙与极小封装有硬约束的产品，或明确规划千万级以上大出货量、整颗 SoC 已锁定 6nm 节点的平台。

---

## 5. 典型模型性能预估与系统带宽分析

### 5.1 N12 @ 700 MHz 基线典型模型延迟与帧率估算

> **测算条件**：Batch=1、含片上硬件 Command Queue 调度（0.3–0.5 ms）、系统有效外部带宽 **32 GB/s**（如 64-bit LPDDR4X 或 32-bit LPDDR5），按混合精度真实吞吐折算。

| 目标模型（典型变体与输入） | 估算计算量 | 推荐精度策略 | 预期单次延迟<br>*(N12 @ 700 MHz)* | **预期吞吐 / 帧率**<br>*(N12 @ 700 MHz)* | N6 @ 1.0 GHz<br>参考增益 (~$1.43\times$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ResNet-50** *(224×224)* | ~4.1 GMACs | 纯 INT8 | 4.2 – 4.9 ms | **200 – 240 FPS** | 285 – 340 FPS |
| **MobileCLIP-S1** *(256×256)* | ~3.8 GMACs | INT8 + 局部 W8A16 | 4.8 – 6.0 ms | **165 – 205 FPS** | 235 – 295 FPS |
| **MobileCLIP-S2** *(256×256)* | ~5.4 GMACs | INT8 + 局部 W8A16 | 6.8 – 8.5 ms | **115 – 145 FPS** | 165 – 205 FPS |
| **ZipDepth NPU 版** *(384×384)* | ~3.0 GMACs | 70% INT8 + 30% W8A16 | 5.0 – 6.8 ms | **145 – 200 FPS** | 205 – 285 FPS |
| **RAFT-Small** *(384×512, 8 iters)* | ~26 GMACs | 编码/相关 INT8 + GRU W8A16 | 33 – 45 ms | **22 – 30 FPS** | **31 – 43 FPS** |
| **RAFT-Large** *(384×512, 12 iters)* | ~150 GMACs | 编码/相关 INT8 + GRU W8A16 | 190 – 260 ms | **3.8 – 5.2 FPS** | **5.4 – 7.4 FPS** |
| **DINOv3 ViT-S/16** *(224p / 512p)* | 4.6 / 26 GMACs | 80% INT8 + 20% W8A16 | 5.5–7.0 / 29–39 ms | **140–180 / 25–34 FPS** | 200–255 / 36–49 FPS |
| **DINOv3 ViT-B/16** *(224p / 512p)* | 17.6 / 98 GMACs | 80% INT8 + 20% W8A16 | 21–27 / 110–145 ms | **37–47 / 7–9 FPS** | 53–67 / 10–13 FPS |
| **VGGT-Mobile** *(~100M, 384p)*<br>单帧流式 / 4 视角 | ~35 / ~150 GMACs | 70% INT8 + 20% W8A16 + 10% BF16 头 | 55–80 ms *(单帧)*<br>240–330 ms *(4 视角)* | **12–18 FPS** *(单帧)*<br>**3.0–4.2 组/秒** *(4 视角)* | 17–26 FPS *(单帧)*<br>4.3–6.0 组/秒 |
| **Gemma 4 E2B** *(W4-g32, 2.3B 有效)*<br>~1.3 GB 激活权重 / ~3.2 GB 总内存 | 2.3 GMACs/tok | W4A8 *(在线反量化)* + Shared KV | 512 tok TTFT:<br>1.10 – 1.35 s | **Prefill: 380–460 tok/s**<br>**Decode: 17–22 tok/s** | Prefill: 540–660 tok/s<br>Decode: 17–22 tok/s\* |
| **Gemma-1.5B** *(W4-g32, 低优先级)*<br>~0.85 GB 权重 | 1.5 GMACs/tok | W4A8 *(在线反量化)* | 512 tok TTFT:<br>0.75 – 0.95 s | **Prefill: 550–680 tok/s**<br>**Decode: 25–31 tok/s** | Prefill: 780–970 tok/s<br>Decode: 25–31 tok/s\* |

*\*注：Gemma 4 E2B 与 Gemma-1.5B 的 Batch=1 Decode 均为纯片外 DDR 带宽受限，N12 @ 700 MHz 与 N6 @ 1.0 GHz 吞吐一致。*

### 5.2 性能边界与系统级约束

* **RAFT 实时性选型**：在 N12 @ 700 MHz 下，**RAFT-Small（8 次迭代）** 可在 384×512 下跑出 **22–30 FPS**（若降至 6 次迭代或 256×384 分辨率可轻松突破 40+ FPS），非常适合机器人光流/SLAM 实时跟踪；**RAFT-Large** 计算量高达 ~150 GMACs，仅适用于 4–5 Hz 关键帧高精度光流估计。
* **Gemma 4 E2B 的整机内存容量门槛**：虽然 Gemma 4 E2B 单 Token 有效计算参数仅 2.3B，但因其包含 2.8B PLE 参数与多模态编码器，Q4 量化权重总占用约 **3.1–3.4 GB**，加上操作系统与视觉模型常驻内存，**整机 LPDDR 容量建议至少配置 6–8 GB**。
* **严控 VGGT-Mobile 的 BF16 算子占比**：1/4 速 BF16 吞吐下，10% 的 BF16 计算量会消耗约 30% 的总推理时间，需通过算法契约锁死 BF16 占比上限。

---

## 6. 基于 OpenNPU 的 ASIC 化实施路径、工作量与风险管控

### 6.1 核心 RTL 改造点与工作量拆解

以 OpenNPU v1.1.0 的 `rtl_160m/` 为起点完成 ASIC 化并扩展至 $2 \times 1024$ MAC 双核基线（含 2D GridSample），预计需要 **3–4 名核心前端/验证工程师协同推进约 18–22 周** 完成 RTL 冻结（RTL Freeze）：

| 改造模块 | OpenNPU 原版现状 | ASIC 化与双核扩展改造内容 | 工作量占比 | 工程风险等级 |
| :--- | :--- | :--- | :---: | :--- |
| **1. 片上存储体系重构** | 637.5 BRAM36 (~2.87 MB)，含部分初值 LUT | 封装 Foundry SRAM Wrapper，生成 SP/2P Macro 并重构为 $2 \times 1\text{ MB}$ L1 + $4\text{ MB}$ L2；清理 `$readmemh` 初值；预留 MBIST/Repair | ~28% | 中 *(重点排查真双口 TDP 拆解)* |
| **2. 时钟域收敛与功耗架构** | 160 / 320 MHz 1:2 双频，缺少细粒度门控 | 合并为统一单时钟域（700 MHz 或 1.0 GHz），简化 CTS/CDC；补齐分级 ICG、操作数隔离及 Core 1 核级 Power Gating | ~18% | 中低 *(单时钟域显著降低签核风险)* |
| **3. 阵列分簇与混合精度** | 单核 256-DSP 阵列，8-lane VPU | 剥离 Xilinx DSP 打包写法，基于 256-PE 拼装 $4 \times 256$ 分簇核；扩展 W8A16 与 1/4 速 BF16 通路；扩宽至 32-lane VPU + 硬件 SFU（含 `sigmoid/tanh`） | ~20% | 中 *(需保证累加树时序)* |
| **4. 互联、DMA 与 2D 采样** | 6-port 40-bit DMA (`4×HP+2×HPC`)，Host 逐段下发 | 收敛为标准 128/256-bit AXI4；设计 1-to-2 组播 Crossbar；**新增 2D GridSample + $3 \times 3$ Unfold 单元**；新增顶层硬件 Command Queue 与核间 Barrier | ~19% | 中低 *(重点验证 GridSample 边界条件)* |
| **5. ASIC 签核规范清理** | FPGA 风格初值与同步复位 | 清理声明处初值与 X-prop；统一异步复位同步释放（ARSR）；清零 SpyGlass Lint/CDC/RDC 违例；满足 Scan/MBIST DFT 规则 | ~15% | 中低 *(常规成熟流程)* |

### 6.2 分阶段里程碑规划（共 18–22 周至 RTL Freeze）

| 实施阶段 | 预计周期 | 核心交付物 | 阶段准出标准（Exit Criteria） |
| :--- | :--- | :--- | :--- |
| **Phase 0：源码摸底与架构冻结** | 第 1–2 周 | `rtl_160m/` 原语与存储扫描报告；黑盒 SRAM 基线综合报告；双核架构 Spec v1.1 | 明确真双口 SRAM/初值表清单；拿到目标工艺黑盒综合门数与最差路径报告 |
| **Phase 1：单簇 256-PE ASIC 等效改造** | 第 3–8 周 | 单时钟域、标准 SRAM Wrapper、ARSR/ICG 合规的 256-PE ASIC RTL | 锁死原版 64-byte Wire-ABI；100% 通过 OpenNPU 38 个 workload 0-ULP 回归与 LEC |
| **Phase 2：双核 $2 \times 1024$ 与新增算子扩展** | 第 9–15 周 | $2 \times (4 \times 256)$ PE 阵列、W8A16/BF16、64-lane VPU/SFU、6 MB L1/L2、2D GridSample 与 Command Queue | 单核/双核 UVM 回归覆盖率 $\ge 95\%$；Bit-true 黄金参考模型（含 RAFT 采样）精度对拍通过 |
| **Phase 3：全链路验证与前后端交接** | 第 16–22 周 | DFT/MBIST 插入后网表；Lint/CDC/RDC/UPF 签核包；8 类目标模型端到端仿真报告 | Lint/CDC/RDC 零违例；8 类模型关键层仿真周期、功耗与精度全部达标 |

### 6.3 关键技术风险登记与缓解措施

| 风险编号 | 潜在风险描述 | 影响范围 | 应对与缓解措施 |
| :--- | :--- | :--- | :--- |
| **R-01** | VGGT-Mobile / DINOv3 / RAFT 在混合精度下掉点，迫使 BF16 占比超标 | 产品精度与实时性 | Phase 0 同步启动算法侧 Fake-Quant 验证，锁死分层精度清单与 10% BF16 上限契约 |
| **R-02** | RAFT 4D 相关体全量落盘 DDR 引发带宽暴涨，或 GridSample 访存冲突拉低效率 | 光流帧率与系统功耗 | 编译器采用分块/按需相关体调度常驻 L2；GridSample 引擎内置 L1 行缓存与 Bank 冲突仲裁 |
| **R-03** | Gemma 4 E2B 的 PLE 参数（~2.8B）占用大量 DDR 容量，超出低配 SoC 内存预算 | 整机 BOM 成本 | 明确系统规格：若需跑 Gemma 4 E2B，整机 LPDDR 容量下限设为 6–8 GB，PLE 查表由 Host/DMA 异步预取 |
| **R-04** | OpenNPU 原版 BRAM 存在大量真双口（TDP）或 N12 下 6 MB SRAM 面积超预算 | Die Area 与成本 | 摸底阶段拆分非必要 TDP；RTL 参数化支持 L2 容量可配（3 MB / 4 MB），Phase 1 末定型 |
| **R-05** | NPU 与 Host 协同调度残留软件长尾，导致 RAFT 多迭代与高帧率视觉模型 E2E 掉速 | 系统级端到端体验 | 顶层强制集成硬件 Command Queue + 核间 Barrier，Phase 3 建立含 AXI4/DDR 延迟的 E2E 仿真基线 |

---

## 7. 立项评审待决策事项（Action Items）

- [ ] **决策 1（工艺与主频锚定）**：确认首代流片工艺采用 **TSMC N12 @ 700 MHz**（保留 800 MHz Boost）还是直接切入 **TSMC N6 @ 1.0 GHz**。
- [ ] **决策 2（RAFT 版本与分辨率锚定）**：确认光流业务采用 **RAFT-Small（384×512 @ 22–30 FPS）** 还是 **RAFT-Large（关键帧 4–5 FPS）**，并锁定是否采用 Convex 上采样或 Bilinear 替代方案。
- [ ] **决策 3（整机 LPDDR 规格对齐）**：若 Gemma 4 E2B 纳入必选交付，需与 SoC 系统组确认外部内存容量 $\ge 6\text{–}8\text{ GB}$ 且有效带宽 $\ge 32\text{ GB/s}$。
- [ ] **决策 4（算法精度契约）**：请算法团队在 2 周内输出 ZipDepth、RAFT、DINOv3 与 VGGT-Mobile 的分层量化模拟报告，最终确认 1/4 速 BF16 占比约束（$\le 10\%$）。
- [x] **决策 5（已落地：剥离 GPLv2 Linux 直驱，升级片上 RV32IMC + 用户态无锁 SQ/CQ 自治调度 — 方案 3）**：全仓已 100% 剔除 `GPL-2.0-only` 内核模块（转为 100% 纯 `Apache-2.0` 可插拔物理内存抽象 `CARVEOUT` / `DMA_HEAP` / `IO_COHERENT`），并在控制平面集成单时钟 **片上 `RV32IMC` 调度微核（`~45K` 门 + `32 KB` 单口 ITCM/DTCM）+ 双优先级无锁共享内存 `SQ/CQ` Doorbell + 相机 ISP 帧同步硬件直触发**，消除 Linux 逐阶段中断唤醒开销并支持视觉任务毫秒级抢占后台 VLM。
