# Rime-reality-NPU (RR-NPU) Target Model Zoo & 12nm/6nm Performance Analysis

**Rime-reality-NPU** (**RR-NPU**) prioritizes **Visual Perception (2D/3D Geometry, Optical Flow, Dense Foundation ViTs, Contrastive Vision-Language)** while efficiently supporting **On-Device Multimodal VLMs & Compact LLMs** on the unified $2 \times 1024$ MAC + 64-lane VPU + 6 MB SRAM hardware architecture.

> **Explicit Scope Boundary**: High-resolution pixel-restoration networks (e.g., NAFNet / 4K deblurring) remain excluded so the architecture preserves its compact 6 MB SRAM, 64-lane VPU, and 1/4-rate BF16 sweet spot (`~9.1 mm² / 0.62 W` @ TSMC N12, `~4.2 mm² / 0.49 W` @ TSMC N6).

---

## 1. Priority Model Matrix & Hardware Feature Mapping

| Priority | Recipe ID | Model & Typical Input | Compute | Precision Contract | Key Hardware & Compiler Accelerations | N12 @ 700 MHz | N6 @ 1.0 GHz |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| **High (Base)** | `resnet50` | **ResNet-50** (`224×224`) | 4.1 GMACs | 100% `INT8` | `32×32` PE dense Conv2D + 4D Halo DMA + 1-to-2 weight broadcast | **200–240 FPS**<br>*(4.2–4.9 ms)* | **285–340 FPS** |
| **High (New)** | `raft_small` | **RAFT-Small** (`384×512`, 8 iters) | 26 GMACs | `INT8` Corr + `W8A16` GRU | **OP18 2D GridSample** (4-way cache) + **4 MB L2 Tiled 4D Corr** + SFU `sigmoid/tanh` + **CmdQueue 8-Iter Loop** + **OP19 3×3 Unfold** | **22–30 FPS**<br>*(33–45 ms)* | **31–43 FPS** |
| **High (New)** | `raft_large` | **RAFT-Large** (`384×512`, 12 iters) | 150 GMACs | `INT8` Corr + `W8A16` GRU | Same hardware pipeline as RAFT-Small (`12-iter` keyframe high-precision optical flow) | **3.8–5.2 FPS**<br>*(190–260 ms)* | **5.4–7.4 FPS** |
| **High** | `mobileclip_s1` | **MobileCLIP-S1** (`256×256`) | 3.8 GMACs | `INT8` + local `W8A16` | Export-time **Reparam Branch Folding** + `16×64` PE narrow-channel + 64-lane VPU DWConv/GELU | **165–205 FPS**<br>*(4.8–6.0 ms)* | **235–295 FPS** |
| **High** | `mobileclip_s2` | **MobileCLIP-S2** (`256×256`) | 5.4 GMACs | `INT8` + local `W8A16` | Export-time **Reparam Branch Folding** + `16×64` PE + concurrent VPU MHSA/GELU | **115–145 FPS**<br>*(6.8–8.5 ms)* | **165–205 FPS** |
| **High** | `zipdepth` | **ZipDepth NPU** (`384×384`, 6.1M) | 3.0 GMACs | 70% `INT8` + 30% `W8A16` | Reparam folding + `W8A16` continuous depth decoder + `OP18` bilinear upsampling | **145–200 FPS**<br>*(5.0–6.8 ms)* | **205–285 FPS** |
| **High** | `dinov3_vits16` | **DINOv3 ViT-S/16** (`224p / 512p`) | 4.6 / 26 GMACs | 80% `INT8` + 20% `W8A16` | **1 MB L1 FlashAttention-2** + VPU **2D Axial RoPE** + SwiGLU + LayerNorm | **140–180 / 25–34 FPS** | **200–255 / 36–49 FPS** |
| **High** | `dinov3_vitb16` | **DINOv3 ViT-B/16** (`224p / 512p`) | 17.6 / 98 GMACs | 80% `INT8` + 20% `W8A16` | **1 MB L1 FlashAttention-2** + Dual-Core `TP=2` L2 All-Reduce + 2D Axial RoPE + SwiGLU | **37–47 / 7–9 FPS** | **53–67 / 10–13 FPS** |
| **Core Hard** | `vggt_mobile` | **VGGT-Mobile** (`384p`, 1 / 4-view) | 35 / 150 GMACs | 70% `INT8` + 20% `W8A16` + **$\le 10\%$ `BF16`** | **6 MB L1+L2** Intra/Cross-View Alternating Attention + **Native 1/4-Rate BF16** DPT 3D Geometry/Pose Head | **12–18 FPS** (1v)<br>**3.0–4.2 grp/s** (4v) | **17–26 FPS** (1v)<br>**4.3–6.0 grp/s** (4v) |
| **High (Pano)** | `jepa360_vits16_erp` | **Rime-360-JEPA** (`2560×1280` NV12 $\rightarrow$ `512×256` ERP) | 11.8 GMACs | `OP22` NV12$\rightarrow$RGB8 + 75% `INT8` + 25% `W8A16` | **OP22 13-Param OmniRadtanPro Dual-Eye** Phase-Aligned `RGB8` Resampling + **OP19 Circular Wrap-X** + **NV12 Display Writeback** | **115–145 FPS** | **165–205 FPS** |
| **Core (Pano)** | `vggt_pano_6view` | **VGGT-Pano-6View** (`3840×1920` NV12 $\rightarrow$ `6×384²`) | 215 GMACs | `OP22` NV12$\rightarrow$RGB8 + 70% `INT8` + 20% `W8A16` + **$\le 10\%$ `BF16`** | **OP22 6-View IMU Horizon-Stabilized Pinhole** + **4 MB L2 Zero-Spill Global KV** + **NV12 Display Writeback** | **4.2–5.4 grp/s** | **6.0–7.7 grp/s** |
| **Low (New)** | `gemma4_e2b_w4` | **Gemma 4 E2B** *(5.1B tot / 2.3B act)* | 2.3 GMACs/tok | `W4-g32` + `W8A16` Vision | **OP17 Async PLE L1 Prefetch** (~288 KB/tok) + **Shared KV Cache** + Dual RoPE + **Core 1 Power-Gated Decode** | Prefill **380–460**<br>Decode **17–22 tok/s** | Prefill **540–660**<br>Decode **17–22 tok/s**\* |
| **Low (New)** | `gemma_4b_w4` | **Gemma-4B Dense VLM** *(~3.8B act)* | 3.8 GMACs/tok | `W4-g32` + `W8A16` Vision | `1×64×16K` `W4-g32` Fold + Shared/Sliding KV + DINOv3-shared 2D-RoPE Vision + **Core 1 PG Decode** | Prefill **240–300**<br>Decode **11–14 tok/s** | Prefill **340–430**<br>Decode **11–14 tok/s**\* |
| **Low** | `gemma_1p5b_w4` | **Gemma-1.5B** *(~0.85 GB W4)* | 1.5 GMACs/tok | `W4-g32` Online Dequant | Zero-extra-area `W4-g32` + RMSNorm/1D-RoPE/GeGLU + **Core 1 Power-Gated Decode** | Prefill **550–680**<br>Decode **25–31 tok/s** | Prefill **780–970**<br>Decode **25–31 tok/s**\* |

*\*Batch=1 LLM/VLM Decode is strictly external LPDDR bandwidth-bound (32 GB/s baseline), yielding identical decode tok/s across N12 @ 700 MHz and N6 @ 1.0 GHz while Core 1 is power-gated OFF.*

---

## 2. System Memory & Deployment Guidelines

1. **LPDDR Bandwidth & Capacity**: All benchmarks assume **$\ge 32\text{ GB/s}$ effective external memory bandwidth** (64-bit LPDDR4X-4266 or 32-bit LPDDR5-6400). Systems deploying **`gemma4_e2b_w4`** (~3.1–3.4 GB Q4 incl. 2.8B PLE table) or **`gemma_4b_w4`** (~2.7–3.0 GB Q4) alongside concurrent vision models require **6–8 GB minimum system LPDDR**.
2. **RAFT Real-Time Selection**: Use **`raft_small` (8 iterations, 384×512)** for 22–43 FPS real-time robotics/SLAM optical flow tracking; reserve **`raft_large` (12 iterations)** for 4–7 Hz high-precision keyframe correspondence.
3. **VGGT-Mobile BF16 Guardrail**: Keep native 1/4-speed BF16 strictly confined to the final DPT 3D pointmap/camera-pose regression heads ($\le 10\%$ of total GMACs, enforced automatically by `audit_mixed_precision_contract`).
