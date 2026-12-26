# Rime-reality-NPU (RR-NPU) Compiler Toolchain, Wire-ABI Extensions & Symbolic Verifier

**Rime-reality-NPU** (**RR-NPU**) adapts the zero-model-specialization **OpenNPU Python Compiler & Formal Verifier** (`python/opennpu/`) to target scalable 12nm/6nm ASIC profiles while maintaining **100% backward compatibility** with the frozen 64-byte OpenNPU v1.0 Wire-ABI (`0x4E315047`).

---

## 1. CLI Quick Reference (`rrnpu` & `opennpu` Dual-Track Entry Points)

`Rime-reality-NPU` exposes **`rrnpu`** (`import rrnpu`) as the primary brand CLI and Python SDK while keeping **`opennpu`** (`import opennpu`) 100% supported as a drop-in toolchain alias:

```bash
# 1) Inspect registered 12nm/6nm RR-NPU profiles (rrnpu_1x256 .. rrnpu_4x1024, plus asic_* aliases)
rrnpu list-profiles

# 2) Inspect all Model Zoo recipes (including RAFT, MobileCLIP, ZipDepth, DINOv3, VGGT-Mobile, Gemma-4B)
rrnpu list-recipes
rrnpu compile --recipe raft_small --hw-profile rrnpu_n12_700m --dry-run
rrnpu compile --recipe vggt_mobile --hw-profile rrnpu_n6_1ghz --dry-run
rrnpu compile --recipe gemma4_e2b_w4 --hw-profile rrnpu_n12_700m --dry-run
rrnpu compile --recipe gemma_4b_w4 --hw-profile rrnpu_n6_1ghz --dry-run

# 3) Compile deterministic zero-weight architectural fragments & run strict formal binary verification
opennpu compile --recipe raft_small --tiny --hw-profile asic_n12_700m --out ./build/raft_bundle
opennpu verify ./build/raft_bundle --strict

# 4) Compile arbitrary PyTorch nn.Module or ONNX graphs (including GridSample & W8A16)
opennpu compile --onnx model.onnx --quant w8a16 --hw-profile asic_n12_700m --partition auto --out ./bundle
opennpu op-matrix
```

---

## 2. Backward-Compatible 64-Byte Wire-ABI Extensions (`python/opennpu/isa/contract.py`)

Every core instruction remains an exact **64-byte record** (`8B control header + 14 × uint32 payload`):

| Engine Lane | Opcode / Bits | Mnemonic | Purpose & Target Models |
| :---: | :---: | :--- | :--- |
| `Engine.PE (0)` | `OP2 flags[14]` | `OP2_FLAG_ASIC_W8A16` | Half-rate `0.5×` `INT8 × INT16/BF16` mode (`DINOv3` outliers, `ZipDepth` decoder, `RAFT` ConvGRU) |
| `Engine.PE (0)` | `OP2 flags[15]` | `OP2_FLAG_ASIC_NATIVE_BF16` | Quarter-rate `0.25×` native IEEE `BF16 × BF16 → FP32` (`VGGT-Mobile` 3D DPT regression heads) |
| `Engine.PE (0)` | `OP2 flags[16]` | `OP2_FLAG_ASIC_TP2_REDUCE` | Dual-core Tensor-Parallel (`TP=2`) atomic partial-sum writeback into 4 MB Shared L2 |
| `Engine.DMA (2)` | `OP17` | `OP_DMA_INDEXED_ROW` | Reused for **Gemma 4 E2B Per-Layer Embedding (PLE)** asynchronous DDR $\rightarrow$ Core 0 L1 gather |
| `Engine.DMA (2)` | **`OP18`** *(NEW)* | `OP_DMA_GRIDSAMPLE` | Hardware **2D Gather + 4-Tap Bilinear Interpolation** (`RAFT` $9 \times 9$ correlation lookup, `ZipDepth` upsample, `Wrap-X`) |
| `Engine.DMA (2)` | **`OP19`** *(NEW)* | `OP_DMA_UNFOLD3X3` | Hardware **$3 \times 3$ Spatial Unfold** (`RAFT` Convex $8\times$ upsampling & `ERP` circular `Wrap-X` unfold) |
| `Engine.DMA (2)` | **`OP22`** *(NEW)* | `OP_DMA_PANO_PROJECT` | Hardware **Panoramic Projection Transformer**: unified `NV12` input $\rightarrow$ **Phase-Aligned `RGB8` 4-tap resampling** $\rightarrow$ L2/L1 (`RGB8`/`INT8`/`Q8.8`) + LPDDR **Dual-Plane `NV12`** Display/Bring-Up writeback |
| `CmdQueue` | `128-bit Ring` | `LOOP_BEGIN/END`, `HW_BARRIER`, `SET_CORE1_PG`, `DISPATCH_DMA(OP22)` | On-chip `RAFT` 6–12 ConvGRU loops, `JOB_PANO_VISION (4)` warp+vision chaining, Dual-Core + PLE barriers, and `Core 1` Power-Gating |

> **Fail-Closed Legacy & Format Isolation**: In `python/opennpu/verifier/symmem.py`, `OP18`/`OP19`/`OP22` on `Engine.DMA` and `OP2 flags[16:14]` are accepted **only** when `is_asic_profile(task['hw_profile'])` is `True`. Furthermore, `symmem` strictly rejects non-`NV12` external inputs on `OP22` (`ILLEGAL_PANO_SRC_FMT`), unlowered `DoubleSphere` slot `2` (`UNLOWERED_PANO_EXT_LENS`), and DDR source/writeback aliasing (`PANO_DDR_ALIAS`), while proving 100% DDR output coverage for standalone `OP22` `NV12` Display/Bring-Up programs.

---

## 3. Five ASIC Lowering & Scheduling Templates (`python/opennpu/lowering/perception_vlm_asic.py`)

1. **Export-Time Reparameterization Branch Folding (`fold_reparam_conv_branches`)**: Analytically folds multi-branch `3×3 Conv + 1×1 Conv + Identity + BatchNorm` blocks in **MobileCLIP-S1/S2** and **ZipDepth** into a single dense `3×3` kernel prior to quantization, cutting L1 activation live-set pressure by $2.4\times$.
2. **RAFT Tiled 4D Correlation & On-Chip ConvGRU Loop (`build_raft_tiled_correlation_and_gru_schedule`)**: Partitions the ~18.9 MB FP16 4-level correlation pyramid ($384 \times 512$ input) into $\le 2.5\text{ MB}$ L2-resident tiles inside the **4 MB Shared L2 SRAM** (zero DDR spill), emits `OP18` GridSample + `W8A16` ConvGRU + `OP19` $3 \times 3$ Unfold, and wraps all 8/12 iterations in a single `LOOP_BEGIN..LOOP_END` Hardware Command Queue sequence.
3. **1 MB L1-Resident FlashAttention-2 (`build_flash_attention_l1_schedule`)**: Tiles $(B_r, B_c) = (128, 128)$ so $Q, K, V$, attention scores, and Online-Softmax accumulators stay 100% inside each Core's **1 MB Private L1 SRAM**, paired with 2D Axial RoPE (**DINOv3 ViT-S/16 & ViT-B/16**) and 4 MB L2 multi-view KV caching (**VGGT-Mobile**).
4. **Mixed-Precision Budget Contract Auditor (`audit_mixed_precision_contract`)**: Statically enforces Risk R-01 (`BF16 <= 10%` of total GMACs on **VGGT-Mobile**) at compile time so 1/4-rate BF16 layers never bottleneck frame rate.
5. **Gemma 4 PLE Async Gather, Shared KV & Core 1 Power Gating (`build_gemma_vlm_decode_schedule`)**: Schedules `W4-g32` (`1×64×16K` / `M=1` fold) weights, aliases tail-layer **Shared KV Cache** pointers, overlaps `OP17` PLE token gathers (~288 KB/tok for `Gemma 4 E2B`) from LPDDR into Core 0 L1 ping-pong buffers, and emits `SET_CORE1_PG(sleep=True)` during Batch=1 Decode.
6. **Whole-Graph Autonomous Schedule Export (`python/opennpu/isa/graph_plan.py`)**: When compiling for any ASIC profile (`is_asic_profile(hw_profile)`), `partitioner.py` and `perception_vlm_asic.py` automatically emit `graph_plan.bin` (`MAGIC = 0x47525048` `"GRPH"`) and pre-packed 64-byte Lock-Free User-Mode SQEs (`encode_umq_sqe_from_graph_plan`, `encode_pano_umq_sqe`), allowing `runtime/hal/opennpu_umq.c` and the on-chip RV32IMC firmware (`runtime/firmware/opennpu_rv32_fw.c`) to execute complete multi-stage graphs with zero Linux kernel `ioctl` round-trips.
7. **Panoramic Spherical Lowering, Phase-Aligned `RGB8` Reference & Custom Lens Mesh Compiler (`python/opennpu/lowering/panoramic_asic.py`)**: Provides `rgb8_to_nv12` preprocessing for static `RGB8` panoramas, hardware-exact `NV12 -> Phase-Aligned RGB8` 4-corner siting compensation and `Q0.16` bilinear simulation (`simulate_pano_projection_pipeline`), turnkey `Rime-360-JEPA` (`build_jepa360_panoramic_erp_schedule`) and 6-view `Rime-reality-view` (`build_pano_surround_6view_schedule`) planners, standalone post-silicon `NV12` bring-up verification (`build_pano_post_silicon_bringup_plan`), and extensible custom lens compilation (`register_custom_lens_model`, `lower_custom_lens_to_coarse_mesh_16x16` for `DoubleSphere`).
