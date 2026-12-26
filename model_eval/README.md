# Rime-reality-NPU (`RR-NPU`) Case-by-Case Model Simulation & Evaluation Lab (`model_eval/`)

`model_eval/` is the dedicated **case-by-case simulation, quantization, and PPA verification laboratory** for **Rime-reality-NPU (`RR-NPU`)**, built for NPU architects, algorithm/quantization engineers, and RTL verification teams.

Unlike `examples/` (minimal getting-started demos for external users) and `benchmarks/` (read-only signoff benchmark ledgers), `model_eval/` decomposes each of the **11 target perception / panoramic / multimodal model families plus 1 real-time ISP/Vision-over-VLM concurrent preemption scenario (12 independent cases)** across compiler memory/ISA audits, formal `symmem`-verified 64-byte Wire-ABI bottleneck slices, mixed-precision numerical simulation, and TSMC 12nm/6nm end-to-end PPA extrapolation.

---

## 1. Three-Tier Simulation & Evaluation Ladder

Because cycle-accurate RTL simulators (Verilator running a `2x1024` MAC subsystem at `~50-200 KHz`) cannot practically execute hundreds of millions of full-network cycles in a rapid iteration loop, every evaluation case follows a standardized **3-Tier Evaluation Ladder**:

| Tier | Stage Name | Typical Runtime | Verification Scope & Deliverables |
| :---: | :--- | :---: | :--- |
| **Tier-0** | `arch_static_audit` | Sub-second | Invokes the `opennpu` compiler & `graph_plan` exporter to emit whole-graph autonomous schedule binaries (`graph_plan.bin` + zero-syscall 64B `SQE`), auditing **1 MB Private L1 / 4 MB Shared L2 zero-spill residency**, **panoramic `OP22` unified `NV12` input + dual-branch L2/DDR writeback**, **native 1/4-rate BF16 budget guardrails (e.g., VGGT-Mobile $\le 10\%$)**, and Scheme-3 scheduling gains over Linux `ioctl` direct-drive. |
| **Tier-1** | `rtl_bottleneck_slices` | Seconds-Minutes | Extracts **1-3 performance-defining hardware bottleneck slices** as real 64-byte OpenNPU Wire-ABI (`0x4E315047`) Program v2 binary pages (`OP2`, `OP17`, `OP18`, `OP19` with `Wrap-X`, `OP20/21`, `OP22` Panoramic Projection + standalone `NV12` Display/Bring-Up DDR writeback), proves memory safety via the non-circular formal symbolic verifier (`symmem`), and drives Verilator (`opennpu_sim` / `opennpu_asic_sim`, with automatic fallback to a cycle-calibrated RTL pipeline model when local simulator binaries are absent). |
| **Tier-2** | `quant_and_fw_loop` | Seconds-Minutes | Runs hardware-aligned mixed-precision quantization and spherical resampling fidelity models (**Phase-Aligned `RGB8` internal resampling vs. naive `NV12` chroma-phase error, `OP19` circular `Wrap-X` seam equivariance, `DoubleSphere` `16x16` Coarse Control-Mesh lowering, Cosine Similarity, SQNR, Flow EPE, Depth AbsRel, and VLM KL Divergence**), projecting TSMC N12 (`700 MHz`) and TSMC N6 (`1.0 GHz`) FPS / `tok/s` and active power. |

---

## 2. Directory Layout

```text
model_eval/
├── README.md                        # Evaluation methodology, 3-tier ladder specification & CLI guide
├── harness/                         # Shared evaluation engine across all target model cases
│   ├── eval_runner.py               # Unified CLI entry point (--case / --tier / --write-reports)
│   ├── rtl_slice_driver.py          # 64B Wire-ABI slice builder, formal symmem checker & Verilator driver
│   ├── quant_metrics.py             # INT8 / W8A16 / W4-g32 / BF16 quantizers & domain accuracy metrics
│   ├── ppa_extrapolator.py          # Slice cycles x layer topology -> N12/N6 latency, FPS/tok/s & power
│   └── report_builder.py            # Automated English Markdown report (eval_report.md) & metrics.json emitter
├── cases/                           # 12 self-contained case-by-case simulation & evaluation packages
│   ├── resnet50/                    # [High / Base] 32x32 INT8 dense bottleneck Conv2D + 1-to-2 weight multicast
│   ├── raft_optical_flow/           # [High / New]  4 MB L2 tiled 4D Correlation + OP18 GridSample + W8A16 ConvGRU loop
│   ├── mobileclip_s1_s2/            # [High]        Export-time 3-branch reparameterization fold + 16x64 narrow-channel PE
│   ├── zipdepth/                    # [High]        70% INT8 + 30% W8A16 continuous depth decoder + 0-syscall Doorbell gain
│   ├── dinov3_vits16/               # [High]        224p/512p 1 MB L1 FlashAttention-2 + 2D Axial RoPE + W8A16 outliers
│   ├── dinov3_vitb16/               # [High]        Dual-core TP=2 head split + 4 MB Shared L2 atomic All-Reduce scaling
│   ├── vggt_mobile/                 # [Core Hard]   1/4-view alternating global Attention + <=10% native BF16 3D DPT head
│   ├── jepa360_panoramic_erp/       # [High / Pano] OP22 Dual-Eye NV12 -> Phase-Aligned RGB8 ERP + NV12 Display + Wrap-X ViT
│   ├── pano_surround_6view/         # [Core / Pano] OP22 NV12 ERP -> 6-View Horizon-Stabilized Pinhole + CoarseMesh + VGGT 3D
│   ├── gemma4_vlm/                  # [Low / New]   Gemma 4 E2B (async OP17 PLE + Shared KV) & 4B Dense + Core 1 PG
│   ├── gemma_1p5b/                  # [Low]         1x64x16K W4-g32 online dequantization & LPDDR bandwidth baseline
│   └── concurrent_preemption/       # [System]      Camera ISP 30 FPS hard-RT frame preempting background Gemma 4 VLM
├── datasets_cache/                  # (gitignored) Local calibration datasets & external pretrained checkpoints
└── work/                            # (gitignored) Temporary image.bin, graph_plan.bin & Verilator .fst/.vcd waveforms
```

---

## 3. Quickstart Commands

```bash
# 1) Run all 12 evaluation cases across Tier 0 + Tier 1 + Tier 2 and write per-case reports/
make eval
# Equivalent direct invocation:
PYTHONPATH=python:. python3 -B -m model_eval.harness.eval_runner --case all --tier all --write-reports

# 2) Run panoramic projection & 360-degree vision deep-dive cases
PYTHONPATH=python:. python3 -B -m model_eval.harness.eval_runner --case jepa360_panoramic_erp --tier all --write-reports
PYTHONPATH=python:. python3 -B -m model_eval.harness.eval_runner --case pano_surround_6view --tier all --write-reports

# 3) Verify Scheme-3 real-time Camera ISP preemption over background Gemma 4 VLM decode
PYTHONPATH=python:. python3 -B -m model_eval.harness.eval_runner --case concurrent_preemption --tier all --write-reports
```
