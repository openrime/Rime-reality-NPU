# RAFT Optical Flow on Rime-reality-NPU / RR-NPU (`examples/perception_raft_flow/`)

Demonstrates how `opennpu` maps **RAFT-Small (8 iters)** and **RAFT-Large (12 iters)** onto the $2 \times 1024$ MAC 12nm/6nm ASIC architecture without CPU fallback or 4D Correlation DDR thrashing:

- **Tiled 4D Correlation in 4 MB Shared L2**: Prevents the ~18.9 MB FP16 correlation pyramid ($384 \times 512 \rightarrow 48 \times 64$) from spilling to LPDDR.
- **Hardware 2D GridSample (`OP18`)**: 4-way line-cached bilinear sampler executes dynamic $(x+u, y+v)$ $9 \times 9$ multi-scale lookups in DMA/L1.
- **W8A16 ConvGRU + Hardware SFU**: Protects iterative optical flow residual accumulation against INT8 drift while reusing VPU `exp2/rcp` for zero-area `sigmoid` and `tanh`.
- **Hardware Command Queue Loop**: Runs all 6–12 ConvGRU iterations on-chip with zero Host interrupt overhead.

```bash
python3 examples/perception_raft_flow/run_raft_asic_plan.py
opennpu compile --recipe raft_small --hw-profile asic_n12_700m --dry-run
opennpu compile --recipe raft_small --tiny --hw-profile asic_n12_700m --out ./build/raft_tiny
opennpu verify ./build/raft_tiny --strict
```
