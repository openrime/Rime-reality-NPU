# Gemma 4 (E2B PLE & 4B Dense VLM) on Rime-reality-NPU / RR-NPU (`examples/vlm_gemma4_ple/`)

Demonstrates low-power multimodal VLM & LLM deployment on the $2 \times 1024$ MAC 12nm/6nm ASIC NPU:

- **`gemma4_e2b_w4` (`Gemma 4 E2B`)**: 5.1B total parameters (2.8B Per-Layer Embeddings in LPDDR prefetched asynchronously via `OP17` into Core 0 L1; **2.3B active `W4-g32` matrix parameters** achieving **17–22 tok/s** @ 32 GB/s LPDDR with Shared KV Cache).
- **`gemma_4b_w4` (`Gemma-3-4B / Gemma-4-4B` Dense VLM)**: ~4.3B total / 3.8B active `W4-g32` parameters + W8A16 2D-RoPE vision encoder shared with DINOv3 (**11–14 tok/s** @ 32 GB/s LPDDR).
- **Core 1 Power Gating (`PD_CORE1`)**: Collapses Core 1 power switch during DDR-bandwidth-bound Batch=1 Decode.

```bash
python3 examples/vlm_gemma4_ple/run_gemma4_asic_plan.py
opennpu compile --recipe gemma4_e2b_w4 --hw-profile asic_n12_700m --dry-run
opennpu compile --recipe gemma_4b_w4 --hw-profile asic_n6_1ghz --dry-run
```
