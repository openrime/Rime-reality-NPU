# Rime-reality-NPU (RR-NPU) ASIC PPA & Target Model Benchmarks (`benchmarks/`)

Stores TSMC N12 (`12FFC+` @ 700 MHz) and TSMC N6 (`N6` @ 1.0 GHz) PPA and model latency/throughput baselines for the $2 \times 1024$ MAC + 64-lane VPU + 6 MB Zero-TDP SRAM architecture:

- [`receipts/asic_n12_n6_ppa_baseline.json`](receipts/asic_n12_n6_ppa_baseline.json): Consolidated PPA & throughput ledger covering `ResNet-50`, `MobileCLIP-S1/S2`, `ZipDepth`, `RAFT-Small/Large`, `DINOv3 ViT-S/16 & ViT-B/16`, `VGGT-Mobile`, `Gemma 4 E2B`, `Gemma-4B Dense VLM`, and `Gemma-1.5B`.
- [`schema/submission.schema.json`](schema/submission.schema.json): Benchmark submission JSON schema.
