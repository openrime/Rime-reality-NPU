# Third-Party Code & Model Weight Licenses

## Repository Code & First-Party Bitstream Licenses

- **All Repository Sources — Hardware RTL (`rtl/`), 12nm/6nm ASIC Flows (`asic/`), On-Chip RV32IMC Firmware (`runtime/firmware/`), Compiler (`python/opennpu/`), User-Mode Lock-Free C11 Runtime (`runtime/{hal,runner,llama_backend}/`), Benchmarks & Docs**: **100% [Apache License 2.0](../LICENSE)** (zero out-of-tree GPL kernel modules included).

## Prebuilt Model Weight Pack & External Evaluation Policy

No third-party pretrained model weights are committed to this Git repository. Compiled binary packs distributed separately through GitHub Releases or Hugging Face Hub carry upstream terms. External evaluation-only models (including Ultralytics YOLOv8n under AGPL-3.0 and non-commercial/unclear-license checkpoints) are **never** redistributed in this repository or in OpenNPU prebuilt packs, and **zero AGPL code** is included in this Apache-2.0 repository.

| Model | Upstream Source / Revision | Upstream License | Distribution / Evaluation Status |
| :--- | :--- | :--- | :--- |
| ResNet-18 / ResNet-50 | `microsoft/resnet-18`, `microsoft/resnet-50` | Apache-2.0 | Prebuilt pack (`vision-audio`) |
| Whisper-Tiny | [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) | Apache-2.0 conversion, [original MIT notice](https://github.com/openai/whisper#license) | Prebuilt pack (`vision-audio`) |
| TinyCLIP ViT-8M | `wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M` | MIT | Prebuilt pack (`vision-audio`) |
| Qwen3-0.6B / Qwen3-1.7B | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B` | Apache-2.0 | Prebuilt pack (`qwen3`, `llm-open`) |
| SmolVLM2-256M | `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` | Apache-2.0 | Prebuilt pack (`llm-open`) |
| Mamba-2 370M | `state-spaces/mamba2-370m` | Apache-2.0 | Prebuilt pack (`llm-open`) |
| Gated-DeltaNet 340M | [linear-moe-hub/Gated-Deltanet-340M](https://huggingface.co/linear-moe-hub/Gated-Deltanet-340M/tree/c83bdada453cde56932f37be71338df22ca29b7d) | Apache-2.0 | Prebuilt pack (`llm-open`) |
| Visage-Image | `Sherstnev/Visage-Image` (`019d43b0...`) | Apache-2.0 (code & weights) | Prebuilt pack (`visage`, HF Hub) |
| Swin Tiny | `microsoft/swin-tiny-patch4-window7-224` (`d00d478b`) | Apache-2.0 | Representative block (`4wave`) |
| SmolLM2-135M | `HuggingFaceTB/SmolLM2-135M-Instruct` (`12fd25f7`) | Apache-2.0 | Representative block (`4wave`) / Local eval |
| GGML Demo Fixtures | Seeded deterministic synthetic tensors | Apache-2.0 | Included (`runtime/llama_backend/fixtures/`) |
| Real-ESRGAN (`x2plus`, `x4plus`, `x4plus_anime_6b`, `animevideov3`) | `xinntao/Real-ESRGAN` | BSD-3-Clause | External silicon eval (weights not in repo) |
| Swin2SR-Lightweight x2 | `caidas/swin2SR-lightweight-x2-64` | Apache-2.0 | External silicon eval (weights not in repo) |
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | MIT | External silicon eval (weights not in repo) |
| DenseNet-121 / MobileNetV3-Large & Small / SqueezeNet-1.1 | `pytorch/vision` (`torchvision`) | BSD-3-Clause | External silicon eval (weights not in repo) |
| ModernBERT-base | `answerdotai/ModernBERT-base` | Apache-2.0 | External silicon eval (weights not in repo) |
| U-ViT Small | `baofff/U-ViT` | MIT | External silicon eval (weights not in repo) |
| DnCNN Color Blind | `cszn/KAIR` (`dncnn_color_blind`) | MIT / Research | External silicon eval (weights not in repo) |
| **YOLOv8n (`yolov8n.pt`)** | `ultralytics/ultralytics` (`27f858f2...`) | **AGPL-3.0** | **External evaluation weights ONLY — zero AGPL code or weights redistributed** |
| ConvNeXt V2 Tiny | Upstream ImageNet checkpoint | Non-commercial terms | **Excluded** (compile locally via `--recipe`) |
| MobileNetV2 | `google/mobilenet_v2_1.0_224` (`75e607b0...`) | `other` (unclear terms) | **Excluded** (compile locally via `--recipe`) |

> **External Evaluation Image Policy**: Standard COCO benchmark images (`bus.jpg`, `zidane.jpg`) were used strictly as local external evaluation inputs on ZCU102 to obtain the quantitative receipts in `benchmarks/receipts/silicon_160m_yolov8n_20261219.json` and are **not** redistributed anywhere in this Apache-2.0 repository. All portrait showcase images committed under `docs/assets/` were synthesized directly on OpenNPU ZCU102 silicon from the Apache-2.0 Visage-Image checkpoint.

Visage requires three local checkpoints under `--weights-dir`, each in its own `model_id` subdirectory, plus the wheel and reference data listed by `opennpu compile --recipe visage_image --dry-run`. The DiT and VAE pins identify [the upstream release](https://huggingface.co/Sherstnev/Visage-Image/tree/019d43b0732760d900b1f23f64b38d8663f25efc). The compiler checks each file digest separately.
