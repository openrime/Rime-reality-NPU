# OpenNPU Release Tooling

Release manifests, `SHA256SUMS`, and detached Ed25519 signatures belong in
published release assets—never inside the source repository root.

- `provenance.py` — generate and verify detached `SHA256SUMS` and Ed25519
  signatures (with binary-safe DER public-key fingerprinting).
- `export_github.sh` — build a clean `opennpu-v1.0.0.bundle`, stage SHA-256
  verified ZCU102 release binaries, and emit Windows/POSIX push scripts.
- `export_huggingface.py` — build a clean `OpenNPU-v1.0-prebuilt` HuggingFace
  Dataset staging kit with verified checksums and upload scripts.
