# Apache OpenDAL Local CI Auto-Labeler (`OpenDAL-V27-ci-onnx`)

A fully local, offline GitHub Issue/PR labeler built for Apache OpenDAL on single-core CI runners (`ubuntu-slim`):

- **Zero external API calls** (enforced via `sys.addaudithook` socket block)
- **Zero `torch` / Zero `transformers`** (pure `onnxruntime` + `tokenizers` + `numpy` + `scikit-learn`)
- **Compact**: `50.45 MiB` compressed zip (`68.44 MiB` total INT8 ONNX weights)
- **Fast on 1-core CPU**: `18.9 ms` warm P50 (`68.7 ms` P95), `138 ms` cold-start PR P50, `370 MiB` peak RSS
- **Refactor-resilient**: Dynamically reads `Cargo.toml` workspace members and repository layout (`core/`, `rust/`, `crates/`, `services/`, `bindings/`, `integrations/`, `fixtures/`)

---

## Quick Start

```sh
# 1. Verify integrity
shasum -a 256 -c SHA256SUMS

# 2. Install minimal CPU runtime (no PyTorch / no Transformers)
pip install -r requirements.txt

# 3. Unpack and run offline inference
unzip -q OpenDAL-V27-ci-onnx.zip -d opendal-labeler
cat samples.jsonl | python opendal-labeler/v27/runtime/label27.py --mode ci_onnx --offline

# Optional: pass a local repository checkout to dynamically compile workspace layout
cat samples.jsonl | python opendal-labeler/v27/runtime/label27.py --mode ci_onnx --repo-dir /path/to/opendal --offline

# Ultra-light pure-stdlib mode (~4.3 ms warm P50, ~84 MiB peak RSS)
cat samples.jsonl | python opendal-labeler/v27/runtime/label27.py --mode lite --offline
```

To run the bundled self-check (checksum verification + empty-directory offline & poisoned-import check + sample assertions):

```sh
python verify_release.py
```

---

## Input / Output Schema (JSONL)

**Input (`stdin`, one JSON object per line)**:
```json
{
  "kind": "pr",
  "title": "fix(bindings/zig): expose version option",
  "body": "Exposes version option to Zig callers.",
  "files": [
    {"path": "rust/core/src/lib.rs", "status": "modified", "additions": 10, "deletions": 2},
    {"path": "bindings/zig/src/root.zig", "status": "modified", "additions": 25, "deletions": 0}
  ],
  "catalog": ["core", "bindings/zig", "services/s3"]
}
```

**Output (`stdout`, one JSON object per line)**:
```json
{
  "category": "feat",
  "components": ["bindings/zig", "core"],
  "breaking_change": false,
  "size": "size:M"
}
```
Pass `--details` for route trace and review hints.

---

## Benchmark Summary (1-Core CPU, `batch=1`, Offline)

| System | Bundle / Runtime | `torch`? | Historical 503 (461 comparable) | Recent 196 (188 comparable) | Recent Issues (56) | Warm P50 / P95 | Cold PR P50 | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Online Qwen 27B (`@cf/qwen/qwen3.8-27b`) | Remote API | N/A | `365/461` (79.2%) | `153/188` (81.4%) | `50/56` | Remote | Remote | N/A |
| Mini-Jev 68M v2 (standalone) | `73.4 MiB` ONNX | No | — | `125/186` (67.2%) | `24/53` | 1-core CPU | — | — |
| **Local CI-ONNX (`--mode ci_onnx`)** | **`50.45 MiB` zip** | **No** | **`397/461` (86.1%)** | **`168/188` (89.4%)** | **`53/56`** | **`18.9 / 68.7 ms`** | **`138 ms`** | **`370 MiB`** |
| **Local Lite (`--mode lite`)** | pure stdlib | **No** | `377/461` (81.8%) | `153/188` (81.4%) | `39/56` | **`4.3 / 9.7 ms`** | **`131 ms`** | **`84 MiB`** |

*Note: Historical 503 and Recent 196 benchmarks were used during iterative error analysis; prospective shadow-mode evaluation on new PRs/Issues is recommended before replacing any production workflow.*

---

## Files Included

- `OpenDAL-V27-ci-onnx.zip` — Self-contained offline runtime & quantized INT8 ONNX models (`50.45 MiB`)
- `requirements.txt` — Minimal CPU inference dependencies (no PyTorch / no Transformers)
- `samples.jsonl` — 5 representative smoke-test inputs (refactored `rust/` layout, Zig expose, GitHub Actions CI, dependency bump, explicit `Out of Scope` exclusion)
- `verify_release.py` — End-to-end offline & integrity self-check script
- `DISCUSSION_DRAFT.md` — Ready-to-post Apache OpenDAL GitHub Discussion writeup
- `SHA256SUMS` — SHA256 checksums for all release files
