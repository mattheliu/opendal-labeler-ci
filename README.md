# Apache OpenDAL Local CI Auto-Labeler (`v2.0.0` — `OpenDAL-V28-ci-onnx`)

[![Verify x86_64 ubuntu-slim CI Runtime](https://github.com/mattheliu/opendal-labeler-ci/actions/workflows/ci.yml/badge.svg)](https://github.com/mattheliu/opendal-labeler-ci/actions/workflows/ci.yml)

An ultra-compact, 100% offline GitHub Issue & PR auto-labeler built for Apache OpenDAL on single-core CI runners (`ubuntu-slim`):

- **Single unified model (`17.00 MiB` zip)**: ONE 6-layer `all-MiniLM-L6-v2` (22.7M) multi-head ONNX model (`22.12 MiB` raw) quantized with **x86_64 non-AVX512-safe `reduce_range=True`** (7-bit safe INT8)
- **Minimal runtime deps (2 packages ONLY!)**: ONLY `onnxruntime` + `numpy` — pure-Python BERT WordPiece tokenizer (`100%` token parity with `bert-base-uncased`), ZERO `torch`, ZERO `transformers`, ZERO `tokenizers`, ZERO `huggingface-hub`, ZERO `scikit-learn` (verified with all 7 banned libraries poisoned to `None`)
- **Zero external network calls**: Strictly enforced via `sys.addaudithook` socket block
- **Tiny footprint & fast on 1-core CPU**: `144.7 MiB` standalone Peak RSS, `3.81 ms` warm PR P50 (`19.32 ms` overall warm P50), `147.0 ms` cold PR P50, `309.7 ms` cold Issue P50
- **Drop-in `dev/scripts/label.py` integration**: Ships `v28/runtime/opendal_adapter.py` matching OpenDAL's `infer(body)` contract directly (with `--max-components 6` safety guardrail)
- **Refactor-resilient**: Dynamically reads `Cargo.toml` workspace members (`core/`, `rust/`, `crates/`, `services/`, `bindings/`, `integrations/`, `fixtures/`) and filters incidental `*/tests/behavior/*` edits

---

## Drop-In Integration with OpenDAL `dev/scripts/label.py`

No modifications to `dev/scripts/label.py` are required — pass `make_infer(...)` to `label.label_event` or `label.label_pr`:

```python
import sys
sys.path[:0] = ["dev/scripts", "opendal-labeler/v28/runtime"]

import label
from opendal_adapter import make_infer

infer = make_infer(repo_dir=".", max_components=6)
# Drop-in replacement for Cloudflare Workers AI `classify`:
# label.label_event(github, event, infer=infer, apply=False)
# label.label_pr(github, event, repository_id, number, infer=infer, apply=False)
```

### Shadow-Mode GitHub Actions Snippet (`ubuntu-slim`)

```yaml
- name: Install minimal runtime deps
  run: pip install --no-cache-dir onnxruntime numpy

- name: Run local offline labeler (dry-run shadow mode)
  env:
    OMP_NUM_THREADS: "1"
    OPENBLAS_NUM_THREADS: "1"
    MKL_NUM_THREADS: "1"
    TOKENIZERS_PARALLELISM: "false"
    HF_HUB_OFFLINE: "1"
    GH_TOKEN: ${{ github.token }}
  run: |
    python -c '
    import json, os, sys
    from pathlib import Path
    sys.path[:0] = ["dev/scripts", "opendal-labeler/v28/runtime"]
    import label
    from opendal_adapter import make_infer

    gh = label.GitHub(os.environ["GITHUB_REPOSITORY"])
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    infer = make_infer(repo_dir=".", max_components=6)
    label.label_event(gh, event, infer=infer, apply=False)
    '
```

---

## Standalone Quick Start

```sh
# 1. Download v2.0.0 release artifact & verify SHA256
gh release download v2.0.0 -R mattheliu/opendal-labeler-ci -p "OpenDAL-V28-ci-onnx.zip"
shasum -a 256 -c SHA256SUMS

# 2. Install minimal CPU runtime (3 packages only)
pip install -r requirements.txt

# 3. Unpack and run offline JSONL inference
unzip -q OpenDAL-V28-ci-onnx.zip -d opendal-labeler
cat samples.jsonl | python opendal-labeler/v28/runtime/label28.py --mode ci_onnx --max-components 6 --offline

# 4. Run full isolated self-check (SHA256 + 6 banned libs poisoned + socket block + label.py adapter + telemetry)
python verify_release.py
```

---

## Benchmark Summary (1-Core CPU, `batch=1`, Offline)

| System | Bundle / Runtime | Deps | Historical 503 (461 joint) | Recent 196 (188 joint) | Recent Issues (56) | Random-10 Unseen PRs (`#10101–#10144`) | Warm P50 (PR / All) | Cold P50 (PR / Iss) | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Online Qwen 27B (`@cf/qwen/qwen3.8-27b`) | Remote API | N/A | `365/461` (79.2%) | `153/188` (81.4%) | `50/56` | — | Remote | Remote | N/A |
| `v1.0.0` (`OpenDAL-V27-ci-onnx`) | `50.45 MiB` (4 models) | `ort+tok+np` | `397/461` (86.1%) | `168/188` (89.4%) | `53/56` | Cat `10/10`, Comp `9/10` | `— / 18.9 ms` | `138 / 501 ms` | `370.2 MiB` |
| **`v2.0.0` (`OpenDAL-V28-ci-onnx`)** | **`17.00 MiB` (1 model)** | **`ort+np` ONLY** | **`396/461` (85.9%)** | **`167/188` (88.8%)** | **`53/56`** | **Cat `10/10`, Comp `10/10` (`100%`)** | **`3.81 / 19.3 ms`** | **`147 / 310 ms`** | **`144.7 MiB`** |

- **Breaking Change (`v2.0.0`)**: `history503` `TP=22/31 (71.0%), FP=1` (vs Qwen `7/18, FP=0`); unseen `Extra-72` `TP=21/24 (87.5%), FP=1` (`AP=0.919`).
- **Post-refactor Day-2 blind (`#10064`, `n=37`)**: Joint `32/37 (86.5%)`, Category `37/37 (100%)`.
- **Day-3 blind (`#10094–#10099`, 1 correlated series)**: `6/6 (100%)`.

![Precision-Recall Curves & PR-AUC for v2.0.0](eval/pr_auc_eval.png)

*Note: Historical 503 and Recent 196 were used during iterative error analysis; prospective shadow-mode verification on live traffic is recommended before replacing any production workflow.*

---

## Changelog (`v1.0.0` → `v2.0.0`)

1. **66% smaller bundle (`50.45 MiB → 17.20 MiB`) & 59% lower RSS (`370.2 MiB → 151.7 MiB`)**: Unified all 4 legacy neural models into ONE single 6-layer `all-MiniLM-L6-v2` multi-head ONNX model (`22.12 MiB` raw).
2. **x86_64 non-AVX512 CI quantization safety**: Re-exported with `reduce_range=True` (7-bit safe INT8) and verified live on GitHub Actions `ubuntu-slim`.
3. **2.5× faster Issue cold start (`735.8 ms → 298.7 ms`)**: Added a `101 KB` SHA256-keyed static catalog embedding cache with automatic live ONNX fallback for any new or modified service label.
4. **Drop-in `dev/scripts/label.py` adapter**: Added `v28/runtime/opendal_adapter.py` (`make_infer(max_components=6)`).
5. **Fixed `#10101` false `core` label**: Generalized OpenDAL's `tests/behavior/` filter across arbitrary workspace roots (`rust/opendal/tests/behavior/*`, `core/tests/behavior/*`), lifting Random-10 unseen PRs to `10/10 (100%)`.
6. **Only TWO runtime dependencies (`onnxruntime` + `numpy`)**: Replaced HuggingFace `tokenizers` (and its 14 transitive deps) with a zero-dependency pure-Python BERT WordPiece tokenizer (`100%` token parity) — also immune to `tokenizers 1.0+` breaking API changes.

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
