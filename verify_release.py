"""Self-contained release verifier for `OpenDAL-V28-ci-onnx.zip` (`verify_release.py`).

Checks:
  1. SHA256 checksum of `OpenDAL-V28-ci-onnx.zip` and repository artifacts against `SHA256SUMS`
  2. Unpacks into an isolated empty temporary directory with `torch`, `transformers`, `jev_labeler`,
     `sklearn`, `scipy`, and `joblib` ALL disabled and strict socket blocking enabled
  3. Runs `samples.jsonl` and asserts all 6 expected predictions (refactored `rust/` layout, CI workflow,
     dependency bump, bug-fix crash guard, `Out of Scope` exclusion, and `#10101` behavior-test filter)
  4. Validates the drop-in `dev/scripts/label.py` `infer=` contract (`opendal_adapter.make_infer`)
  5. Reports live host architecture, single-core warm latency (P50/P95), and standalone Peak RSS
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZIP_PATH = HERE / "OpenDAL-V28-ci-onnx.zip"
SAMPLES_PATH = HERE / "samples.jsonl"
SHA_PATH = HERE / "SHA256SUMS"


def verify_sha256() -> None:
    if not SHA_PATH.exists():
        raise FileNotFoundError(f"Missing {SHA_PATH}")
    for line in SHA_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        target = HERE / fname.strip()
        if not target.exists():
            raise FileNotFoundError(f"Missing release artifact {target} (download from GitHub Releases first)")
        h = hashlib.sha256()
        with target.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA256 mismatch for {fname}: expected {expected}, got {actual}")
    print("[1/4] SHA256SUMS verified OK.")


def verify_isolated_inference() -> None:
    samples = [json.loads(l) for l in SAMPLES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    inp_str = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in samples)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(tmp_p)
        code = f"""
import json, platform, resource, socket, sys, time
import numpy as np

for banned in ('torch', 'transformers', 'tokenizers', 'jev_labeler', 'sklearn', 'scipy', 'joblib'):
    sys.modules[banned] = None

def _block_net(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto', 'socket.bind'):
        raise RuntimeError(f'BLOCKED_NET: {{event}}')
sys.addaudithook(_block_net)

sys.path.insert(0, {str(tmp_p / 'v28/runtime')!r})
import label28, opendal_adapter

rows = [json.loads(l) for l in sys.stdin if l.strip()]
outs = [label28.predict(r, mode='ci_onnx') for r in rows]

# Drop-in dev/scripts/label.py `infer=` contract test (PR + Issue)
infer = opendal_adapter.make_infer(max_components=6)
pr_req = {{
    'messages': [
        {{'role': 'system', 'content': 'Classify...\\nComponents:\\n' + json.dumps({{'core': 'core', 'services/webdav': 'webdav'}})}},
        {{'role': 'user', 'content': json.dumps({{'title': rows[5]['title'], 'body': rows[5]['body'], 'files': [f['path'] for f in rows[5]['files']], 'partial_diff': []}})}},
    ],
    'response_format': {{'json_schema': {{'schema': {{'properties': {{'category': {{}}, 'components': {{}}, 'breaking_change': {{}}}}}}}}}},
}}
pr_adapter = infer(pr_req)
assert set(pr_adapter.keys()) == {{'category', 'components', 'breaking_change'}}, f'Bad PR adapter shape: {{pr_adapter}}'
assert pr_adapter['category'] == 'fix' and pr_adapter['components'] == ['services/webdav'] and pr_adapter['breaking_change'] is False

iss_req = {{
    'messages': [
        {{'role': 'system', 'content': 'Classify...\\nComponents:\\n' + json.dumps({{'core': 'core', 'services/s3': 's3', 'services/gcs': 'gcs', 'services/redis': 'redis', 'services/ftp': 'ftp'}})}},
        {{'role': 'user', 'content': json.dumps({{'title': rows[4]['title'], 'body': rows[4]['body'], 'files': [], 'partial_diff': []}})}},
    ],
    'response_format': {{'json_schema': {{'schema': {{'properties': {{'category': {{}}, 'components': {{}}}}}}}}}},
}}
iss_adapter = infer(iss_req)
assert set(iss_adapter.keys()) == {{'category', 'components'}}, f'Bad Issue adapter shape: {{iss_adapter}}'
assert 'services/s3' in iss_adapter['components'] and 'services/redis' not in iss_adapter['components']

# Measure live warm 1-core CPU latency (5 rounds x 6 samples = 30 calls)
pr_ms, iss_ms, all_ms = [], [], []
for _ in range(5):
    for r in rows:
        t0 = time.perf_counter()
        label28.predict(r, mode='ci_onnx')
        dt = (time.perf_counter() - t0) * 1000.0
        all_ms.append(dt)
        (pr_ms if r['kind'] == 'pr' else iss_ms).append(dt)

blocked = False
try:
    socket.getaddrinfo('example.com', 80)
except RuntimeError as e:
    blocked = 'BLOCKED_NET' in str(e) or 'Offline guard' in str(e)
assert blocked, 'Network socket guard did not trigger!'

raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
# macOS reports ru_maxrss in bytes; Linux reports in KiB
rss_mib = round(raw_rss / (1024 * 1024) if sys.platform == 'darwin' else raw_rss / 1024, 1)

print(json.dumps({{
    'platform': platform.platform(),
    'machine': platform.machine(),
    'outs': outs,
    'adapter_pr': pr_adapter,
    'adapter_iss': iss_adapter,
    'socket_blocked': blocked,
    'warm_pr_p50_ms': round(float(np.percentile(pr_ms, 50)), 2),
    'warm_iss_p50_ms': round(float(np.percentile(iss_ms, 50)), 2),
    'warm_all_p50_ms': round(float(np.percentile(all_ms, 50)), 2),
    'warm_all_p95_ms': round(float(np.percentile(all_ms, 95)), 2),
    'peak_rss_mib': rss_mib,
}}))
"""
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        env.update(PYTHONHASHSEED="17", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        p = subprocess.run([sys.executable, "-B", "-P", "-c", code], input=inp_str, text=True, capture_output=True, cwd=tmp, env=env)
        if p.returncode != 0:
            print("SUBPROCESS STDOUT:\n" + p.stdout, file=sys.stderr)
            print("SUBPROCESS STDERR:\n" + p.stderr, file=sys.stderr)
            raise subprocess.CalledProcessError(p.returncode, p.args, output=p.stdout, stderr=p.stderr)
        res = json.loads(p.stdout.strip())
        outs = res["outs"]
        assert outs[0]["category"] == "feat" and set(outs[0]["components"]) == {"bindings/zig", "core"}, f"Sample 0 failed: {outs[0]}"
        assert outs[1]["category"] == "ci", f"Sample 1 failed: {outs[1]}"
        assert outs[2]["category"] == "build", f"Sample 2 failed: {outs[2]}"
        assert outs[3]["category"] == "fix" and outs[3]["components"] == ["bindings/zig"], f"Sample 3 failed: {outs[3]}"
        assert "services/s3" in outs[4]["components"] and "services/redis" not in outs[4]["components"] and "services/ftp" not in outs[4]["components"], f"Sample 4 failed: {outs[4]}"
        assert outs[5]["category"] == "fix" and outs[5]["components"] == ["services/webdav"], f"Sample 5 (#10101) failed: {outs[5]}"

    print("[2/4] Isolated empty-dir inference passed (6 banned libs poisoned, sockets blocked).")
    print("[3/4] All 6 sample assertions + dev/scripts/label.py `infer=` adapter contract passed:")
    for i, o in enumerate(outs):
        print(f"  sample[{i}]: {json.dumps(o, ensure_ascii=False)}")
    print(
        f"[4/4] Live host telemetry ({res['machine']} / {res['platform']}): "
        f"warm PR P50={res['warm_pr_p50_ms']} ms, warm Issue P50={res['warm_iss_p50_ms']} ms, "
        f"warm All P50/P95={res['warm_all_p50_ms']}/{res['warm_all_p95_ms']} ms, Peak RSS={res['peak_rss_mib']} MiB"
    )


if __name__ == "__main__":
    verify_sha256()
    verify_isolated_inference()
    print("RELEASE VERIFICATION COMPLETE: ALL CHECKS PASSED.")
