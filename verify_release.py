"""Self-contained release verifier for `OpenDAL-V27-ci-onnx.zip` (`verify_release.py`).

Checks:
  1. SHA256 checksum of `OpenDAL-V27-ci-onnx.zip` against `SHA256SUMS`
  2. Unpacks into an isolated empty temporary directory with `torch`, `transformers`, and `jev_labeler`
     disabled and strict socket blocking enabled
  3. Runs `samples.jsonl` and asserts all 5 expected predictions (refactored `rust/` layout, CI workflow,
     dependency bump, bug-fix crash guard, and explicit `Out of Scope` exclusion)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZIP_PATH = HERE / "OpenDAL-V27-ci-onnx.zip"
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
        h = hashlib.sha256()
        with target.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA256 mismatch for {fname}: expected {expected}, got {actual}")
    print("[1/3] SHA256SUMS verified OK.")


def verify_isolated_inference() -> None:
    samples = [json.loads(l) for l in SAMPLES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    inp_str = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in samples)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(tmp_p)
        code = f"""
import json, socket, sys
sys.modules['torch'] = None
sys.modules['transformers'] = None
sys.modules['jev_labeler'] = None
def _block_net(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto', 'socket.bind'):
        raise RuntimeError(f'BLOCKED_NET: {{event}}')
sys.addaudithook(_block_net)
sys.path.insert(0, {str(tmp_p / 'v27/runtime')!r})
import label27
rows = [json.loads(l) for l in sys.stdin if l.strip()]
outs = [label27.predict(r, mode='ci_onnx') for r in rows]
blocked = False
try:
    socket.getaddrinfo('example.com', 80)
except RuntimeError as e:
    blocked = 'BLOCKED_NET' in str(e) or 'Offline guard' in str(e)
assert blocked, 'Network socket guard did not trigger!'
print(json.dumps({{'outs': outs, 'socket_blocked': blocked}}))
"""
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        env.update(PYTHONHASHSEED="17", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        p = subprocess.run([sys.executable, "-B", "-s", "-P", "-c", code], input=inp_str, text=True, capture_output=True, cwd=tmp, env=env, check=True)
        res = json.loads(p.stdout.strip())
        outs = res["outs"]
        assert outs[0]["category"] == "feat" and set(outs[0]["components"]) == {"bindings/zig", "core"}, f"Sample 0 failed: {outs[0]}"
        assert outs[1]["category"] == "ci", f"Sample 1 failed: {outs[1]}"
        assert outs[2]["category"] == "build", f"Sample 2 failed: {outs[2]}"
        assert outs[3]["category"] == "fix" and outs[3]["components"] == ["bindings/zig"], f"Sample 3 failed: {outs[3]}"
        assert "services/s3" in outs[4]["components"] and "services/redis" not in outs[4]["components"] and "services/ftp" not in outs[4]["components"], f"Sample 4 failed: {outs[4]}"
    print("[2/3] Isolated empty-dir inference passed (zero torch/transformers, sockets blocked).")
    print("[3/3] All 5 sample assertions passed:")
    for i, o in enumerate(outs):
        print(f"  sample[{i}]: {json.dumps(o, ensure_ascii=False)}")


if __name__ == "__main__":
    verify_sha256()
    verify_isolated_inference()
    print("RELEASE VERIFICATION COMPLETE: ALL CHECKS PASSED.")
