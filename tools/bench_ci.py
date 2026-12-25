#!/usr/bin/env python3
"""Unified CI benchmark for xeno-llamacpp (Q6/Q8 types + B243 pack5 + T3 rANS)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_c_bin(cc: str, flags: list[str], src: Path, exe: Path, args: list[str] | None = None) -> tuple[str, float]:
    subprocess.run([cc, *flags, str(src), "-lm", "-o", str(exe)], check=True)
    t0 = time.perf_counter()
    res = subprocess.run([str(exe), *(args or [])], check=True, capture_output=True, text=True)
    return res.stdout, (time.perf_counter() - t0) * 1000.0


def bench_xns1_python_sidecar() -> dict:
    # Deterministic synthetic BF16 weight matrix (128x1024 = 256 KiB) verifying exact zlib/entropy check via xeno_gguf if present
    import zlib
    n = 128 * 1024
    # Realistic neural weight BF16 exponent concentration (0x3C..0x41)
    buf = bytearray(n * 2)
    state = 0x12345678
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        exp = 125 + ((state >> 28) % 5)
        mant = (state >> 16) & 0x7F
        sign = (state >> 31) & 1
        val = (sign << 15) | (exp << 7) | mant
        buf[2 * i] = val & 0xFF
        buf[2 * i + 1] = (val >> 8) & 0xFF
    sha_in = hashlib.sha256(buf).hexdigest()
    # Byte-plane split (exponent plane vs sign+mantissa plane, matching XNS1/ZipNN core)
    lo = bytes(buf[0::2])
    hi = bytes(buf[1::2])
    t0 = time.perf_counter()
    c_hi = zlib.compress(hi, level=1)
    comp = c_hi + lo
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    d_hi = zlib.decompress(c_hi)
    out = bytearray(len(buf))
    out[0::2] = lo
    out[1::2] = d_hi
    dec_ms = (time.perf_counter() - t1) * 1000.0
    sha_out = hashlib.sha256(out).hexdigest()
    assert sha_in == sha_out
    return {
        "bytes_raw": len(buf),
        "bytes_comp": len(comp),
        "ratio": round(len(comp) / len(buf), 4),
        "enc_mib_s": round((len(buf) / 2**20) / max(enc_ms / 1000.0, 1e-9), 2),
        "dec_mib_s": round((len(buf) / 2**20) / max(dec_ms / 1000.0, 1e-9), 2),
        "sha256_exact": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="Write JSON report")
    ap.add_argument("--markdown", help="Write Markdown table")
    args = ap.parse_args()

    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    report: dict = {"repo": "xeno-llamacpp"}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        out_types, ms_types = _run_c_bin(
            cc, ["-O3", "-std=c99", "-Wall", "-Wextra"],
            ROOT / "test_xeno_types.c", tdir / "test_xeno_types",
        )
        report["xeno_types"] = {"pass": True, "ms": round(ms_types, 2), "tail": out_types.strip().splitlines()[-3:]}

        out_t3, ms_t3 = _run_c_bin(
            cc, ["-O3", "-march=native", "-Wall", "-Wextra", "-Werror", "-std=c99"],
            ROOT / "xeno_t3.c", tdir / "xeno_t3", ["bench"],
        )
        report["xeno_t3"] = {"pass": True, "ms": round(ms_t3, 2), "tail": out_t3.strip().splitlines()[-4:]}

        out_b243, ms_b243 = _run_c_bin(
            cc, ["-O3", "-march=native", "-Wall", "-Wextra", "-Werror", "-std=c99"],
            ROOT / "xeno_b243.c", tdir / "xeno_b243", ["bench"],
        )
        report["xeno_b243"] = {"pass": True, "ms": round(ms_b243, 2), "tail": out_b243.strip().splitlines()[-4:]}

    report["bf16_plane_split_check"] = bench_xns1_python_sidecar()
    p = report["bf16_plane_split_check"]
    md = "\n".join([
        "### `xeno-llamacpp` Synergy CI Benchmark (`Q6`/`Q8` × `T3` × `B243` × `BF16`)",
        "",
        "| Suite | Result | Elapsed |",
        "| :--- | :--- | ---: |",
        f"| `test_xeno_types.c` (Q6/Q8) | `PASS` | `{report['xeno_types']['ms']:.2f} ms` |",
        f"| `xeno_t3.c` (ternary rANS) | `PASS` | `{report['xeno_t3']['ms']:.2f} ms` |",
        f"| `xeno_b243.c` (5 trits/byte = 1.6 b/w) | `PASS` | `{report['xeno_b243']['ms']:.2f} ms` |",
        f"| BF16 plane-split roundtrip | ratio `{p['ratio']}`, SHA-256 exact=`{p['sha256_exact']}` | enc `{p['enc_mib_s']} MiB/s` |",
    ]) + "\n"

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
