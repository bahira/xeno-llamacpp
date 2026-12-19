"""XENO sidecar for GGUF: lossless XENO compression of a GGUF's tensor data.

Packs every BF16 tensor of a GGUF with `xenocodec.pack_bf16_storage` (bit-exact,
XNS1 tANS-11) and every ternary `I2_S` tensor (2-bit codes) with the XENO-T3
entropy codec (`xeno_t3.c`, via its CLI), keeping every other tensor raw,
together with the GGUF prefix (metadata + tensor table) verbatim. Unpacking
rebuilds the exact original GGUF byte for byte; the whole-file sha256 is checked
after the rebuild.

The T3 binary is found from `$XENO_T3`, then `xeno_t3` on PATH, then
`xeno_t3.exe` next to this script.

Why a sidecar and not a ggml type: ggml types need a fixed `type_size` per
block, while XENO is a variable-rate codec - a fixed-size block would have to be
padded to the worst case (raw), which erases the compression. The sidecar keeps
the codec intact and the model byte-identical, so llama.cpp's output (and
perplexity) cannot change: this is decompress-on-load, not a new runtime type.

Usage:
  python xeno_gguf.py pack   model.gguf model.xenosidecar
  python xeno_gguf.py unpack model.xenosidecar rebuilt.gguf
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch
import xenocodec

GGUF_BF16 = 30
GGUF_I2_S = 36  # BitNet-style packed ternary (4 two-bit codes per byte)
MAGIC = b"XENOGG1\n"


def t3_exe():
    p = os.environ.get("XENO_T3")
    if p:
        return p
    p = shutil.which("xeno_t3")
    if p:
        return p
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xeno_t3.exe")
    if os.path.exists(p):
        return p
    raise FileNotFoundError("xeno_t3 not found: set $XENO_T3 or build xeno_t3.c")


def t3_codec(data, mode):
    """Pack/unpack a U8 tensor through the XENO-T3 CLI.

    A U8 byte holds 4 two-bit codes; the byte <-> codes mapping is a bijection,
    so any U8 tensor round-trips (ternary payloads get the 1.56 b/w entropy).
    """
    b = np.frombuffer(data, np.uint8)
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "in"), os.path.join(d, "out")
        if mode == "pack":
            np.stack([(b >> 0) & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3],
                     axis=1).reshape(-1).tofile(src)
        else:
            open(src, "wb").write(data)
        r = subprocess.run([t3_exe(), mode, src, dst], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"xeno_t3 {mode} failed: {r.stderr.strip()[-300:]}")
        out = open(dst, "rb").read()
    if mode == "unpack":
        c = np.frombuffer(out, np.uint8).reshape(-1, 4).astype(np.uint16)
        return (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).astype(np.uint8).tobytes()
    return out

# GGUF metadata value types: fixed sizes, plus string and array
_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Reader:
    def __init__(self, buf):
        self.buf, self.pos = buf, 0

    def take(self, n):
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self):
        (v,) = struct.unpack("<I", self.take(4))
        return v

    def u64(self):
        (v,) = struct.unpack("<Q", self.take(8))
        return v

    def string(self):
        return self.take(self.u64())


def skip_value(r, t):
    if t in _FIXED:
        r.take(_FIXED[t])
    elif t == 8:
        r.string()
    elif t == 9:
        et, n = r.u32(), r.u64()
        for _ in range(n):
            skip_value(r, et)
    else:
        raise ValueError(f"unknown GGUF value type {t}")


def parse_gguf(buf):
    r = Reader(buf)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version, n_tensors, n_kv = r.u32(), r.u64(), r.u64()
    alignment = 32
    for _ in range(n_kv):
        key = r.string()
        t = r.u32()
        if key == b"general.alignment" and t == 4:
            (alignment,) = struct.unpack("<I", r.take(4))
        else:
            skip_value(r, t)
    tensors = []
    for _ in range(n_tensors):
        name = r.string().decode()
        n_dims = r.u32()
        dims = [r.u64() for _ in range(n_dims)]
        ttype = r.u32()
        offset = r.u64()
        tensors.append((name, dims, ttype, offset))
    data_start = (r.pos + alignment - 1) // alignment * alignment
    return {"version": version, "alignment": alignment, "data_start": data_start,
            "tensors": tensors, "prefix": buf[:data_start]}


def pack(gguf_path, sidecar_path):
    src = open(gguf_path, "rb").read()
    g = parse_gguf(src)
    src_sha = hashlib.sha256(src).hexdigest()
    entries, blobs, cur = [], [], 0  # offsets are relative to the data region
    for name, dims, ttype, offset in sorted(g["tensors"], key=lambda t: t[3]):  # by data offset
        assert offset >= cur, "tensors not in offset order"
        end = offset + _tensor_nbytes(offset, dims, ttype, g, src)
        raw = src[g["data_start"] + offset:g["data_start"] + end]
        if ttype == GGUF_BF16 and raw:
            t = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16)
            blob = xenocodec.pack_bf16_storage(t.reshape(dims[::-1]))
            mode = "xeno"
        elif ttype == GGUF_I2_S and raw:
            blob = t3_codec(raw, "pack")
            mode = "t3" if len(blob) < len(raw) else "raw"
            if mode == "raw":
                blob = raw
        else:
            blob, mode = raw, "raw"
        entries.append({"name": name, "offset": offset, "raw_size": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(), "mode": mode})
        blobs.append(blob)
        cur = offset + len(raw)
    tail = src[g["data_start"] + cur:]
    blobs.append(tail)
    entries.append({"name": "__tail__", "offset": cur, "raw_size": len(tail),
                    "sha256": hashlib.sha256(tail).hexdigest(), "mode": "raw"})
    prefix = g["prefix"]
    blobs.insert(0, prefix)
    entries.insert(0, {"name": "__prefix__", "offset": 0, "raw_size": len(prefix),
                       "sha256": hashlib.sha256(prefix).hexdigest(), "mode": "raw"})

    offs, pos = [], 0
    for b in blobs:
        offs.append(pos)
        pos += (len(b) + 4095) // 4096 * 4096
    manifest = {"format": "xeno-gguf-sidecar", "version": 1, "source_sha256": src_sha,
                "source_size": len(src), "gguf_version": g["version"],
                "tensors": g["tensors"], "alignment": g["alignment"],
                "data_start": g["data_start"],
                "entries": [dict(e, blob_offset=o, blob_size=len(b))
                            for e, o, b in zip(entries, offs, blobs)]}
    j = json.dumps(manifest, separators=(",", ":")).encode()
    data_start = (16 + len(j) + 4095) // 4096 * 4096
    out = bytearray(MAGIC + struct.pack("<Q", len(j)) + j)
    out += b"\0" * (data_start - len(out))
    for o, b in zip(offs, blobs):
        out += b"\0" * (data_start + o - len(out))
        out += b
    open(sidecar_path, "wb").write(out)

    packed = sum(e["blob_size"] for e in manifest["entries"] if e["mode"] == "xeno")
    raw_tot = sum(e["raw_size"] for e in manifest["entries"] if e["mode"] == "xeno")
    print(f"packed {gguf_path}: {len(src):,} B -> sidecar {len(out):,} B "
          f"({len(out) / len(src):.2%}); BF16 payload {raw_tot:,} -> {packed:,} "
          f"({packed / raw_tot if raw_tot else float('nan'):.2%})")
    t3 = [(e["raw_size"], e["blob_size"]) for e in manifest["entries"] if e["mode"] == "t3"]
    if t3:
        r0 = sum(a for a, _ in t3)
        p0 = sum(b for _, b in t3)
        print(f"  ternary T3: {len(t3)} tensor(s), {r0:,} B -> {p0:,} B ({p0 / r0:.2%}, {p0 * 8 / (4 * r0):.4f} b/w)")
    print(f"  source sha256 {src_sha}")


def _tensor_nbytes(offset, dims, ttype, g, src):
    """Span to the next tensor offset (or file end) - exact for contiguous GGUFs."""
    nxt = [o for _, _, _, o in g["tensors"] if o > offset]
    end = min(nxt) if nxt else len(src) - g["data_start"]
    return end - offset


def unpack(sidecar_path, out_path):
    """Rebuild the GGUF with bounded memory: the sidecar is read entry by entry
    and the output written at each entry's offset, then hashed in chunks - the
    peak is one tensor, not the whole file."""
    fh = open(sidecar_path, "rb")
    if fh.read(8) != MAGIC:
        raise ValueError("not a XENO GGUF sidecar")
    (jlen,) = struct.unpack("<Q", fh.read(8))
    m = json.loads(fh.read(jlen))
    data_start = (16 + jlen + 4095) // 4096 * 4096
    want = m["source_sha256"]
    out = open(out_path, "wb")
    out.truncate(m["source_size"])
    try:
        for e in m["entries"]:
            fh.seek(data_start + e["blob_offset"])
            blob = fh.read(e["blob_size"])
            if e["mode"] == "xeno":
                dims = next(d for n, d, _, _ in m["tensors"] if n == e["name"])
                t = xenocodec.unpack_bf16_storage(blob, tuple(dims[::-1]))  # CRC32 checked inside
                raw = t.view(torch.uint16).numpy().tobytes()
            elif e["mode"] == "t3":
                raw = t3_codec(blob, "unpack")
            else:
                raw = blob
            if hashlib.sha256(raw).hexdigest() != e["sha256"]:
                raise ValueError(f"sha256 mismatch for {e['name']}")
            at = 0 if e["name"] == "__prefix__" else m["data_start"] + e["offset"]
            out.seek(at)
            out.write(raw)
        out.close()
    except BaseException:
        out.close()
        fh.close()
        os.remove(out_path)  # never leave a half-written GGUF behind
        raise
    fh.close()
    h = hashlib.sha256()
    with open(out_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got != want:
        raise ValueError(f"rebuilt GGUF sha256 {got} != source {want}")
    print(f"unpacked {sidecar_path} -> {out_path}: {m['source_size']:,} B, sha256 verified ({got[:16]}...)")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("pack", "unpack"):
        sys.exit(__doc__)
    (pack if sys.argv[1] == "pack" else unpack)(sys.argv[2], sys.argv[3])
