"""Run any llama.cpp binary on a XENO sidecar.

Rebuilds the original GGUF from the sidecar (bit-exact, whole-file sha256
verified), then execs the binary with the remaining arguments.

Usage: python xeno_llamacpp.py <llama.cpp binary> model.xenosidecar [args...]
  e.g. python xeno_llamacpp.py llama-cli.exe model.xenosidecar -p "Hello" -n 8
"""
import os
import subprocess
import sys
import tempfile

from xeno_gguf import unpack


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    binary, sidecar, *rest = sys.argv[1:]
    with tempfile.TemporaryDirectory() as d:
        gguf = os.path.join(d, "model.gguf")
        unpack(sidecar, gguf)
        sys.exit(subprocess.call([binary, "-m", gguf, *rest]))


if __name__ == "__main__":
    main()
