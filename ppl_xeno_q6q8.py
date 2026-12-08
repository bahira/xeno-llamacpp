"""End-to-end perplexity of the XENO Q6/Q8 ggml-style types on a real model.

Quantizes every Linear weight of Qwen2.5-0.5B-Instruct with the actual
`xeno_ggml_types.h` codec (via the WSL helper `ppl_xeno_q6q8`, built from this
repo's header), swaps the dequantized weights back into the model, and measures
perplexity on real English prose. This is the quality number the README's
"no perplexity against Q6_K/Q8_0" limit asks for - not a speed benchmark and not
yet a llama.cpp run.

Usage (Windows python, WSL available):
    python ppl_xeno_q6q8.py q8 [q6 ...]
"""
import os
import subprocess
import sys

import torch
import torch.nn as nn
import torch.nn.functional as Fn
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

MID = "Qwen/Qwen2.5-0.5B-Instruct"
N_TOK = 512
REPO = r"C:\Users\Yuri\Documents\xeno-repos\xeno-llamacpp"
WORK = r"C:\Users\Yuri\AppData\Local\Temp\opencode\xenoq"
os.makedirs(WORK, exist_ok=True)


def wsl_path(p):
    return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")


text = ""
for f in ("XPv4.md", "XENOTRUEPAPER.md", "XENO-MPPI.md"):
    p = os.path.join(r"C:\Users\Yuri\Documents\XENO-2765\papers", f)
    if os.path.exists(p):
        text += open(p, encoding="utf-8", errors="ignore").read() + "\n"
tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
ids = tok(text, return_tensors="pt").input_ids[:, :N_TOK]
print(f"corpus: {ids.shape[1]} tokens of real paper prose", flush=True)


def ppl(m):
    with torch.no_grad():
        lg = m(ids).logits
    return float(torch.exp(Fn.cross_entropy(lg[0, :-1].float(), ids[0, 1:])))


model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32,
                                            local_files_only=True).eval()
ppl_fp = ppl(model)
print(f"PPL fp32 {ppl_fp:.3f}", flush=True)

for mode in sys.argv[1:] or ["q8", "q6"]:
    # fresh model per mode
    m = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32,
                                            local_files_only=True).eval()
    linears = [mod for mod in m.modules() if isinstance(mod, nn.Linear)]
    # dump weights
    for i, lin in enumerate(linears):
        lin.weight.detach().float().contiguous().numpy().tofile(os.path.join(WORK, f"in_{i}.f32"))
    # one shell script, no quoting layers between Windows and WSL
    script = os.path.join(WORK, "run.sh")
    with open(script, "w", newline="\n") as fh:
        fh.write(f"cd {wsl_path(WORK)}\nrm -f cos.txt\n"
                 f"for f in in_*.f32; do\n"
                 f"  {wsl_path(REPO)}/ppl_xeno_q6q8 {mode} \"$f\" \"out_${{f#in_}}\" 2>>cos.txt || exit 1\n"
                 f"done\n")
    r = subprocess.run(["wsl", "bash", wsl_path(script)], capture_output=True, text=True)
    if r.returncode != 0:
        print("helper failed:", r.stderr[-500:], open(os.path.join(WORK, "cos.txt")).read()[-300:])
        sys.exit(1)
    # load back
    cos_lines = open(os.path.join(WORK, "cos.txt")).read().strip().splitlines()
    for i, lin in enumerate(linears):
        dq = torch.from_numpy(
            np.fromfile(os.path.join(WORK, f"out_{i}.f32"), dtype=np.float32)
        ).reshape(lin.weight.shape)
        lin.weight.data.copy_(dq)
    ppl_q = ppl(m)
    print(f"{mode}: PPL {ppl_fp:.3f} -> {ppl_q:.3f}  ratio {ppl_q / ppl_fp:.4f}x  "
          f"({len(linears)} Linears, last cos {cos_lines[-1].split()[0] if cos_lines else '?'})", flush=True)
    for f in os.listdir(WORK):
        if f.endswith(".f32") or f == "cos.txt":
            os.remove(os.path.join(WORK, f))
    del m
