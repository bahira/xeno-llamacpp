"""Why does PPL explode despite high weight cosine? Inspect one real Linear:
LUT exponent coverage, fraction of weights the codec zeroes, per-magnitude error.
"""
import os
import subprocess

import numpy as np
import torch
from transformers import AutoModelForCausalLM

REPO = r"C:\Users\Yuri\Documents\xeno-repos\xeno-llamacpp"
WORK = r"C:\Users\Yuri\AppData\Local\Temp\opencode\xenoq"


def wsl_path(p):
    return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")


m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                        torch_dtype=torch.float32, local_files_only=True).eval()
lin = next(mod for mod in m.modules() if isinstance(mod, torch.nn.Linear))
w = lin.weight.detach().float().contiguous().numpy()
w.tofile(os.path.join(WORK, "diag.f32"))
os.makedirs(WORK, exist_ok=True)
for mode in ("q8", "q6"):
    r = subprocess.run(["wsl", "bash", "-c",
                        f"cd {wsl_path(WORK)} && {wsl_path(REPO)}/ppl_xeno_q6q8 {mode} diag.f32 dq.f32"],
                       capture_output=True, text=True)
    dq = np.fromfile(os.path.join(WORK, "dq.f32"), dtype=np.float32).reshape(w.shape)
    head = [l for l in r.stderr.splitlines() if l.startswith("lut")]
    print(f"[{mode}] {head[0] if head else ''}")
    print(f"[{mode}] shape {w.shape}: original zeros {np.mean(w == 0):.3f}, "
          f"dequant zeros {np.mean(dq == 0):.3f}, "
          f"weights killed (orig!=0, dq==0) {np.mean((w != 0) & (dq == 0)):.3f}")
    # error by magnitude decile of |w|
    mag = np.abs(w).ravel()
    err = np.abs(dq.ravel() - w.ravel())
    qs = np.quantile(mag, np.linspace(0, 1, 11))
    for i in range(10):
        mask = (mag >= qs[i]) & (mag <= qs[i + 1])
        if mask.any():
            print(f"       |w| in [{qs[i]:.2e},{qs[i+1]:.2e}]: rel err {np.mean(err[mask]/ (mag[mask]+1e-30)):.3f}")
