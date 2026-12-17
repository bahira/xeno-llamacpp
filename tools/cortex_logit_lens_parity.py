#!/usr/bin/env python3
# 40-layer Logit Lens parity verifier for Qwen4-35B-A3B-XENO vs reference GGUF/BF16.
# Aligned with CORTEX server/model_adapters.py (:8082 llama-server & :8766 hook server).
import argparse, hashlib, json, math, pathlib, urllib.request

def canonical_sha256(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]

def kl_div(p, q, eps=1e-12):
    return sum(pi * math.log((pi + eps) / (qi + eps)) for pi, qi in zip(p, q))

def cosine_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-12
    nb = math.sqrt(sum(y * y for y in b)) or 1e-12
    return dot / (na * nb)

def http_get_json(url: str, timeout: float = 2.0):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))

def probe_cortex_backends(llama_url: str, hook_url: str) -> dict:
    out = {}
    root = llama_url.rstrip("/")
    try:
        h = http_get_json(f"{root}/health", timeout=1.5)
        props = http_get_json(f"{root}/props", timeout=1.5)
        out["local_qwen4"] = {"reachable": True, "url": llama_url, "status": h.get("status", "ok"), "model_path": props.get("model_path", "local-gguf"), "supports_logprobs": True}
    except Exception as exc:
        out["local_qwen4"] = {"reachable": False, "url": llama_url, "error": str(exc)}
    hroot = hook_url.rstrip("/")
    try:
        hh = http_get_json(f"{hroot}/health", timeout=1.5)
        out["pytorch_hooks"] = {"reachable": True, "url": hook_url, "model": hh.get("model", ""), "n_layers": hh.get("n_layers", 40)}
    except Exception as exc:
        out["pytorch_hooks"] = {"reachable": False, "url": hook_url, "error": str(exc)}
    return out

def compare_layers(ref_layers: list, xeno_layers: list) -> dict:
    n = min(len(ref_layers), len(xeno_layers))
    per_layer = []
    top1_matches = 0
    max_abs_global = 0.0
    for idx in range(n):
        r, x = ref_layers[idx], xeno_layers[idx]
        max_abs = max((abs(a - b) for a, b in zip(r, x)), default=0.0)
        max_abs_global = max(max_abs_global, max_abs)
        cos = cosine_sim(r, x)
        kl = kl_div(softmax(r), softmax(x))
        top1_eq = (r.index(max(r)) == x.index(max(x))) if r and x else True
        top1_matches += int(top1_eq)
        per_layer.append({"layer": idx, "top1_match": top1_eq, "cosine": round(cos, 6), "kl_div": round(kl, 6), "max_abs_err": round(max_abs, 6)})
    return {"layers_checked": n, "top1_agreement": round(top1_matches / max(1, n), 6), "max_abs_err": round(max_abs_global, 6), "bit_exact": max_abs_global == 0.0, "alpha_quant": 1.0 if max_abs_global == 0.0 else round(max(0.0, 1.0 - max_abs_global), 6), "per_layer": per_layer}

def run_self_test() -> dict:
    layers = [[round(math.sin((l + 1) * (k + 1) * 0.17), 6) for k in range(16)] for l in range(40)]
    parity = compare_layers(layers, layers)
    assert parity["layers_checked"] == 40
    assert parity["bit_exact"] is True
    assert parity["top1_agreement"] == 1.0
    payload = {"schema": "xeno_cortex_parity_v2", "mode": "self_test_40L", "model": "Qwen4-35B-A3B-XENO", "parity": {k: v for k, v in parity.items() if k != "per_layer"}}
    payload["receipt_sha256"] = canonical_sha256(payload)
    return payload

def main():
    p = argparse.ArgumentParser(description="XENO <-> CORTEX (:8082 / :8766) 40-Layer Logit Lens Parity")
    p.add_argument("--llama-url", default="http://127.0.0.1:8082")
    p.add_argument("--hook-url", default="http://127.0.0.1:8766")
    p.add_argument("--ref-json", default="")
    p.add_argument("--xeno-json", default="")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--out", default="")
    a = p.parse_args()
    if a.self_test:
        payload = run_self_test()
    else:
        payload = {"schema": "xeno_cortex_parity_v2", "model": "Qwen4-35B-A3B-XENO", "backends": probe_cortex_backends(a.llama_url, a.hook_url)}
        if a.ref_json and a.xeno_json:
            ref = json.loads(pathlib.Path(a.ref_json).read_text(encoding="utf-8"))
            xeno = json.loads(pathlib.Path(a.xeno_json).read_text(encoding="utf-8"))
            payload["parity"] = compare_layers(ref.get("layers", ref), xeno.get("layers", xeno))
        payload["receipt_sha256"] = canonical_sha256(payload)
    text = json.dumps(payload, indent=2)
    if a.out:
        pathlib.Path(a.out).write_text(text, encoding="utf-8")
    print(text)

if __name__ == "__main__":
    main()
