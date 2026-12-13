#!/usr/bin/env python3
"""Build a clean, compact JSONL dataset from job logs for a small XENO triage router."""

import argparse
import json
import re
from pathlib import Path


def classify_log(text: str) -> tuple[str, str]:
    lower = text.lower()
    if "workflow does not have 'workflow_dispatch'" in lower or "status\": \"422\"" in lower:
        return "ERROR_422_DISPATCH", "workflow_dispatch_missing"
    if "not found" in lower or "\"404\"" in lower:
        return "ERROR_404_NOT_FOUND", "resource_missing"
    if "timeout" in lower:
        return "TIMEOUT_RUNNER", "runner_timeout"
    if "parity drift" in lower or "fail" in lower:
        return "PARITY_FAIL", "numerical_drift"
    if "status=pass" in lower or "parity=pass" in lower or "\"ok\": true" in lower:
        return "PASS_VERIFIED", "ok"
    return "UNKNOWN_LOG", "unclassified"


def extract_metric(text: str) -> str:
    m = re.search(r"rel_err=([0-9.eE+-]+)", text)
    if m:
        return f"rel_err={m.group(1)}"
    m2 = re.search(r"([0-9]+\.[0-9]+)\s*(?:GB/s|MiB/s|ms)", text)
    return m2.group(0) if m2 else "none"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    args = parser.parse_args()

    records = []
    for p in sorted(args.input_dir.glob("*.log")):
        raw = p.read_text(encoding="utf-8", errors="replace")
        label, err_class = classify_log(raw)
        kv_match = re.search(r"^KV_SUMMARY\|.*$", raw, flags=re.M)
        records.append({
            "source_file": p.name,
            "label": label,
            "error_class": err_class,
            "metric": extract_metric(raw),
            "kv_summary": kv_match.group(0) if kv_match else "",
            "excerpt": " ".join(raw.splitlines()[-8:])[:400],
        })

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records -> {args.output_jsonl}")


if __name__ == "__main__":
    main()
