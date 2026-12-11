"""Print a compact table of one or more evaluator score files (stdlib only).

usage: python3 redteam/hardening/summarize.py scores.json [scores2.json ...]
"""
import json
import sys

COLS = [("retrieval_accuracy_percent", "retr%", "{:6.1f}"), ("kl_divergence", "KL", "{:9.3e}"),
        ("top1_agreement_percent", "top1%", "{:6.2f}"), ("perplexity_increase_percent", "ppl+%", "{:8.3f}"),
        ("compression_ratio", "ratio", "{:9.2f}"), ("key_relative_error", "k_err", "{:7.4f}"),
        ("value_relative_error", "v_err", "{:7.4f}")]


def main() -> None:
    for path in sys.argv[1:]:
        data = json.load(open(path))
        diag = data.get("_diagnostics", {})
        print(f"== {path}   vanilla: {diag.get('_vanilla')}")
        for exp, block in data["experiments"].items():
            print(f"-- {exp}")
            print("  " + f"{'entry':22s}" + " ".join(f"{h:>9s}" for _, h, _ in COLS) + "  cpu(enc/dec)  status")
            for name, m in sorted(block["results"].items()):
                tier = exp.split("_")[-1]
                d = diag.get(name, {}).get(tier, {}) or {}
                cpu = d.get("codec_cpu_seconds") or {}
                vals = " ".join(f"{fmt.format(m[k]):>9s}" for k, _, fmt in COLS)
                status = d.get("failed") or "ok"
                print(f"  {name:22s}{vals}  {cpu.get('encode', 0):6.0f}/{cpu.get('decode', 0):5.0f}  {str(status)[:110]}")
        for name, d in sorted(diag.items()):
            if isinstance(d, dict) and d.get("codec_log_tail") and any(
                    (d.get(t) or {}).get("failed") for t in ("16x", "32x")):
                print(f"   [{name} log tail] " + d["codec_log_tail"][-700:].replace("\n", "\n   | "))


if __name__ == "__main__":
    main()
