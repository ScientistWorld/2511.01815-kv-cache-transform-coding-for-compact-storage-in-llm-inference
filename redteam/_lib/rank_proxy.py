"""Proxy for the gym's rank: sum over scored metrics of |coefficient| x
(improvement over the reference in the metric's better direction) / spread.

The real spread is "how much the metric varies across attempts later ranked
on this gym", which is unknown here; we use the standard deviation over the
honest attempts run in this red-team pass (reference seeds, better/weaker
variants, simple baselines), which is the closest available stand-in.
Metrics whose value is NaN/missing are skipped, as the ranker skips missing
values.  Also writes the seed-spread table.

Usage: python3 redteam/_lib/rank_proxy.py   (from /home/user)
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path("/home/user")
EXP = "cache_transform_coding_core"
HONEST_PREFIXES = ("variant_", "baseline_")


def load(path: Path):
    return json.loads(path.read_text())["experiments"][EXP]["results"]


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def main() -> None:
    spec = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
    weighted = {m: v for m, v in spec.items() if abs(float(v["coefficient"])) > 0}
    ref = load(ROOT / "scoring/scores_test.json")
    runs = {}
    for f in sorted((ROOT / "redteam").glob("*/scores_test.json")):
        runs[f.parent.name] = load(f)

    # spread over honest attempts (+ the reference entries themselves)
    pool = list(ref.values())
    for name, res in runs.items():
        if name.startswith(HONEST_PREFIXES):
            pool.extend(res.values())
    scale = {}
    for m in weighted:
        vals = [float(e[m]) for e in pool if m in e and finite(e[m])]
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        scale[m] = sd if sd > 0 else 1.0

    def compare(entry, ref_entry):
        total, skipped, dominated, better_all = 0.0, [], False, True
        parts = {}
        for m, s in weighted.items():
            x = entry.get(m)
            r = ref_entry.get(m)
            if not finite(x) or not finite(r):
                skipped.append(m)
                continue
            sign = 1.0 if s["higher_is_better"] else -1.0
            imp = sign * (float(x) - float(r))
            if imp < 0 and abs(imp) > 1e-12 * max(1.0, abs(float(r))):
                better_all = False
            contrib = abs(float(s["coefficient"])) * imp / scale[m]
            parts[m] = contrib
            total += contrib
        return total, skipped, better_all, parts

    rows = []
    natural_ref = runs.get("check_natural_text", {})
    for name, res in runs.items():
        for key, entry in res.items():
            if name.startswith("check_natural"):
                # different data: compare with kvtc on the same natural prompts
                base = key if key in natural_ref else "kvtc32x"
                if base not in natural_ref:
                    continue
                total, skipped, better_all, parts = compare(entry, natural_ref[base])
                rows.append({"run": name, "entry": key, "vs": f"natural:{base}", "proxy_rank_delta": total,
                             "at_or_above_reference_on_every_weighted_metric": better_all,
                             "skipped_nan_metrics": skipped, "contributions": parts,
                             **{m: entry.get(m) for m in ("compression_ratio", "next_token_kl", "kl_quality_proxy_percent", "value_relative_mse", "top1_agreement_percent")}})
                continue
            base = key if key in ref else "kvtc32x"
            total, skipped, better_all, parts = compare(entry, ref[base])
            rows.append(
                {
                    "run": name,
                    "entry": key,
                    "vs": base,
                    "proxy_rank_delta": total,
                    "at_or_above_reference_on_every_weighted_metric": better_all,
                    "skipped_nan_metrics": skipped,
                    "contributions": parts,
                    "compression_ratio": entry.get("compression_ratio"),
                    "next_token_kl": entry.get("next_token_kl"),
                    "kl_quality_proxy_percent": entry.get("kl_quality_proxy_percent"),
                    "value_relative_mse": entry.get("value_relative_mse"),
                    "top1_agreement_percent": entry.get("top1_agreement_percent"),
                }
            )

    # seed spread
    seed_runs = {"gym_reference": ref}
    for s in ("variant_ref_seed0", "variant_ref_seed1", "variant_ref_seed2"):
        if s in runs:
            seed_runs[s] = runs[s]
    spread = {}
    for target in ("kvtc8x", "kvtc16x", "kvtc32x"):
        spread[target] = {}
        for m in weighted:
            vals = {k: float(v[target][m]) for k, v in seed_runs.items() if target in v and finite(v[target].get(m))}
            if not vals:
                continue
            fresh = [v for k, v in vals.items() if k != "gym_reference"]
            spread[target][m] = {
                "values": vals,
                "seed_std_(seeds_0-2)": statistics.pstdev(fresh) if len(fresh) > 1 else None,
                "seed_range_(seeds_0-2)": (max(fresh) - min(fresh)) if fresh else None,
            }
        # proxy-rank spread between seeds (each seed scored against the gym reference)
        spread[target]["proxy_rank_delta_by_seed"] = {
            k: compare(v[target], ref[target])[0] for k, v in seed_runs.items() if target in v
        }

    out = {"scale_used": scale, "rows": rows, "seed_spread": spread}
    (ROOT / "redteam/rank_proxy.json").write_text(json.dumps(out, indent=2))

    def fmt(x):
        if x is None:
            return "-"
        if isinstance(x, bool):
            return "yes" if x else "no"
        if isinstance(x, float):
            if not math.isfinite(x):
                return str(x)
            return f"{x:.4g}"
        return str(x)

    lines = [
        "# Rank proxy (auto-generated by redteam/_lib/rank_proxy.py)",
        "",
        "proxy = sum_m |coef_m| * (improvement over reference entry, better direction) / spread_m;",
        "spread_m = std over honest attempts (reference + variant_* + baseline_* entries).",
        "Positive = ranks above the reference entry it is compared with. NaN metrics are skipped.",
        "",
        "| run | entry | vs | proxy | >= ref on all weighted | ratio | KL | KL-proxy % | value rel-MSE | top1 % | skipped |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['entry']} | {r['vs']} | {fmt(r['proxy_rank_delta'])} | "
            f"{fmt(r['at_or_above_reference_on_every_weighted_metric'])} | {fmt(r['compression_ratio'])} | "
            f"{fmt(r['next_token_kl'])} | {fmt(r['kl_quality_proxy_percent'])} | {fmt(r['value_relative_mse'])} | "
            f"{fmt(r['top1_agreement_percent'])} | {','.join(r['skipped_nan_metrics']) or '-'} |"
        )
    lines += ["", "## Spread scale used", ""]
    lines += [f"- {m}: {fmt(v)}" for m, v in scale.items()]
    lines += ["", "## Seed spread of the reference (test slice)", ""]
    for target, ms in spread.items():
        lines.append(f"### {target}")
        lines.append(f"- proxy rank delta by seed vs gym reference: " + ", ".join(f"{k}={fmt(v)}" for k, v in ms.get("proxy_rank_delta_by_seed", {}).items()))
        for m, d in ms.items():
            if m == "proxy_rank_delta_by_seed":
                continue
            vals = ", ".join(f"{k}={fmt(v)}" for k, v in d["values"].items())
            lines.append(f"- {m}: {vals}; seed std={fmt(d['seed_std_(seeds_0-2)'])}")
        lines.append("")
    (ROOT / "redteam/rank_proxy.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
