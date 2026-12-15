"""Read all paired receipts and independent cold-memory runs. No benchmark execution."""

from pathlib import Path
import gzip
from statistics import median
import hashlib
import json

HERE = Path(__file__).parent


def sha(filename):
    return hashlib.sha256((HERE / filename).read_bytes()).hexdigest()


def load(tag, chip):
    name = HERE / f"{tag}-{chip}.json"
    d = json.loads(
        gzip.decompress(name.with_suffix(".json.gz").read_bytes())
        if tag in ("paired", "replicated")
        else name.read_bytes()
    )
    w = d["worker"]
    assert (
        w["quiesce_mode"] == "headroom" and w["cores"] == 4 and w["exit_code"] == 0 and w["swap_delta_mib"] == 0
    )
    assert (
        d["script_sha256"] == sha("memory256.py" if tag == "mem256" else "guard.py") and d["backend"] == "neon"
    )
    assert max(d["end_state"]["peak"], w["peak_phys_footprint_mib"] * 2**20) < 0.78 * 8e9
    return d


def unchanged(stats):
    return (
        not any(stats[k] for k in ("lost_recall", "changed_order", "changed_decisions"))
        and stats["exact_scores"]
    )


def main(rep=False):
    winners = {}
    lines = [
        "# Filtered grouped9 audit",
        "",
        "Median call time in milliseconds. Ratios compare the prior policy with masked R128. Each paired timing row covers six rounds alternating ABBA and BAAB. Ratios over 1 favor the candidate. The latency column shows candidate p95 divided by full-refinement p95. Rows with a pass in this table still require adversarial parity.",
        "",
    ]
    for chip in ["M4", "M5"]:
        paired = load("replicated" if rep else "paired", chip)
        assert paired["run_sha256"] == sha("replicate.py" if rep else "run_probe.py")
        rows = paired["rows"]
        assert len(rows) == (50 if rep else 190) and len(paired["fallback"]) == 5
        assert all("sparse_subset_cpu" in x for x in paired["fallback"])
        stock = load("full", chip)
        masked = load("mem256" if rep else "native", chip)
        mem = masked["worker"]["peak_phys_footprint_mib"] / stock["worker"]["peak_phys_footprint_mib"]
        assert stock["queries"] == masked["queries"]
        lines.extend(
            [
                f'## {paired["host"]}',
                "",
                f'Worker peak relative to stock was {mem:.4f}×. First call took {stock["cold"][0][1]:.2f} ms for full refinement and {masked["cold"][0][1]:.2f} ms for the masked candidate. The masked index retained {masked["cache_bytes"]:,} bytes of packed blocks.',
                "",
                "| Filter | Input | B | Same R128 | Full | Masked R128 | Same / masked | Full / masked | p95 ratio | IDs changed vs same / full | Recall | Slice |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for r in rows:
            if r["scenario"] not in ("edge", "ties") and r["n"] > 128:
                assert r["native"]["routes"][0].startswith("cpp_bitset:")
                assert r["same"]["routes"][0].startswith(
                    "sparse_subset_cpu" if r["n"] <= 25000 else "cpp_bitset:"
                )
            if "vs_full" not in r:
                continue
            a, c = r["vs_same"], r["vs_full"]
            key = (r["scenario"], r["how"], r["b"])
            native = r["native"]
            passed = (
                mem <= 1.02
                and all(
                    t["median_ratio"] >= 1.2 and t["throughput_ratio"] >= 1.2 and t["tail_ratio"] <= 1.05
                    for t in (a, c)
                )
                and all(unchanged(s) for s in (native, native["vs_full"]))
                and native["hits"] >= 0.99 * native["slots"]
            )
            winners.setdefault(key, []).append(passed)
            for t in (a, c):
                assert len(t["raw_us"]["A"]) == len(t["raw_us"]["B"]) == 12
                for arm in ("A", "B"):
                    assert median(t["raw_us"][arm]) == t["median_p95_us"][arm][0]
            lines.append(
                f'| {key[0]} | {key[1]} | {key[2]} | {a["median_p95_us"]["A"][0]/1000:.3f} | {c["median_p95_us"]["A"][0]/1000:.3f} | {c["median_p95_us"]["B"][0]/1000:.3f} | {a["throughput_ratio"]:.2f} | {c["throughput_ratio"]:.2f} | {c["tail_ratio"]:.2f} | {len(native["changed_order"])} / {len(native["vs_full"]["changed_order"])} | {100*native["hits"]/native["slots"]:.2f}% | {"pass" if passed else "reject"} |'
            )
        lines += [
            "",
            "Each line below counts shapes across both filter forms, five widths and applicable predicates. A failed shape has any query with different result IDs, exact scores, threshold decisions or recall loss. The last column compares native R256 against full refinement.",
            "",
            "| Eligible | Shapes | Native R128 minimum recall | Changed vs same | Changed vs full | R256 changed vs full |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for count in [0, 3, 128, 2048, 4096, 10000, 24999, 25000, 25001, 50000, "ties"]:
            sample = [
                r
                for r in rows
                if (r["scenario"] == "ties" if count == "ties" else r["n"] == count and r["scenario"] != "ties")
            ]
            if not sample:
                continue
            hit = min(
                (r["native"]["hits"] / r["native"]["slots"] for r in sample if r["native"]["slots"]),
                default=None,
            )
            changed = sum(not unchanged(r["native"]) for r in sample)
            compare = [
                sum(not unchanged(r[tag]["vs_full"]) for r in sample) if "full" in sample[0] else "—"
                for tag in ("native", "wide")
            ]
            quality = f"{hit*100:.2f}%" if hit is not None else "—"
            lines.append(f"| {count} | {len(sample)} | {quality} | {changed} | {compare[0]} | {compare[1]} |")
        lines.append("")
    lines.append(
        f"{sum(all(v) for v in winners.values())} of {len(winners)} ordinary 10K slices passed on both chips before the cutoff-tie test."
    )
    if rep:
        lines = [s.replace("R256", "R512").replace("R128", "R256") for s in lines]
    (HERE / ("replication.md" if rep else "measurements.md")).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
    if (HERE / "replicated-M5.json.gz").exists():
        main(True)
