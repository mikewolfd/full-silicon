"""Recheck the original profile sweep and independent receipts with integer recall floors."""

from fractions import Fraction
import gzip
import json
from pathlib import Path
from statistics import median

from bench_vpack_profiles import TARGETS, select, select_all
from fast_shared import vpack_profile

HERE = Path(__file__).parent


def check_receipt(w):
    assert w["exit_code"] == 0 and w["quiesce_mode"] == "headroom" and w["swap_delta_mib"] <= 0
    assert w.get("cores", w.get("requested_cpu_cores")) == 4
    return [
        gb
        for gb in (8, 16, 24, 36, 48)
        if Fraction(str(w["peak_phys_footprint_mib"])) * 2**20 * 100 < gb * 10**9 * 78
    ]


def passes(row, target):
    ratio = Fraction(str(target))
    return row["hits"] * ratio.denominator >= row["slots"] * ratio.numerator


def check_calibration(chip, runs):
    rows = []
    memory = {}
    for run in runs:
        if run["host"]["chip"] != "Apple " + chip:
            continue
        assert run["threads"] == 4
        memory[run["worker"]["job_id"]] = check_receipt(run["worker"])
        for r in run["rows"]:
            assert 0 <= r["hits"] <= r["slots"] and r["recall"] == r["hits"] / r["slots"]
            for p in r["profiles"]:
                floor = TARGETS[p][0]
                assert passes(r, floor) == (r["recall"] >= floor)
            rows.append(r)
    assert len(rows) == 351 and len(memory) == 11
    selected = select_all(rows)
    assert selected["local_rag"]["depth"] == 48
    # Prefer higher recall at a small incremental cost per retrieval.
    [selected["local_rag"]] = [
        r
        for r in rows
        if "local_rag" in r["profiles"]
        and r["precision"] == "fp16"
        and r["codec"] == "pq4d_c16"
        and r["depth"] == 128
    ]
    assert selected["local_rag"]["missed_queries"] == 8
    selected["bulk_cpu"] = select([r for r in rows if r["device"] == "cpu"], "bulk")
    for name, r in selected.items():
        base = "filtered" if name.startswith("filtered_") else "bulk" if name == "bulk_cpu" else name
        p = vpack_profile(
            base, chip=chip, documents=r["docs"], eligible=r.get("allowed"), metal=r["device"] == "metal"
        )
        assert (p.codec, p.precision, p.depth, p.batch, p.nprobe) == (
            r["codec"],
            r["precision"],
            r["depth"],
            r["batch"],
            r.get("nprobe"),
        ), (name, r)
    return memory


def check_prior(tag):
    def load(folder, kind):
        data = json.loads((HERE.parent / folder / f"{tag}-{kind}.json").read_text())
        check_receipt(data["receipt"])
        return data["results"]

    metal = load("vpack_stable_topk", "standard")
    ratios = {}
    for w, used, forced in metal["dispatch"]:
        row = metal[str(w)]
        assert used and forced == (w < 16)
        assert row["arm_a_recall_at_10"] == row["arm_b_recall_at_10"] == 0.9981
        pairs = [r["a_qps"] / r["b_qps"] for r in row["pair_reps"]]
        assert len(pairs) == 5 and (w == 16 or min(pairs) > 1)
        ratios[w] = round(median(pairs), 3)
    assert set(ratios) == set(range(8, 17))
    for r in load("vpack_stable_topk", "integrated")["checks"].values():
        assert r["different_vs_scalar"] == r["repeat_drift"] == 0 and r["same_scores"]
    slices = load("vpack_r128", "slices")["slices"]
    assert sum(r["queries"] for r in slices) == 10000
    deltas = [d["hits"][1] - d["hits"][0] for row in slices for d in row["differences"]]
    assert sum(x < 0 for x in deltas) == 5 and sum(x > 0 for x in deltas) == 3
    return ratios


def main():
    runs = json.loads(gzip.decompress((HERE / "calibration.json.gz").read_bytes())).values()
    sources = set()
    for tag, chip in [("m4pro", "M4 Pro"), ("m5", "M5")]:
        memory = check_calibration(chip, runs)
        print(chip, "minimum tested GB by job", {k: min(v) for k, v in memory.items()})
        print(chip, "Metal median ratios", check_prior(tag))
        held = json.loads((HERE / f"{tag}-holdout.json").read_text())
        assert held["chip"] == chip and check_receipt(held["worker"])
        assert held["queries_sha256"] == "3c193da506b0d01a61cf68733b4048c6f1bb8d28f30b3b401764609fa76220f0"
        assert held["truth_sha256"] == "b572fd862153d322f554aef3e47268a251f40e31580b7d5880523f9b62762d62"
        assert set(held["rows"]) == {
            "general",
            "interactive",
            "local_rag",
            "high_precision",
            "offline",
            "agent_memory",
            "bulk",
        }
        control = json.loads((HERE / f"{tag}-selector.json").read_text())
        assert check_receipt(control["worker"]) and control["host"]["chip"] == "Apple " + chip
        previous = json.loads((HERE / f"{tag}-r48.json").read_text())
        assert check_receipt(previous["worker"]) and previous["queries_sha256"] == held["queries_sha256"]
        assert previous["truth_sha256"] == held["truth_sha256"]
        assert previous["rows"]["local_rag"]["1"]["missed_queries"] == 69
        assert held["rows"]["local_rag"]["1"]["missed_queries"] == 9
        results = HERE.parent / "vpack_filter_guard" / f"public-{chip.split()[0]}.json.gz"
        public = json.loads(gzip.decompress(results.read_bytes()))
        assert check_receipt(public["worker"]) and public["host"] == "Apple " + chip
        assert {(r["kind"], r["width"], r["mask"]) for r in public["rows"]} == {
            (kind, width, mask)
            for kind in ("random", "clustered")
            for width in (1, 2, 4, 8, 16)
            for mask in (True, False)
        }
        for r in public["rows"]:
            assert r["fast"] == r["full"]
            assert r["fast"]["hits"] == (1280 if r["kind"] == "random" else 1277)
            assert r["dispatch"]["pq4d_c16_topk_dense_fastscan:native"]
            assert abs(median(a / b for a, b in r["paired_ns"]) - r["median_ratio"]) < 1e-9
        sources.add(control["source_sha256"])
        assert {r["batch"] for r in control["rows"]} == {1, 2, 4, *range(7, 17)}
        assert len({(r["ids_sha256"], r["scores_sha256"]) for r in control["rows"]}) == 1
        for r in control["rows"]:
            assert r["hits"] == 9981 and r["dispatch"]["pq4d_c16_topk_dense_fastscan:native"] == 1
        for name, r in held["rows"].items():
            preset = vpack_profile(name, chip=chip)
            assert (preset.codec, preset.depth, preset.precision) == (r["codec"], r["depth"], r["precision"])
            expected = {1, 2, 4, 8, 16} if name == "general" else {1, preset.batch}
            assert {int(w) for w in r if w.isdigit()} == expected
            for width, block in r.items():
                if width.isdigit():
                    assert block["slots"] == 10000 and block["changed_order_vs_b1"] == 0
                    assert block["ids_sha256"] == r["1"]["ids_sha256"] and len(block["ids_sha256"]) == 64
                    assert block["hits"] == r["1"]["hits"] <= block["slots"]
                    assert block["recall"] == block["hits"] / block["slots"]
                    assert passes(block, 0.9951 if name == "general" else TARGETS[name][0]), name
    assert len(sources) == 1


if __name__ == "__main__":
    main()
