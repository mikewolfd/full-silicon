"""Export localized evidence from paired build and serve jobs. No host identifiers."""

import json
from pathlib import Path
import subprocess
import sys
import tarfile

HERE = Path(__file__).parent
FIELDS = (
    "job_id",
    "queue",
    "workload_class",
    "state",
    "duration_sec",
    "thermal_state_start",
    "thermal_state_end",
    "quiesce_mode",
    "peak_phys_footprint_mib",
    "swap_delta_mib",
    "quiescence_contenders_start",
    "free_uma_start_gb",
    "free_uma_end_gb",
    "valid_row61",
)
FLOORS = {24: 0.95, 28: 0.95, 80: 0.99, 96: 0.9951}


def load(job):
    raw = json.loads(subprocess.check_output([".venv/bin/fast-worker", "--json", "receipt", job]))
    receipt = {k: raw[k] for k in FIELDS}
    for k in ("requested_cpu_cores", "end_pgrp_footprint_mib", "quiesce_degraded"):
        receipt[k] = raw["extra"].get(k)
    assert receipt["state"] == "succeeded" and receipt["quiesce_mode"] == "headroom"
    assert receipt["requested_cpu_cores"] == 4 and not receipt["quiesce_degraded"]
    archive = Path.home() / ".local/state/fast-worker/artifacts" / job / "artifacts.tar.gz"
    with tarfile.open(archive) as bundle:
        data = json.load(bundle.extractfile("result.json"))
    if "document" in data:
        return receipt, data
    # Include mapped files as resident for the conservative hardware estimate.
    peak = max(
        (data["peak_rss_bytes"] if "rows" in data else max(r["persist_peak_rss_bytes"] for r in data.values())),
        receipt["peak_phys_footprint_mib"] * 2**20,
    )
    receipt["fits_gb"] = [gb for gb in (8, 16, 24, 36, 48) if peak <= gb * 1e9 * 0.78]
    return receipt, data


def transparent(parity):
    return (
        not parity["changed_queries"]
        and parity["max_abs"] <= 1e-5
        and not any(parity["changed_cutoffs"].values())
        and not parity["any_cutoff_witnesses"]
    )


def evaluate(report, receipts):
    assert {(r["nprobe"], r["width"]) for r in report["rows"]} == {(p, b) for p in FLOORS for b in (1, 4, 16)}
    assert len(report["rows"]) == 12 and report["backend"].startswith("neon")
    chip_gb = 24 if report["chip"] == "M5" else 48
    memory = all(chip_gb in r["fits_gb"] and r["swap_delta_mib"] <= 0 for r in receipts)
    for row in report["rows"]:
        p = row["nprobe"]
        floor = FLOORS[p]
        assert row["trace"]["old"]["blocks"] == row["trace"]["native"]["blocks"]
        assert all(v["active"] == row["width"] for v in row["trace"].values())
        assert all(len(v["round_qps"]) == 6 and v["calls"] * row["width"] == 384 for v in row["pairs"].values())
        phases = [row["calibration"], row["held"]]
        accurate = {
            name: all(x["arms"][name]["recall"] >= floor for x in phases)
            for name in ("old", "native", "fp16", "grouped9")
        }
        gates = {name: v["median_x"] >= 1.05 and v["p95_ratio"] <= 1.05 for name, v in row["pairs"].items()}
        parity = all(transparent(x["parity"]) for x in phases + report["ties"]["rows"])
        row["gate"] = dict(floor=floor, accuracy=accurate, timing=gates, transparent=parity, memory=memory)
        print(
            report["chip"],
            p,
            row["width"],
            row["held"]["arms"]["native"]["hits"],
            [(round(v["median_x"], 2), round(v["p95_ratio"], 2)) for v in row["pairs"].values()],
        )
    return report


if __name__ == "__main__":
    if len(sys.argv) == 2:
        receipt, witness = load(sys.argv[1])
        assert witness["old"] > witness["native"]
        (HERE / "cutoff.json").write_text(json.dumps(dict(job=receipt, witness=witness), indent=2) + "\n")
        sys.exit(0)
    build_id, serve_id = sys.argv[1:]
    b, build = load(build_id)
    s, serving = load(serve_id)
    chip = serving["chip"]
    assert all(item["chip"] == chip for item in build.values())
    assert build["fp16"]["codes_sha256"] == build["grouped9"]["codes_sha256"]
    data = dict(build_job=b, serve_job=s, build=build, serving=evaluate(serving, [b, s]))
    (HERE / (chip.replace(" ", "") + ".json")).write_text(json.dumps(data, separators=(",", ":")) + "\n")
