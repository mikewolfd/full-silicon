"""Collect completed jobs in run.sh order with host identities removed."""

import json
from pathlib import Path
import subprocess
import sys
import tarfile

keys = """job_id duration_sec peak_phys_footprint_mib swap_delta_mib
quiesce_mode thermal_state_start thermal_state_end valid_row61 queue workload_class exit_code""".split()
for chip, job in zip(("m5", "m4pro"), sys.argv[1:], strict=True):
    receipt = json.loads(
        subprocess.check_output([".venv/bin/fast-worker", "--json", "receipt", job])
    )
    assert receipt["exit_code"] == 0 and receipt["quiesce_mode"] == "headroom"
    archive = (
        Path.home() / ".local/state/fast-worker/artifacts" / job / "artifacts.tar.gz"
    )
    with tarfile.open(archive) as tar:
        data = json.load(tar.extractfile("result.json"))
    data["receipt"] = {key: receipt[key] for key in keys}
    data["receipt"].update(
        {
            key: receipt["extra"][key]
            for key in ("requested_cpu_cores", "end_pgrp_footprint_mib")
            if key in receipt["extra"]
        }
    )
    for name in ("sf", "le2w", "lb2"):
        info = data[name]
        for b, batch in info["batches"].items():
            assert batch["sift"]["dispatch"]["width"] == int(b)
            for stock in batch["vs"].values():
                assert stock["dispatch"]["width"] == int(b)
                assert stock["dispatch"]["calls"][
                    "pq4d_c16_maxsim_search_topk_fastscan"
                ] == int(b)
        print(chip, name, info["grid"]["sift"])
    Path(__file__).with_name(chip + "-repeat.json").write_text(
        json.dumps(data, separators=(",", ":")) + "\n"
    )
