"""Extract only non-identifying worker fields. Run from the repository root."""

import json
from pathlib import Path
import subprocess
import sys
import tarfile
import gzip


def collect(job):
    path = Path.home() / ".local/state/fast-worker/artifacts" / job / "artifacts.tar.gz"
    receipt = json.loads(subprocess.check_output([".venv/bin/fast-worker", "--json", "receipt", job]))
    if not receipt or receipt.get("exit_code") != 0 or not path.exists():
        print("Unavailable", job)
        return
    with tarfile.open(path) as stream:
        result = json.load(stream.extractfile("guard.json"))
    assert result["job"] == job
    result["worker"] = {
        k: receipt[k]
        for k in (
            "duration_sec",
            "job_id",
            "peak_phys_footprint_mib",
            "thermal_state_start",
            "thermal_state_end",
            "quiesce_mode",
            "swap_delta_mib",
            "exit_code",
        )
    }
    result["worker"]["cores"] = receipt["extra"]["requested_cpu_cores"]
    assert result["worker"]["cores"] == 4 and result["worker"]["quiesce_mode"] == "headroom"
    target = Path(__file__).parent / (result.get("arm", "paired") + "-" + result["host"].split()[1])
    payload = json.dumps(result, allow_nan=False).encode()
    if "rows" in result:
        target.with_suffix(".json.gz").write_bytes(gzip.compress(payload, mtime=0))
    else:
        target.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(target.name, result["end_state"], result["worker"])


if __name__ == "__main__":
    for job in sys.argv[1:]:
        collect(job)
