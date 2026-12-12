"""Inspect ARM64 PQ4D four-query LUT6 lookup loops in the active retrieval library."""

import json
import re
import subprocess
from fast_shared.cpu_kernels import get_cpu_retrieval_lib

backend, library = get_cpu_retrieval_lib()
assert backend == "neon" and library
names = [
    line.split()[-1]
    for line in subprocess.check_output(["nm", library._name], text=True).splitlines()
    if "pq4d_blk32_4q_lut6_2u_kernel" in line and len(line.split()) == 3
]
loops = []
for name in names:
    asm = subprocess.check_output(
        [
            "objdump",
            "-d",
            "--no-show-raw-insn",
            "--disassemble-symbols=" + name,
            library._name,
        ],
        text=True,
    )
    ops = {
        int(pc, 16): op
        for pc, op in re.findall(r"^\s*([0-9a-f]+):\s+([^\n]+)", asm, re.M)
    }
    for end, op in ops.items():
        b = re.match(r"(?:b\.\w+\s+|cbn?z\s+\w+,\s*)(?:0x)?([0-9a-f]+)\b", op)
        if not b:
            continue
        start = int(b[1], 16)
        body = [v for addr, v in ops.items() if start <= addr <= end]
        if any(v.startswith("tbl") for v in body):
            loops.append(
                dict(
                    instructions=len(body),
                    stack=[v for v in body if re.search(r"\[\s*(?:sp|x29)\b", v)],
                )
            )
assert loops, names
assert all(not loop["stack"] for loop in loops), loops
print(json.dumps(loops))
