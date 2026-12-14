"""Check native Linux SSE4.2 and AVX2 PQ4D hot loops for direct stack accesses."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def inspect_loop(binary, name, opcode_prefix="vpshufb", *, whole_function=False):
    symbols = subprocess.check_output(["nm", str(binary)], text=True).splitlines()
    functions = [
        fields[2]
        for line in symbols
        if len(fields := line.split()) == 3
        and fields[1] in ("T", "t")
        and name in fields[2]
    ]
    loops = []
    for function in functions:
        assembly = subprocess.check_output(
            [
                "objdump",
                "-d",
                "--no-show-raw-insn",
                "-M",
                "intel",
                f"--disassemble={function}",
                str(binary),
            ],
            text=True,
        )
        instructions = {
            int(address, 16): operation.strip()
            for address, operation in re.findall(
                r"^\s*([0-9a-f]+):\s+([^\n]+)$", assembly, re.MULTILINE
            )
        }
        registers = ["rsp"]
        if any(re.match(r"mov\s+rbp,\s*rsp\b", op) for op in instructions.values()):
            registers.append("rbp")
        stack = re.compile(r"\[\s*(?:" + "|".join(registers) + r")\s*[+\]\-]")
        if whole_function:
            body = list(instructions.values())
            if any(op.startswith(opcode_prefix) for op in body):
                loops.append(
                    {
                        "symbol": function,
                        "offset": 0,
                        "instructions": len(body),
                        "stack_accesses": [op for op in body if stack.search(op)],
                    }
                )
            continue
        for end, branch in instructions.items():
            jump = re.match(r"j(?!mp\b)\w+\s+([0-9a-f]+)\s", branch)
            if jump is None:
                continue
            start = int(jump[1], 16)
            body = [
                op for address, op in instructions.items() if start <= address <= end
            ]
            if any(op.startswith(opcode_prefix) for op in body):
                loops.append(
                    {
                        "symbol": function,
                        "offset": start - min(instructions),
                        "instructions": len(body),
                        "stack_accesses": [op for op in body if stack.search(op)],
                    }
                )
    if not loops:
        raise RuntimeError(f"Could not locate a {name!r} loop containing {opcode_prefix!r}")
    return loops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("avx2", "sse42"), default="avx2")
    parser.add_argument("--symbol", default="pq4d_blk32_4q_lut6_2u_kernel")
    parser.add_argument(
        "--library", type=Path, help="Inspect an already-built ELF library"
    )
    parser.add_argument(
        "--include-selection", action="store_true", help="Also check the entire AVX2/FMA sparse scorer, including the heap update"
    )
    args = parser.parse_args()
    if args.include_selection and args.backend != "avx2":
        parser.error("--include-selection requires the AVX2/FMA scorer")
    binary = args.library
    if binary is None:
        from fast_search.backends.cpu import get_cpu_retrieval_lib

        active, library = get_cpu_retrieval_lib(args.backend)
        if active != args.backend or library is None:
            raise RuntimeError(f"{args.backend} library unavailable, resolved to {active!r}")
        binary = Path(library._name)
    shuffle = "pshufb" if args.backend == "sse42" else "vpshufb"
    loops = inspect_loop(binary, args.symbol, shuffle)
    if args.include_selection:
        loops.extend(inspect_loop(binary, "pq4d_push_possible_lanes", "vfmadd", whole_function=True))
    print(
        json.dumps(
            {
                "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "loops": loops,
            },
            indent=2,
        )
    )
    return int(any(loop["stack_accesses"] for loop in loops))


if __name__ == "__main__":
    raise SystemExit(main())
