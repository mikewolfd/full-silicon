"""Inspect the emitted grouped9 unpack-and-scale loop on ARM64 or Linux AVX2."""

import json
import re
import subprocess
from fast_shared import _vpack_grouped9 as g9


def audit():
    isa = g9.ck.detect_cpu_isa()
    assert g9._row_decoder() is not None, "Native grouped9 decoder unavailable"
    apple = isa["system"] == "Darwin"
    mode = "neon" if isa["machine"] in ("arm64", "aarch64") else "avx2"
    lib = g9._row_decoder_library()
    symbol = "grouped9_decode_fp16"
    flags = [f"--disassemble-symbols=_{symbol}"] if apple else [f"--disassemble={symbol}"]
    if mode == "avx2" and not apple:
        flags += ["-M", "intel"]
    asm = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", *flags, lib._name], text=True)
    ops = {int(pc, 16): op for pc, op in re.findall(r"^\s*([0-9a-f]+):\s+([^\n]+)", asm, re.M)}
    loops = []
    for pc, op in ops.items():
        branch = re.match(r"(?:b\.\w+|j\w+)\s+(?:0x)?([a-f0-9]+)\b", op)
        if branch and int(branch[1], 16) < pc:
            body = [ins for addr, ins in ops.items() if int(branch[1], 16) <= addr <= pc]
            if any(ins.startswith(("fmul", "vmulps")) for ins in body):
                loops.append(body)
    assert loops, asm
    body = min(loops, key=len)
    stack = r"\[\s*(?:sp|x29|rsp|rbp)\b"
    accesses = [op for op in body if re.search(stack, op)]
    assert not accesses, accesses
    return dict(backend=mode, stack_accesses=len(accesses), loop=body)


if __name__ == "__main__":
    print(json.dumps(audit()))
