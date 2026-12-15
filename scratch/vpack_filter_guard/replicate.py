"""Disjoint follow-up for R256 at 10K. Reuse the frozen R128 protocol."""
from pathlib import Path
source=Path(__file__).with_name("run_probe.py").read_text()
for old,new in [
    ("128,'native',cand_answers","256,'native',cand_answers"),
    ("[('same',128),('native',128)]","[('same',256),('native',256)]"),
    ("('wide',256)","('wide',512)"),
    ("n if base=='full' else 128","n if base=='full' else 256"),
    ("np.random.default_rng(1809)","np.random.default_rng(5099)"),
    ("q[32:96]","q[160:288]"),
    ("unit(q[96])","unit(q[288])"),
    ("q[96:160]","q[288:416]"),
    ("(10000,)+tuple(i for i in counts if i!=10000)","(10000,)"),
    ("np.random.default_rng(600)","np.random.default_rng(5410)"),
    ("dict(rows=rows,fallback=fallback","dict(arm='replicated',rows=rows,fallback=fallback"),
]:
    assert source.count(old)==1
    source=source.replace(old,new)
exec(compile(source,"R256-diagnostic","exec"))
