"""Independent first-use and process-peak check for R256."""
from pathlib import Path
source=Path(__file__).with_name('guard.py').read_text()
old="r=10000 if arm=='full' else 128"
assert source.count(old)==1
source=source.replace(old,"r=256").replace("arm=arm,build=memory()","arm='mem256',build=memory()")
exec(compile(source,"R256-memory","exec"))
