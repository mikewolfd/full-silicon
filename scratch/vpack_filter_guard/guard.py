"""fs-jray scratch-only counterfactual on 7f8ee51d. No changes to installed code."""
import os,inspect,textwrap,json,hashlib,time,sys
from pathlib import Path
import numpy as np
from bench_vpack_profiles import cohere,ROOT,unit
from bench_vpack_peers import vp as peers
from fast_shared import vpack_compressed as vp, cpu_kernels as ck, retrieval_index as ri
from fast_worker.placement import read_darwin_pid_rusage

Klass=vp.CompressedVPackIndex
orig=Klass._search_dense_filtered
line='if mx is None and (n_allowed * 4 <= n_vecs or n_allowed <= 2048):'
src=textwrap.dedent(inspect.getsource(orig))
assert src.count(line)==1
replacement='if mx is None and (n_allowed * 4 <= n_vecs or n_allowed <= 2048) and not (self.codec=="pq4d_c16" and self.rerank_grouped9 is not None and n_allowed>128 and cpu_backend!="numpy" and _cpu_kernels.get_cpu_retrieval_lib(cpu_backend=cpu_backend)[1] is not None):'
alt={}
exec('from __future__ import annotations\n'+src.replace(line,replacement),vars(vp),alt)
masked=alt[orig.__name__]
clock=time.perf_counter_ns
widths=(1,2,4,8,16)
counts=(128,2048,4096,10000,24999,25000,25001,50000)

def memory():
 x=read_darwin_pid_rusage(os.getpid())
 return {'end':x['phys_footprint_bytes'],'peak':x['lifetime_max_phys_footprint_bytes']}

def fixture():
 docs,q,_=cohere(ROOT)
 exposed=np.random.default_rng(56).choice(len(q),128,replace=False)
 perm=np.random.default_rng(2077).permutation(np.setdiff1d(np.arange(len(q)),exposed))
 return docs,q[perm]

def index(docs):
 return Klass.build(docs,codec='pq4d_c16',rerank_precision='grouped9',use_metal=False)

def lookup(idx,q,kw,r,variant,backend='auto'):
 Klass._search_dense_filtered=masked if variant=='native' else orig
 return idx.search_dense(q,k=10,rerank_top_r=r,use_metal=False,max_threads=4,cpu_backend=backend,**kw)

def digest(x): return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()

def save(data):
 data.update(job=os.environ.get('FAST_WORKER_JOB_ID'),host=peers.detect_host_metadata()['chip'],
             backend=ck.get_cpu_retrieval_lib()[0],end_state=memory(),
             script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 Path('guard.json').write_text(json.dumps(data,allow_nan=False)+'\n')

def measure_memory(arm):
 docs,q=fixture()
 idx=index(docs)
 mask=np.zeros(len(docs),bool)
 mask[np.random.default_rng(77).choice(len(docs),10000,replace=False)]=True
 record=dict(arm=arm,build=memory(),resident=[],cold=[],queries=digest(q[0:16]))
 r=10000 if arm=='full' else 128
 for width in widths:
  start=clock()
  got=lookup(idx,q[:width],dict(allow_mask=mask),r,arm)
  record['cold'].append([width,(clock()-start)*1e-6,digest(got[0])])
  for i in range(4):
   lookup(idx,q[:width],dict(allow_mask=mask),r,arm)
  record['resident'].append(memory())
 record['cache_bytes']=0 if idx._pq4d_fastscan_blocks is None else int(idx._pq4d_fastscan_blocks.nbytes)
 save(record)
 print(record,flush=True)

if __name__=='__main__':measure_memory(sys.argv[1])
