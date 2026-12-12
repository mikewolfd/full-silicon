"""Single-vector grouped9 only. Fixed R128 from the exploratory profile; R256 check."""
from guard import (clock,counts,digest,fixture,index,lookup,memory,np,peers,save,unit,vp,ck,ri,widths)
import hashlib
from pathlib import Path

def truth_for(docs,q,allowed):
    d=unit(docs[allowed])
    return allowed[np.argsort(-(unit(q)@d.T),axis=1,kind="stable")[:,:10]]

def check(results,truth,mask):
    ids,sc=results
    k=truth.shape[1]
    assert ids.shape==sc.shape==(len(truth),10)
    assert np.all(ids[:,k:]==-1)
    active=ids[:,:k]
    assert np.all((active>=0)&(active<len(mask))) and mask[active].all()
    assert np.all(np.isfinite(sc[:,:k])) and np.all(np.diff(sc[:,:k],axis=1)<=0)
    if k:
        assert np.all(np.diff(np.sort(active,axis=1),axis=1)>0)
    return np.array([len(set(row)&set(gt)) for row,gt in zip(active,truth,strict=True)])

def compare(candidate,base,hits,other):
    ids,scores=candidate
    other_ids,other_scores=base
    changed=np.flatnonzero((ids!=other_ids).any(axis=1))
    thresholds=(0.,.2,.4,.55,.65,.75,.8,.95)
    threshold_changed=sum(int(np.sum((scores>=t)!=(other_scores>=t))) for t in thresholds)
    return dict(changed_order=changed.tolist(),lost_recall=np.flatnonzero(hits<other).tolist(),
                changed_decisions=threshold_changed,exact_scores=bool(np.array_equal(scores,other_scores)),
                first_change=None if not len(changed) else [x[changed[0]].tolist() for x in (ids,other_ids)])

def execute(idx,x,kw,depth,arm,batch):
    chunks=[]
    for offset in range(0,len(x),batch):
        if not offset:
            with peers._trace_vpack_filtered_kernels(vp,ck,ri) as routes:
                chunks.append(lookup(idx,x[:batch],kw,depth,arm))
        else:
            chunks.append(lookup(idx,x[offset:offset+batch],kw,depth,arm))
    return tuple(np.concatenate(items) for items in zip(*chunks,strict=True)),routes

def timed(idx,x,kw,base_depth,base_answers,cand_answers,b):
    wall={'A':[],'B':[]}
    ratios=[]
    # Six complete balanced rounds. Both arms already exercised in untimed dispatch checks.
    for iteration in range(6):
        start=(iteration*b)%len(x)
        stop=start+b
        block=x[start:stop]
        stamps={}
        for arm in ('ABBA' if iteration%2==0 else 'BAAB'):
            dep,kind,ref=(base_depth,'stock',base_answers) if arm=='A' else (128,'native',cand_answers)
            t=clock()
            ans=lookup(idx,block,kw,dep,kind)
            us=(clock()-t)/1e3
            assert all(np.array_equal(actual,expected[start:stop]) for actual,expected in zip(ans,ref,strict=True))
            wall[arm].append(us)
            stamps.setdefault(arm,[]).append(us)
        ratios.append(sum(stamps['A'])/sum(stamps['B']))
    stats={arm:[float(np.median(values)),float(np.percentile(values,95))] for arm,values in wall.items()}
    return dict(raw_us=wall,median_p95_us=stats,median_ratio=float(np.median(ratios)),
                throughput_ratio=stats['A'][0]/stats['B'][0],tail_ratio=stats['B'][1]/stats['A'][1])

def test(idx,docs,q,allowed,scenario,results):
    n=len(allowed)
    allowed=np.sort(allowed).astype('int32')
    mask=np.zeros(len(docs),bool)
    mask[allowed]=True
    truth=truth_for(docs,q,allowed) if n else np.empty((len(q),0),int)
    for b in widths:
        for how,kw in [('mask',dict(allow_mask=mask)),('ids',dict(allow_ids=allowed[::-1]))]:
            row=dict(n=n,scenario=scenario,b=b,how=how,samples=len(q),allowed=digest(allowed),queries=digest(q))
            results.append(row)
            variants=[('same',128),('native',128)]
            if n>128 and n<=25000:
                variants.extend([('full',n),('wide',256)])
            answers={}
            hitsets={}
            for tag,depth in variants:
                ans,routes=execute(idx,q,kw,depth,'native' if tag in ('native','wide') else 'stock',b)
                hits=check(ans,truth,mask)
                answers[tag]=ans
                hitsets[tag]=hits
                row[tag]=dict(routes=routes,misses=(truth.shape[1]-hits).tolist(),hits=int(sum(hits)),slots=truth.size,ids=digest(ans[0]))
                if tag!='same':
                    row[tag].update(compare(ans,answers['same'],hits,hitsets['same']))
                if tag=='wide':
                    for candidate in ('native','wide'):
                        row[candidate]['vs_full']=compare(answers[candidate],answers['full'],hitsets[candidate],hitsets['full'])
            if n==10000 and scenario in ('random','clustered') and row['native']['hits']>=.99*truth.size:
                # Paired performance checks of the preregistered target, even if transparency fails.
                for base in ('same','full'):
                    row['vs_'+base]=timed(idx,q,kw,n if base=='full' else 128,answers[base],answers['native'],b)
    print('checked',scenario,n,memory(),flush=True)

def run():
    docs,q=fixture()
    idx=index(docs)
    rows=[]
    assert ck.get_cpu_retrieval_lib()[1] is not None
    # Degenerate cases, empty query batches and short filters.
    for n in (0,3):
        test(idx,docs,q[16:32],np.arange(n),'edge',rows)
    fallback=[]
    for b in widths:
        with peers._trace_vpack_filtered_kernels(vp,ck,ri) as routes:
            got=lookup(idx,q[16:16+b],dict(allow_ids=np.arange(2048)),128,'native','numpy')
            assert got[0].shape==(b,10)
        assert 'sparse_subset_cpu' in routes
        fallback.append(routes)
    assert lookup(idx,q[:0],dict(allow_ids=np.arange(2048)),128,'native')[0].shape==(0,10)
    # Hold out the first 32 rows for cold and edge checks. The original 128 are excluded upstream.
    for scenario,sel,queries in [('random',np.random.default_rng(1809).permutation(len(docs)),q[32:96]),
                                  ('clustered',np.argsort(-(docs@unit(q[96]).astype(np.float32))),q[96:160])]:
        for n in (10000,)+tuple(i for i in counts if i!=10000):
            test(idx,docs,queries if n==10000 else queries[:16],sel[:n],scenario,rows)
    del idx
    # True cutoff ties: 321 identical nearest documents, noncontiguous IDs.
    ties=np.array(docs,copy=True)
    eligible=np.sort(np.random.default_rng(600).choice(len(docs),10000,replace=False))
    ties[eligible[::31][:321]]=docs[0]
    tied=index(ties)
    test(tied,ties,np.tile(docs[0],(16,1)),eligible,'ties',rows)
    save(dict(rows=rows,fallback=fallback,run_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
if __name__=='__main__':run()
