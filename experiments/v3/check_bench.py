import sys,glob,os,json,time,gzip; R='/home/claude/proto'; sys.path[:0]=[R,R+'/benchmarks',R+'/experiments/v2']
os.environ['SUPEROPT_THREADS']='1'; os.environ['RAYON_NUM_THREADS']='1'
from multiprocessing import get_context; Pool=get_context('spawn').Pool
def prep(q):
    from qiskit import transpile, ClassicalRegister
    import dynamic_test as D
    return transpile(D.finished(q),basis_gates=["h","s","sdg","x","z","t","tdg","rz","cx","measure","reset","if_else"],optimization_level=3,seed_transpiler=0)
def load(which):
    from qiskit import qpy; out={}
    for s in ('dynamic_test','conditionals_test'):
        fs=[f for f in glob.glob(f'/home/claude/in/{s}/**/pre/*.qpy',recursive=True) if '/tools/' not in f]
        for f in fs:
            with open(f,'rb') as h: out[os.path.basename(f)[:-4]]=(s,qpy.load(h)[0])
    with gzip.open(R+'/experiments/v2/results/feedforward_test_inputs.qpy.gz') as h:
        for q in qpy.load(h): out[q.name]=('new',prep(q))
    if 'fresh' in which:
        sys.path.insert(0,R+'/experiments/v3'); import fresh_circuits as F
        for k,(f,q) in F.circuits().items(): q.name=k; out[k]=('fresh',prep(q))
    return {k:v for k,v in out.items() if v[0] in which}
T=A=None
def job(a):
    global T,A
    key,s,qc,arms,seed=a
    import hardware as hw
    from qiskit import transpile
    from superopt.packed_table import PackedTable
    from superopt.time_search import search_times
    from superopt.feedforward_time import length
    from superopt.search_rewrite import Alternatives
    from superopt import angles,certify,reverify
    from qiskit import qpy
    if T is None: T=PackedTable.from_file(R+'/experiments/v2/rules/clifford_t_4q/ecc_kingston5_rules.json.gz',4); A=Alternatives('/home/claude/alts.npz')
    def m(c):
        o,x=hw._own_passes(c); o._layout=c._layout; return o,x
    r={'key':key,'set':s,'seed':seed}
    KW={'none':dict(gates=0,rules=False,parity=0),'norm21':dict(gates=0),'v21':dict(gates=4),'normC':dict(gates=0,conditionals=True),'C':dict(gates=4,conditionals=True)}
    try:
        o=m(transpile(qc,target=hw.TARGET,optimization_level=3,seed_transpiler=seed))[0]; r['o3']=length(o,hw.TARGET)[0]*1e6
        for k in arms:
            angles._PROVED.clear(); certify._PROVED.clear(); reverify._CHECKED.clear(); T.local_options.clear()
            t=time.time(); out,x,rep=search_times(qc,hw.TARGET,seed,T,A,measure=m,feedforward=True,**KW[k]); c=out.count_ops()
            r[k]=dict(us=length(out,hw.TARGET)[0]*1e6,cz=c.get('cz',0),iff=c.get('if_else',0),s=round(time.time()-t,1),best=str({a:b for a,b in (rep.get('best') or {}).items() if a in('form','version')}))
            os.makedirs('/home/claude/outs',exist_ok=True); qpy.dump(out,open(f'/home/claude/outs/{key}.{seed}.{k}.qpy','wb'))
    except Exception as e:
        import traceback; r['error']=traceback.format_exc()[-600:]
    return r
if __name__=='__main__':
    which,arms,outf=sys.argv[1].split(','),sys.argv[2].split(','),sys.argv[3]; sub=sys.argv[4] if len(sys.argv)>4 else ''
    seeds=[int(x) for x in (sys.argv[5] if len(sys.argv)>5 else '0').split(',')]
    cs=load(which); done=set()
    if os.path.exists(outf): done={(json.loads(l)['key'],json.loads(l)['seed']) for l in open(outf)}
    js=[(k,s,q,arms,sd) for sd in seeds for k,(s,q) in sorted(cs.items()) if (k,sd) not in done and all(x in k for x in [sub])]
    js.sort(key=lambda j:len(j[2].data)); print(len(js),flush=True)
    with Pool(2) as p, open(outf,'a') as fh:
        for r in p.imap_unordered(job,js): fh.write(json.dumps(r)+'\n'); fh.flush()
