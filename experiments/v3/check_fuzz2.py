import sys,time,random; sys.argv=['t','0','0']; sys.path.insert(0,'/home/claude')
src=open('/home/claude/t1.py').read().split('bad=0;rep')[0]; exec(src)
from superopt.search_rewrite import Alternatives
T=PackedTable.from_file(R+'/experiments/v2/rules/clifford_t_4q/ecc_kingston5_rules.json.gz',4)
def m(c):
    o,s=hw._own_passes(c); o._layout=c._layout; return o,s
t0=time.time(); k=bad=N=ski=0; w=0
while time.time()-t0<430:
    r=random.Random(5000+k); qc,n,out=rnd(r); qc.h(range(n)); qc.measure(range(n),out); ref=run(qc)
    for g in(0,4):
        o,_,_=search_times(qc,hw.TARGET,k,T,measure=m,feedforward=True,conditionals=True,gates=g)
        if len({q for i in o.data for q in i.qubits})>13: ski+=1; continue
        got=run(o); d=sum(abs(ref[x]-got[x]) for x in set(ref)|set(got))/2; N+=1; w=max(w,d)
        if d>1e-9: bad+=1; print('MISMATCH',k,g,d,flush=True)
    k+=1
print('programs',k,'outputs',N,'skipped',ski,'bad',bad,'worst',w)
