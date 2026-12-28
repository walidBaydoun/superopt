import json,sys,collections,numpy as np,glob,os; sys.path.insert(0,'/home/claude')
from esp import esp; from qiskit import qpy
rs=[json.loads(l) for l in open('/home/claude/fresh.jsonl')]; print([r['key'] for r in rs if 'error' in r]); rs=[r for r in rs if 'error' not in r]
A=['none','norm21','v21','normC','C']; d=collections.defaultdict(list)
for r in rs: d[r['key']].append([r['o3']]+[r[a]['us'] for a in A]+[r['v21']['cz'],r['C']['cz'],r['v21']['iff'],r['C']['iff'],r['normC']['iff'],r['v21']['s'],r['C']['s']]+[esp(qpy.load(open(f"/home/claude/outs/{r['key']}.{r['seed']}.{a}.qpy",'rb'))[0]) for a in('v21','C')])
K=list(d); M=np.array([np.mean(d[k],0) for k in K]); fam=np.array([k if k.startswith('random') else k.rsplit('_',1)[0] for k in K])
for k,m in zip(K,M): print(f'{k:26}',*(f'{x:6.2f}' for x in m[:6]),'| cz',m[6],m[7],'if',m[8],m[9],'| s',m[11].round(1),m[12].round(1),'| esp',m[13].round(3),m[14].round(3))
def rep(ix,name):
    m=M[ix]; c=100*(1-m[:,1:6]/m[:,:1]); f=fam[ix]; x=np.log(m[:,5]/m[:,3]); u=sorted(set(f)); rng=np.random.default_rng(0)
    g=[x[f==a] for a in u]; bs=[np.exp(np.concatenate([g[i] for i in rng.integers(len(g),size=len(g))]).mean()) for _ in range(20000)]
    print(f'== {name} n={len(m)} families={len(u)} cut% none/rules21/full21/rulesNEW/fullNEW',c.mean(0).round(1),'medians',np.median(c,0).round(1))
    a,b,_,e,_=c.mean(0); print('  rules add: old',round(b-a,1),'new',round(e-a,1),'factor',round((e-a)/(b-a),2))
    print('  fullNEW/full21',np.exp(x.mean()).round(3),np.percentile(bs,[2.5,97.5]).round(3),'shorter',(x<-.0005).sum(),'longer',(x>.0005).sum(),'cz',m[:,6].mean().round(1),m[:,7].mean().round(1),'if',m[:,8].mean().round(1),m[:,9].mean().round(1),'esp up on',(m[:,14]>m[:,13]*1.001).sum(),'down',(m[:,14]<m[:,13]*.999).sum(),'geo',np.exp(np.log(m[:,14]/m[:,13]).mean()).round(3),'sec',m[:,11:13].mean(0).round(1))
r=np.array([k.startswith('random') for k in K]); rep(np.ones(len(K),bool),'all'); rep(r,'random'); rep(~r,'constructions')
