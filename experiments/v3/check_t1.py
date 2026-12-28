import sys,random,numpy as np
sys.path.insert(0,'/home/claude'); from simlib import *
from superopt import conditionals as C
from qiskit.circuit.library import *
def rnd(r):
    n=r.randint(2,4); reg=ClassicalRegister(3,'c'); out=ClassicalRegister(n,'o'); qc=QuantumCircuit(QuantumRegister(n),reg,out)
    def one(c,q):
        g=r.choice(['x','z','h','s','t','rz','rx','ry','y','sx','p'])
        getattr(c,g)(*( [r.uniform(-3,3)] if g in('rz','rx','ry','p') else []),q)
    for _ in range(r.randint(6,16)):
        u=r.random(); q=r.randrange(n)
        if u<.25: one(qc,q)
        elif u<.4: qc.cx(*r.sample(range(n),2))
        elif u<.6: qc.measure(q,reg[r.randrange(3)])
        elif u<.67: qc.reset(q)
        else:
            k=r.randrange(5); b=r.sample(range(3),2)
            cond=[(reg[b[0]],1),(reg[b[0]],0),(reg,r.randrange(8)),expr.bit_xor(reg[b[0]],reg[b[1]]),expr.logic_and(reg[b[0]],expr.logic_not(reg[b[1]]))][k]
            def body():
                for _ in range(r.randint(1,3)):
                    if r.random()<.35:
                        g=r.choice(['cx','cz','cp','crz','rzz']); getattr(qc,g)(*([r.uniform(-3,3)] if g in('cp','crz','rzz') else []),*r.sample(range(n),2))
                    else: one(qc,r.randrange(n))
            with qc.if_test(cond) as e: body()
            if r.random()<.2:
                with e: body()
    return qc,n,out
def fin(c,n,out,where,r):
    d=c.copy()
    for q,(a,b) in enumerate(r): 
        d.ry(a,where[q]); d.rz(b,where[q]); d.h(where[q]); d.measure(where[q],out[q])
    return run(d)
bad=0;rep=0;tot=0
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    r=random.Random(seed); qc,n,out=rnd(r); ro=[(r.uniform(0,3),r.uniform(0,3)) for _ in range(n)]
    ref=fin(qc,n,out,range(n),ro)
    outs=[('simple',C.simple(qc),list(range(n)))]
    for w in(None,1,2):
        for reuse in(False,True):
            for m in (4,1):
                c,where,k=C.replace(qc,w,reuse,m); rep+=k; outs.append((f'{w}{reuse}{m}',c,where))
    for nm,c,where in outs:
        if c.num_qubits>10: continue
        got=fin(c,n,out,where,ro); d=max(abs(ref[x]-got[x]) for x in set(ref)|set(got)); tot+=1
        if d>1e-9: bad+=1; print('BAD',seed,nm,d); 
    if bad>6: break
print('checked',tot,'bad',bad,'conditionals replaced',rep)
