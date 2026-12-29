"""Independent fuzz: own branch simulator, no repo simulation code. Compares output distribution of input and compiled circuit from |0>,
and the post-measurement state weight via final measurement of all qubits."""
import sys,time,numpy as np,collections
R='/home/claude/repo'; sys.path[:0]=[R,R+'/benchmarks']
from qiskit import QuantumCircuit,QuantumRegister,ClassicalRegister,transpile
from qiskit.circuit.classical import expr
from qiskit.circuit import Clbit
import hardware as hw
from superopt.packed_table import PackedTable
from superopt.time_search import search_times
from pathlib import Path
def ev(e,bits):
    if isinstance(e,expr.Var):
        v=e.var
        return bits[v] if isinstance(v,Clbit) else sum(bits[b]<<i for i,b in enumerate(v))
    if isinstance(e,expr.Value): return int(e.value)
    if isinstance(e,expr.Cast): return ev(e.operand,bits)
    if isinstance(e,expr.Unary):
        x=ev(e.operand,bits); n=e.op.name
        if n=='LOGIC_NOT': return int(not x)
        if n=='BIT_NOT':
            w=getattr(e.type,'width',1); return (~x)&((1<<w)-1)
    if isinstance(e,expr.Binary):
        a,b=ev(e.left,bits),ev(e.right,bits)
        return int({'BIT_XOR':lambda:a^b,'BIT_AND':lambda:a&b,'BIT_OR':lambda:a|b,'EQUAL':lambda:a==b,'NOT_EQUAL':lambda:a!=b,'LOGIC_AND':lambda:bool(a and b),'LOGIC_OR':lambda:bool(a or b)}[e.op.name]())
    raise ValueError(repr(e))
def cond(c,bits):
    if isinstance(c,tuple):
        t,v=c; return (bits[t] if isinstance(t,Clbit) else sum(bits[b]<<i for i,b in enumerate(t)))==v
    return bool(ev(c,bits))
def apply(psi,U,qs,n):
    k=len(qs); ax=[n-1-q for q in reversed(qs)]
    t=np.tensordot(U.reshape((2,)*2*k),psi,axes=(range(k,2*k),ax))
    return np.moveaxis(t,range(k),ax)
def run(qc):
    # used qubits only
    used=sorted({qc.find_bit(q).index for i in qc.data if i.operation.name not in('barrier','delay') for q in i.qubits}); m={q:i for i,q in enumerate(used)}; n=max(len(used),1)
    psi=np.zeros((2,)*n,complex); psi[(0,)*n]=1
    br=[(dict.fromkeys(qc.clbits,0),psi)]
    def go(br,data,qm,cm):
        for inst in data:
            op=inst.operation; nm=op.name; qs=[qm[q] for q in inst.qubits]; cs=[cm(c) for c in inst.clbits]
            if nm in('barrier','delay'): continue
            if nm in('measure','reset'):
                out=[]
                for bits,p in br:
                    a=n-1-qs[0]
                    for v in(0,1):
                        q=np.take(p,[v],axis=a)
                        if np.vdot(q,q).real<1e-14: continue
                        z=np.zeros_like(p); sl=[slice(None)]*n; sl[a]=slice(v,v+1) if nm=='measure' else slice(0,1); z[tuple(sl)]=q
                        nb=dict(bits)
                        if nm=='measure': nb[cs[0]]=v
                        out.append((nb,z))
                br=out
            elif nm=='store':
                br=[({**b,op.lvalue.var:ev(op.rvalue,b)},p) for b,p in br]
            elif nm=='if_else':
                out=[]
                for b,p in br:
                    i=0 if cond(op.condition,b) else 1
                    if i<len(op.blocks) and op.blocks[i] is not None:
                        bl=op.blocks[i]; q2={x:qs[j] for j,x in enumerate(bl.qubits)}; c2={x:cs[j] for j,x in enumerate(bl.clbits)}
                        out+=go([(b,p)],bl.data,q2,lambda c,c2=c2:c2.get(c,c))
                    else: out.append((b,p))
                br=out
            else:
                U=op.to_matrix(); br=[(b,apply(p,U,qs,n)) for b,p in br]
        return br
    res=collections.Counter()
    for b,p in go(br,qc.data,{q:m.get(qc.find_bit(q).index) for q in qc.qubits},lambda c:c):
        res[tuple(b[c] for c in qc.clbits)]+=np.vdot(p,p).real
    return res
def rand(rng):
    n=int(rng.integers(2,6)); L=int(rng.integers(8,28)); qc=QuantumCircuit(n,n+2)
    for _ in range(L):
        u=rng.random(); q=int(rng.integers(n)); c=int(rng.integers(2))
        if u<.42:
            g=rng.choice(['h','s','t','tdg','x','rz']); (qc.rz(float(rng.uniform(0,6)),q) if g=='rz' else getattr(qc,g)(q))
        elif u<.72: a,b=rng.choice(n,2,replace=False); qc.cx(int(a),int(b))
        elif u<.84: qc.measure(q,n+c)
        elif u<.89: qc.reset(q)
        else:
            with qc.if_test((qc.clbits[n+c],1)):
                getattr(qc,rng.choice(['x','z']))(q)
    for q in range(n):
        if rng.random()<.5: qc.h(q)
    qc.measure(range(n),range(n)); return qc
table=PackedTable.from_file(R+'/experiments/v2/rules/clifford_t_4q/ecc_kingston5_rules.json.gz',4)
def measure(c):
    o,s=hw._own_passes(c); o._layout=c._layout; return o,s
rng=np.random.default_rng(20261228); worst=0; N=int(sys.argv[1]); t0=time.time(); cuts=[];bad=0;skip=0
for k in range(N):
    qc=rand(rng); ref=run(qc)
    o3=measure(transpile(qc,target=hw.TARGET,optimization_level=3,seed_transpiler=k))
    for g in(0,3):
        out,s,_=search_times(qc,hw.TARGET,k,table,measure=measure,gates=g)
        u=len({q for i in out.data for q in i.qubits})
        if u>12: skip+=1; continue
        got=run(out); d=sum(abs(ref[x]-got[x]) for x in set(ref)|set(got))/2; worst=max(worst,d)
        if d>1e-9: bad+=1; print('MISMATCH',k,g,d)
        cuts.append(1-s/o3[1])
        illegal=[i.operation.name for i in out.data if len(i.qubits)==2 and i.operation.name=='cz' and tuple(out.find_bit(q).index for q in i.qubits) not in hw.TARGET['cz'] and tuple(out.find_bit(q).index for q in i.qubits)[::-1] not in hw.TARGET['cz']]
        if illegal: print('ILLEGAL',k,g)
    if time.time()-t0>float(sys.argv[2]): break
print('circuits',k+1,'outputs',len(cuts),'skipped',skip,'bad',bad,'worst',worst,'mean cut',np.mean(cuts),'min cut',min(cuts))
