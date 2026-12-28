import sys,glob,os; sys.path.insert(0,'/home/claude'); 
import bench; from multiprocessing import get_context
def chk(a):
    from simlib import run
    from qiskit import qpy
    k,qc,arm,d,seed=a
    f=f'{d}/{k}.{seed}.{arm}.qpy'
    if not os.path.exists(f): return None
    out=qpy.load(open(f,'rb'))[0]
    n=len({q for i in out.data for q in i.qubits if i.operation.name not in('barrier','delay')}); br=out.count_ops().get('measure',0)+out.count_ops().get('reset',0)
    n0=qc.num_qubits; b0=qc.count_ops().get('measure',0)+qc.count_ops().get('reset',0)
    if n>13 or n0>13 or max(n+min(br,16),n0+min(b0,16))>24: return (k,arm,'skip')
    x,y=run(qc),run(out); 
    # compare on bits of the input, by position
    d=sum(abs(x[t]-y[t]) for t in set(x)|set(y))/2
    return (k,arm,d)
if __name__=='__main__':
    which,arms,d=sys.argv[1].split(','),sys.argv[2].split(','),sys.argv[3]; seeds=[int(x) for x in (sys.argv[4] if len(sys.argv)>4 else '0').split(',')]
    cs=bench.load(which); js=[(k,q,a,d,s) for s in seeds for k,(_,q) in cs.items() for a in arms]
    with get_context('spawn').Pool(2) as p: r=[x for x in p.imap_unordered(chk,js) if x]
    ok=[x for x in r if x[2]!='skip']; print('simulated',len(ok),'skipped',len(r)-len(ok),'max distance',max(x[2] for x in ok)); print([x for x in ok if x[2]>1e-9])
