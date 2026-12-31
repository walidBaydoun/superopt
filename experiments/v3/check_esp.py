"""Rough chance of no error: gate and readout errors of the stored calibration, and decay of each used qubit from its first gate to the end of the circuit."""
import sys,math; R='/home/claude/proto'; sys.path[:0]=[R,R+'/benchmarks']
import hardware as hw
from superopt.feedforward_time import length
T=hw.TARGET
def esp(c):
    L=0.0; us=length(c,T)[0]; first={}; el={}
    def g(name,qs):
        try: e=T[name][tuple(qs)].error
        except Exception: e=None
        return math.log(1-min(e or 0,.5))
    sched=length(c,T)[1]
    for s,x in sched:
        for q in x.qubits: first[q]=min(first.get(q,9),s); el[q]=max(el.get(q,0),s)
    for i in c.data:
        qs=[c.find_bit(q).index for q in i.qubits]
        if i.operation.name=='if_else':
            for b in i.operation.blocks:
                if b: 
                    for j in b.data: L+=0.5*g(j.operation.name,[qs[b.find_bit(q).index] for q in j.qubits])
        elif i.operation.name not in('barrier','delay','store'): L+=g(i.operation.name,qs)
    for q in first:
        p=T.qubit_properties[q]; d=max(0,el[q]-first[q]); L-=d*(1/(p.t1 or 2e-4)+1/(p.t2 or 1e-4))/3
    return math.exp(L)
