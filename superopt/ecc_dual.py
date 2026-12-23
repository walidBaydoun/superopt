import json
import numpy as np
from pathlib import Path
from functools import lru_cache
from .circuit import OP_ARGS
from .enumerate import Alphabet, COST_KEYS, circuit_cost, relabel_op
from .rules import WEIGHTS, classify
from .verifier import equivalent
from .kingston import TARGET, T_FF, T_COPY

MATCHABLE = set(OP_ARGS)
W = {k: round(WEIGHTS[k] * 10000) for k in COST_KEYS}

def median_ps(name):
    return round(float(np.median([p.duration for p in TARGET[name].values()
                 if p is not None and p.duration is not None])) * 1e12)

SX, X, CZ, RZ = (median_ps(g) for g in ("sx", "x", "cz", "rz"))
FF, COPY = round(T_FF * 1e12), round(T_COPY * 1e12)
# T and T^dagger are virtual rz(+-pi/4) on IBM hardware, like S = rz(pi/2): RZ (0 ps)
D = {"h": SX+2*RZ, "s": RZ, "t": RZ, "tdg": RZ, "x": X, "cx": CZ+2*SX+4*RZ,
     "measure": median_ps("measure"), "reset": median_ps("reset"),
     "if_x": FF+X, "if_z": FF+RZ, "copy": COPY,
     "rz": RZ, "if_rz": FF+RZ}      # rotations by any angle (angles.py)

@lru_cache(maxsize=32768)
def info(circuit):
    costs = circuit_cost(circuit)
    weight = sum(W[k]*v for k,v in zip(COST_KEYS,costs))
    time = sum(D[op[0]] for op in circuit)
    wires = frozenset((kind,arg) for op in circuit
                      for kind,arg in zip(OP_ARGS[op[0]],op[1:]))
    return costs,weight,time,wires

def rank(circuit, mode):
    _,w,t,_ = info(circuit)
    if mode=="weight": return w,t,len(circuit),circuit
    if mode=="duration": return t,w,len(circuit),circuit
    raise ValueError(mode)

def compile_ecc(groups, mode):
    alpha=Alphabet()
    table={}
    for group in groups:
        discard=group["discard"]
        members=[tuple(map(tuple,c)) for c in group["members"]]
        members=[c for c in members if all(op[0] in MATCHABLE for op in c)]
        candidates={}
        for c in members:
            wires=info(c)[3]
            r=rank(c,mode)
            if wires not in candidates or r<candidates[wires]:
                candidates[wires]=r
        ordered=sorted((r,wires) for wires,r in candidates.items())
        for lhs in members:
            if not 2<=len(lhs)<=4: continue
            lc,lw,lt,ls=info(lhs)
            if discard is not None and ("c",discard) not in ls: continue
            lhs_score=rank(lhs,mode)[0]
            for rr,rs in ordered:
                rhs=rr[-1]
                if rr[0]>=lhs_score: break
                if not rs.issubset(ls): continue
                rc,rw,rt,_=info(rhs)
                canon,d,(qp,cp)=alpha.canonical(lhs,discard)
                mapped=tuple(relabel_op(op,qp,cp) for op in rhs)
                key=(canon,d)
                candidate_rank=(*rr[:-1],mapped)
                if key not in table or candidate_rank<table[key][0]:
                    table[key]=(candidate_rank,{
                        "lhs":canon,"rhs":mapped,"discard":d,"kind":classify(rc,lc),
                        "size":len(canon),"cost_lhs":dict(zip(COST_KEYS,lc)),
                        "cost_rhs":dict(zip(COST_KEYS,rc)),
                        "weighted_lhs":lw/10000,"weighted_rhs":rw/10000,
                        "serial_ns_lhs":lt/1000,"serial_ns_rhs":rt/1000,
                        "objective":mode,"ecc_group_id":group["group_id"]})
                break
    return [row for _,row in table.values()]

def verify_rules(rules):
    for i,r in enumerate(rules,1):
        assert equivalent(r["lhs"],r["rhs"],discard=r["discard"]),r
        if i%10000==0 or i==len(rules): print(f"Verified {i:,}/{len(rules):,}",flush=True)

def main():
    folder=Path("experiments/rules/copy_aware")
    groups=json.loads((folder/"ecc_groups.json").read_text())["groups"]
    print("Kingston error weights:",WEIGHTS)
    print("Duration proxy (ns):",{k:v/1000 for k,v in D.items()})
    for mode in ("weight","duration"):
        filename="ecc_weight_rules.json" if mode=="weight" else "ecc_kingston_rules.json"
        target=folder/filename
        if target.exists():
            print("Already present; leaving existing file unchanged:",target)
            continue
        rules=compile_ecc(groups,mode)
        print(f"Generated {len(rules):,} {mode} rules",flush=True)
        verify_rules(rules)
        tmp=target.with_suffix(".tmp")
        tmp.write_text(json.dumps(rules,separators=(",",":")))
        tmp.replace(target)
        print("Saved:",target,flush=True)
if __name__=="__main__": main()
