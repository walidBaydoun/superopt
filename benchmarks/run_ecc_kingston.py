import sys,csv,json,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE))
sys.path.insert(1,str(ROOT))
from qiskit import transpile
from qiskit.transpiler import PassManager
from benchmarks import teleport_chain, iterative_phase_estimation, dynamic_ghz, repetition_memory, random_dynamic
from hardware import to_device,duration,counts_of,compact
from program_sim_lowmem import output_distribution
from superopt.rewrite_pass import DynamicRulesPass
from superopt.reverify import check_windows
from superopt.ecc_dual import info
from superopt.rules import WEIGHTS
OUT=ROOT/"experiments/checkpoints/kingston_dual"
RULES=ROOT/"experiments/rules/copy_aware"
CLIFFORD_T=["h","s","sdg","x","z","t","tdg","rz","cx","measure","reset","if_else"]

def suite_extended():
    out=[]
    for h in range(1,5):
        out.append((f"teleport_chain_{h}",teleport_chain(h,reuse=True)))
        out.append((f"teleport_chain_{h}_no_reset",teleport_chain(h,reuse=False)))
    for b in (3,4,5):
        for p in (1,2,2**(b-1)):
            out.append((f"iterative_qpe_{b}_phase_{p}",iterative_phase_estimation(b,p)))
        out.append((f"iterative_qpe_{b}",iterative_phase_estimation(b)))
    for n in range(3,7): out.append((f"dynamic_ghz_{n}",dynamic_ghz(n)))
    for r in range(1,7): out.append((f"repetition_{r}rounds",repetition_memory(r)))
    for n in range(4,9):
        for d in (24,48):
            for s in range(100,107):
                out.append((f"random_n{n}_d{d}_s{s}",random_dynamic(n,d,s,m=2)))
    assert len(out)==100
    return out

def weighted_physical_cost(c):
    return (WEIGHTS["cx"]*c["cz"]+WEIGHTS["meas"]*c["meas"]+
            WEIGHTS["reset"]*c["reset"]+WEIGHTS["cond"]*c["if_blocks"]+
            WEIGHTS["oneq"]*c["sx/x"]+WEIGHTS["copy"]*c["copy"])

def verify_output(mapped,ideal,m):
    small,_=compact(mapped)
    if small.num_qubits>18: raise MemoryError(f"Too many active physical qubits: {small.num_qubits}")
    return bool(np.allclose(output_distribution(small,small.num_qubits,m),ideal,atol=1e-9,rtol=0))

def run_one(index):
    OUT.mkdir(parents=True,exist_ok=True)
    name,original=suite_extended()[index]
    n,m=original.num_qubits,original.num_clbits
    print(f"Benchmark {index}: {name}",flush=True)
    ideal=output_distribution(original,n,m)
    rows=[]
    start=time.perf_counter()
    pre=transpile(original,basis_gates=CLIFFORD_T,optimization_level=3,seed_transpiler=0)
    pre_ms=(time.perf_counter()-start)*1000
    def record(label,mapped,compile_ms,log=None,load_ms=0):
        log=log or []
        correct=verify_output(mapped,ideal,m)
        assert correct,f"{name}: {label} changed output"
        counts=counts_of(mapped)
        delta_weight=delta_time=0
        for lhs,rhs,discard in log:
            _,lw,lt,_=info(tuple(map(tuple,lhs)))
            _,rw,rt,_=info(tuple(map(tuple,rhs)))
            delta_weight+=(rw-lw)/10000
            delta_time+=(rt-lt)/1000
        row={"benchmark":name,"pipeline":label,"logical_qubits":n,"classical_bits":m,
             **counts,"duration_ns":duration(mapped)*1e9,"weighted_cost":weighted_physical_cost(counts),
             "compile_ms":compile_ms,"database_load_ms":load_ms,"rule_rewrites":len(log),
             "local_weight_delta":delta_weight,"local_serial_ns_delta":delta_time,"output_match":correct}
        rows.append(row)
        print(f"{label:18s} {row['duration_ns']:10.1f} ns | CZ={row['cz']:3d} | Meas={row['meas']:2d} | Copy={row['copy']:2d} | Rules={len(log):3d}",flush=True)
        if log: (OUT/f"log_{index:03d}_{label}.json").write_text(json.dumps(log))
    for label,circuit,enhanced,extra_ms in [("o3",original,False,0),("o3_dyn",original,True,0),("matched_o3_dyn",pre,True,pre_ms)]:
        start=time.perf_counter()
        mapped=to_device(circuit,with_own_passes=enhanced)
        record(label,mapped,(time.perf_counter()-start)*1000+extra_ms)
    for label,filename in [("ecc_weight","ecc_weight_rules.json"),("ecc_kingston","ecc_kingston_rules.json")]:
        start=time.perf_counter()
        rule_pass=DynamicRulesPass(str(RULES/filename))
        load_ms=(time.perf_counter()-start)*1000
        start=time.perf_counter()
        pm=PassManager([rule_pass])
        optimized=pm.run(pre.copy())
        log=pm.property_set["dynamic_rules_log"] or []
        assert check_windows(log),f"{name}: exact window verification failed"
        mapped=to_device(optimized,with_own_passes=True)
        record(label,mapped,(time.perf_counter()-start)*1000+pre_ms,log,load_ms)
    path=OUT/f"benchmark_{index:03d}.csv"
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    tmp.replace(path)
    print("Saved:",path,flush=True)
if __name__=="__main__": run_one(int(sys.argv[1]))
