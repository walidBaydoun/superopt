"""Reconstruct per-application labels from completed benchmark logs."""
import sys, json, hashlib
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from superopt.enumerate import Alphabet,relabel_op
from superopt.label_ecc import mechanism,effect,pattern_key
OUT=ROOT/"experiments/results/kingston_dual"
RULES=ROOT/"experiments/rules/copy_aware"
alpha=Alphabet()
rows=[]
paths=sorted(OUT.glob("benchmark_*.csv"))
assert paths, "No completed benchmark results"
for strategy,filename in (("ecc_weight","ecc_weight_rules.json"),("ecc_kingston","ecc_kingston_rules.json")):
    rules=json.loads((RULES/filename).read_text())
    lookup={(tuple(map(tuple,r["lhs"])),r["discard"]):r for r in rules}
    for path in paths:
        index=int(path.stem.split("_")[-1])
        result=pd.read_csv(path)
        result=result[result.pipeline==strategy].iloc[0]
        logpath=OUT/f"log_{index:03d}_{strategy}.json"
        logs=json.loads(logpath.read_text()) if logpath.exists() else []
        assert len(logs)==int(result.rule_rewrites)
        for i,(lhs,rhs,discard) in enumerate(logs):
            lhs,rhs=tuple(map(tuple,lhs)),tuple(map(tuple,rhs))
            canon,d,(qp,cp)=alpha.canonical(lhs,discard)
            mapped=tuple(relabel_op(op,qp,cp) for op in rhs)
            rule=lookup[(canon,d)]
            assert mapped==tuple(map(tuple,rule["rhs"]))
            row={"benchmark":result.benchmark,"strategy":strategy,"application":i+1,
                 "rule_id":hashlib.sha256(json.dumps([canon,mapped,d]).encode()).hexdigest()[:16],
                 "ecc_group_id":rule["ecc_group_id"],"lhs":json.dumps(lhs),"rhs":json.dumps(rhs),
                 "discard":discard,"cost_effect_family":effect(rule),"mechanism":mechanism(rule),
                 "structural_pattern":json.dumps(pattern_key(rule)),
                 "weighted_before":rule["weighted_lhs"],"weighted_after":rule["weighted_rhs"],
                 "weighted_delta":rule["weighted_rhs"]-rule["weighted_lhs"],
                 "serial_ns_before":rule["serial_ns_lhs"],"serial_ns_after":rule["serial_ns_rhs"],
                 "serial_ns_delta":rule["serial_ns_rhs"]-rule["serial_ns_lhs"]}
            for op in rule["cost_lhs"]:
                row[op+"_delta"]=rule["cost_rhs"][op]-rule["cost_lhs"][op]
            rows.append(row)
    del rules,lookup
logs=pd.DataFrame(rows)
assert len(logs)>0
logs.to_csv(OUT/"all_rule_applications.csv",index=False)
summary=logs.groupby(["strategy","cost_effect_family"]).agg(
    applications=("rule_id","size"),distinct_rules=("rule_id","nunique"),
    ecc_groups=("ecc_group_id","nunique"),affected_benchmarks=("benchmark","nunique"),
    total_duration_delta=("serial_ns_delta","sum"),total_weighted_delta=("weighted_delta","sum"))
summary["duration_saved_ns"]=-summary.total_duration_delta
summary.to_csv(OUT/"family_summary.csv")
print(summary.sort_values("duration_saved_ns",ascending=False).head(20))
