"""Prepare copy-aware files from the committed, already enumerated rule database."""
import json, hashlib
from collections import defaultdict
from pathlib import Path
from .label_ecc import annotate

def freeze(c): return tuple(map(tuple,c))
def make_groups(rules):
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for r in rules:
        d=r["discard"]
        parent[find((d,freeze(r["lhs"])))]=find((d,freeze(r["rhs"])))
    members=defaultdict(list)
    for node in parent:
        members[find(node)].append(node[1])
    ids=defaultdict(list)
    for i,r in enumerate(rules):
        ids[find((r["discard"],freeze(r["lhs"])))].append(i)
    return {"groups":[{"group_id":i,"discard":root[0],"members":sorted(circuits),
                       "rule_ids":ids[root]} for i,(root,circuits) in enumerate(members.items())]}
def write(p,x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,separators=(",",":")))
    tmp.replace(p)
def main():
    source=Path("experiments/rules/rules.json")
    folder=source.parent/"copy_aware"
    folder.mkdir(exist_ok=True)
    raw=source.read_bytes()
    rules=json.loads(raw)
    assert len(rules)==149254, "Wrong source rule database; use the previously tested revision"
    minimal=[r for r in rules if not r["redundant"]]
    assert len(minimal)==38864
    manifest={"source_sha256":hashlib.sha256(raw).hexdigest(),"rules":len(rules)}
    mp=folder/"recovery_manifest.json"
    if mp.exists(): assert json.loads(mp.read_text())==manifest
    groupfile=folder/"ecc_groups.json"
    if groupfile.exists():
        groups=json.loads(groupfile.read_text())
    else:
        groups=make_groups(rules)
    assert len(groups["groups"])==14192
    assert sum(len(g["members"])*(len(g["members"])-1) for g in groups["groups"])==14313310
    groups=annotate(rules,groups)
    write(groupfile,groups)
    write(folder/"rules_minimal.json",minimal)
    write(mp,manifest)
    print("Rules",len(rules),"minimal",len(minimal),"ECC groups",len(groups["groups"]))
if __name__=="__main__": main()
