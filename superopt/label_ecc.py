"""Annotate verified rule groups. Labels are structural, not new equivalence proofs."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from .circuit import OP_ARGS


def core(rule):
    a, b = [list(map(tuple, rule[k])) for k in ('lhs', 'rhs')]
    while a and b and a[0] == b[0]:
        a.pop(0); b.pop(0)
    while a and b and a[-1] == b[-1]:
        a.pop(); b.pop()
    return a, b


def motif(a, b, d):
    if len(a)==1 and not b and a[0][0]=='measure' and a[0][2]==d:
        return 'discarded_measurement_elimination'
    if a and not b and len(set(a))==1:
        op=a[0][0]
        if op in {'h','x','cx'} and len(a)%2==0:
            return 'unitary_cancellation'
        if op=='s' and len(a)%4==0:
            return 'phase_cancellation'
        if op in {'if_x','if_z'} and len(a)%2==0:
            return 'conditional_cancellation'
    if len(a)==2 and a[0]==a[1] and b==[a[0]]:
        if a[0][0]=='reset': return 'repeated_reset'
        if a[0][0]=='measure': return 'repeated_measurement'
        if a[0][0]=='copy': return 'repeated_copy'
    if len(a)==2 and len(b)==1:
        for i in (0,1):
            keep, removed = a[i], a[1-i]
            if b[0]!=keep: continue
            if keep[0]=='measure':
                q=keep[1]
                if removed==('s',q):return 'phase_next_to_measurement'
                if removed[0]=='if_z' and removed[2]==q:return 'conditional_z_next_to_measurement'
                if removed[0]=='measure' and removed[1]==q and removed[2]==d:return 'discarded_measurement_elimination'
            if keep[0]=='reset':
                q=keep[1]
                if i==1 and (removed in [('h',q),('s',q),('x',q)] or (removed[0] in {'if_x','if_z'} and removed[2]==q)):
                    return 'gate_before_reset'
                if i==0 and (removed==('s',q) or (removed[0]=='cx' and removed[1]==q) or (removed[0]=='if_z' and removed[2]==q)):
                    return 'known_zero_after_reset'
                if removed[0]=='measure' and removed[1]==q and removed[2]==d:
                    return 'discarded_measurement_elimination'
        if a[0][0]=='measure' and a[1]==('if_x',a[0][2],a[0][1]) and b==[('reset',a[0][1])] and d==a[0][2]:
            return 'feedforward_to_reset'
    if len(a)==2 and len(b)==2:
        if a[0][0]=='measure' and a[1]==('reset',a[0][1]) and b==[a[0],('if_x',a[0][2],a[0][1])]:
            return 'reset_to_feedforward'
        if b[0][0]=='measure' and b[1][0]=='if_x':
            measure=b[0]; q,c=measure[1:]; ctrl=b[1]
            if ctrl[1]==c and (a==[('cx',q,ctrl[2]),measure] or a==[measure,('cx',q,ctrl[2])]):
                return 'quantum_to_classical_control'
        if b[0][0]=='measure' and b[1][0]=='copy' and a[0]==b[0] and a[1][0]=='measure' and a[1][1]==a[0][1] and b[1][1:]==(a[0][2],a[1][2]):
            return 'measurement_to_copy'
    return 'composite_or_unclassified'


def mechanism(rule):
    a, b = [list(map(tuple, rule[k])) for k in ('lhs', 'rhs')]
    # Include shared neighboring operations when they explain a deletion.
    for p in range(min(len(a), len(b)) + 1):
        if a[:p] != b[:p]: break
        for s in range(min(len(a)-p, len(b)-p) + 1):
            if s and a[-s:] != b[-s:]: break
            aa = a[p:len(a)-s if s else len(a)]
            bb = b[p:len(b)-s if s else len(b)]
            label = motif(aa, bb, rule['discard'])
            if label != 'composite_or_unclassified': return label
    return 'composite_or_unclassified'


def effect(rule):
    return '__'.join(k + ('_down' if rule['cost_rhs'][k]<v else '_up')
                    for k,v in sorted(rule['cost_lhs'].items())
                    if rule['cost_rhs'][k]!=v) or 'no_count_change'


def pattern_key(rule):
    a, b = core(rule)
    q, c = {}, {}
    def normalize(ops):
        result = []
        for op in ops:
            args = []
            for kind, wire in zip(OP_ARGS[op[0]], op[1:]):
                mapping = q if kind == 'q' else c
                args.append(mapping.setdefault(wire, len(mapping)))
            result.append((op[0], *args))
        return tuple(result)
    lhs, rhs = normalize(a), normalize(b)
    d = rule['discard']
    return lhs, rhs, None if d is None else c.setdefault(d, len(c))


def annotate(rules,ecc):
    mechanisms = [mechanism(r) for r in rules]
    effects = [effect(r) for r in rules]
    pattern_index = {}
    pattern_ids = [pattern_index.setdefault(pattern_key(r), len(pattern_index)) for r in rules]
    minimal_ids = [i for i,r in enumerate(rules) if not r['redundant']]
    groups_seen = defaultdict(set)
    seen = []
    for g in ecc['groups']:
        ids=g['rule_ids']; seen.extend(ids)
        families=defaultdict(list)
        motifs=defaultdict(list)
        patterns=defaultdict(list)
        circuits={tuple(map(tuple,c)) for c in g['members']}
        for i in ids:
            r=rules[i]
            assert r['discard']==g['discard'] and tuple(map(tuple,r['lhs'])) in circuits and tuple(map(tuple,r['rhs'])) in circuits
            families[effects[i]].append(i)
            motifs[mechanisms[i]].append(i)
            patterns[str(pattern_ids[i])].append(i)
            groups_seen[effects[i]].add(g['group_id'])
        g['families']=dict(families)
        g['family_counts']={k:len(v) for k,v in families.items()}
        g['cost_effect_counts']=dict(g['family_counts'])
        g['mechanism_families']=dict(motifs)
        g['structural_patterns']=dict(patterns)
        for field in ('families','mechanism_families','structural_patterns'):
            assert sorted(i for values in g[field].values() for i in values)==sorted(ids)
    assert sorted(seen)==list(range(len(rules))), 'Rule IDs do not match source database'
    ecc['family_annotation']={
        'method':'Cost-effect families for every rule; structural patterns normalized up to renaming; conservative named mechanisms as a separate field',
        'full_rule_counts':dict(Counter(effects)),
        'minimal_rule_counts':dict(Counter(effects[i] for i in minimal_ids)),
        'group_counts':{k:len(v) for k,v in groups_seen.items()},
        'mechanism_counts':dict(Counter(mechanisms)),
        'minimal_mechanism_counts':dict(Counter(mechanisms[i] for i in minimal_ids)),
        'structural_pattern_count':len(pattern_index),
        'minimal_structural_pattern_count':len({pattern_ids[i] for i in minimal_ids}),
        'effect_family_count':len(set(effects)),
        'minimal_effect_family_count':len({effects[i] for i in minimal_ids}),
        'labeled_rules':len(effects),
    }
    return ecc


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rules',default='experiments/rules/rules.json')
    p.add_argument('--ecc',default='experiments/rules/copy_aware/ecc_groups.json')
    args=p.parse_args()
    rules=json.loads(Path(args.rules).read_text())
    path=Path(args.ecc)
    if path.resolve()==Path(args.rules).resolve():raise ValueError('ECC and rules must be different files')
    ecc=annotate(rules,json.loads(path.read_text()))
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(ecc,separators=(',',':')));tmp.replace(path)
    print(json.dumps(ecc['family_annotation'],indent=2))

if __name__=='__main__':main()
