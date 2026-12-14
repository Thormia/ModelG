import json, random, sys, re
sys.stdout.reconfigure(encoding='utf-8')
D = sys.argv[1]
rows = [json.loads(l) for l in open(D+'/task3_hoi_thoai_5000_chatml.jsonl', encoding='utf-8') if l.strip()]
meta = json.load(open(D+'/task3_hoi_thoai_5000.json', encoding='utf-8'))
groups = [m['metadata']['scenario_type'] for m in meta]
rng = random.Random(42); by = {}
for i, g in enumerate(groups): by.setdefault(g, []).append(i)
val = []
for g, idx in by.items():
    rng.shuffle(idx); val += idx[: round(200*len(idx)/len(rows))]
val = sorted(val); vs = set(val); train = [i for i in range(len(rows)) if i not in vs]
# sanity: chatml user == meta instruction
assert all(rows[i]['messages'][1]['content'] == meta[i]['instruction'] for i in range(len(rows)))
json.dump({'val': val, 'train': train}, open(sys.argv[2], 'w'))
print(len(train), len(val), {g[:6]: sum(groups[i]==g for i in val) for g in by})
