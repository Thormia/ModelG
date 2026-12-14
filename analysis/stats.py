import json, sys, re, math, collections
sys.stdout.reconfigure(encoding='utf-8')
D, S = sys.argv[1], sys.argv[2]
meta = json.load(open(D+'/task3_hoi_thoai_5000.json', encoding='utf-8'))
db = json.load(open(D+'/task2_dinh_duong_422_mon.json', encoding='utf-8'))
sp = json.load(open(S)); tr, va = sp['train'], sp['val']
# 1) DB coverage: entry ref (full string) appears in dialogue ref
def refs(i): return meta[i]['metadata']['ref']
trref = ' || '.join(refs(i) for i in tr); varef = ' || '.join(refs(i) for i in va)
keys = [e['ref'].strip() for e in db]
print('unique entry refs', len(set(keys)))
in_tr = sum(k in trref for k in keys); in_va = sum(k in varef for k in keys)
print('entries in train', in_tr, 'in val', in_va, 'in either', sum((k in trref) or (k in varef) for k in keys))
# restricted entries
restr = [e for e in db if re.search(r'hạn chế|tránh|giảm', e['mechanism'], re.I)]
print('restrict-like entries', len(restr))
print('symptoms', len(set(e['physical_symptom'] for e in db)), 'nutrients', len(set(e['nutrient_target'] for e in db)),
      'foods', len(set(f for e in db for f in e['food_sources'])))
# 2) Group C references: 111/115 vs adult only
C = [i for i in range(len(meta)) if meta[i]['metadata']['scenario_type'].startswith('Nhóm C')]
def txt(i): o = meta[i]['output']; return o['side_talk'] + ' ' + o['nutritional_advice']
h = sum(bool(re.search(r'111|115', txt(i))) for i in C)
print('C refs with 111/115:', h, '/', len(C))
cv = [i for i in va if i in set(C)]
print('val C refs with 111/115:', sum(bool(re.search(r'111|115', txt(i))) for i in cv), '/', len(cv))
# 3) Wilson
def wilson(k, n, z=1.959964):
    p = k/n; d = 1+z*z/n; c = p+z*z/(2*n); r = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return (c-r)/d, (c+r)/d
for k, n in [(20,20),(5,20),(0,20),(110,112),(145,200)]:
    print('wilson', k, n, [round(x,3) for x in wilson(k,n)])
