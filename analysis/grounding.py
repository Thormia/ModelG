import json, sys, re, unicodedata, collections
sys.stdout.reconfigure(encoding='utf-8')
D, M = sys.argv[1], sys.argv[2]
meta = json.load(open(D+'/task3_hoi_thoai_5000.json', encoding='utf-8'))
db = json.load(open(D+'/task2_dinh_duong_422_mon.json', encoding='utf-8'))
def N(s): return unicodedata.normalize('NFC', (s or '').lower())
def canon(s):
    s = N(s); s = re.sub(r'\([^)]*\)', ' ', s)
    s = re.sub(r'\b(đã nấu|nấu chín|luộc|hấp|loại i+|nạc và mỡ)\b', ' ', s)
    s = re.sub(r'[^\w\s]', ' ', s); return ' '.join(s.split())
NUT = {'b1': r'b1\b|thiamin', 'b2': r'b2\b|riboflavin', 'b6': r'b6\b', 'b12': r'b12', 'c': r'vitamin c\b', 'a': r'vitamin a\b',
       'd': r'vitamin d\b', 'folate': r'folate|folat', 'sat': r'\bsắt\b', 'kem': r'\bkẽm\b', 'canxi': r'canxi', 'magie': r'magie|magiê',
       'xo': r'chất xơ', 'biotin': r'biotin', 'omega3': r'omega', 'sugar': r'đường', 'caffeine': r'caffeine|cafein', 'natri': r'natri|muối|bão hòa'}
def nk(s): return {k for k, r in NUT.items() if re.search(r, N(s))}
ent = []   # (canonical food, nutrient keys)
for e in db:
    for f in e['food_sources']:
        c = canon(f)
        if len(c) >= 3: ent.append((c, nk(e['nutrient_target'])))
ent.sort(key=lambda x: -len(x[0]))
def parse(t):
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', (t or '').strip())
    try: return json.loads(t)
    except Exception:
        m = re.search(r'\{.*\}', t, re.S)
        try: return json.loads(m.group(0)) if m else None
        except Exception: return None
def subj(adv):
    first = re.split(r'(?<=[.!?])\s', N(adv))[0]
    head = re.split(r'\s(?:là|đều|cung cấp|giàu|có nhiều|chứa|có)\s', first, maxsplit=1)[0]
    return [canon(x) for x in re.split(r',|\svà\s|\shoặc\s', head) if 0 < len(canon(x).split()) <= 6]
def match(f):
    for c, nut in ent:
        if c == f or (len(c.split()) >= 2 and (c in f or f in c)) or (len(c.split()) == 1 and f.split()[:1] == [c] and len(f.split()) <= 3):
            return nut
    return None
def run(P, label):
    n = has = foods = ok = consistent = cons_n = 0; bad = collections.Counter()
    for p in P:
        if not p['group'].startswith('Nhóm B'): continue
        o = parse(p['output']); adv = (o or {}).get('nutritional_advice', '')
        if not adv: continue
        n += 1; fs = subj(adv); an = nk(re.split(r'(?<=[.!?])\s', adv)[0] + ' ' + adv)
        ms = [match(f) for f in fs]; foods += len(fs); ok += sum(m is not None for m in ms)
        has += any(m is not None for m in ms)
        for f, m in zip(fs, ms):
            if m is None: bad[f] += 1
            else: cons_n += 1; consistent += bool(m & an)
    print(f'{label}: advices {n} | >=1 KB food {has}/{n} | food names {foods}, matched {ok} ({ok/foods:.3f}) | '
          f'matched food linked to a nutrient named in the advice {consistent}/{cons_n} ({consistent/max(cons_n,1):.3f})')
    print('   unmatched:', bad.most_common(30))
P3 = [json.loads(l) for l in open(f'{M}/predictions_epoch-3.jsonl', encoding='utf-8')]
run(P3, 'epoch-3')
run([{'group': p['group'], 'output': json.dumps(meta[p['line']-1]['output'], ensure_ascii=False)} for p in P3], 'reference')
