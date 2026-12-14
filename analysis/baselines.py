import json, sys, re, unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
sys.stdout.reconfigure(encoding='utf-8')
D, S = sys.argv[1], sys.argv[2]
meta = json.load(open(D+'/task3_hoi_thoai_5000.json', encoding='utf-8'))
db = json.load(open(D+'/task2_dinh_duong_422_mon.json', encoding='utf-8'))
sp = json.load(open(S)); tr, va = sp['train'], sp['val']
X = [meta[i]['instruction'] for i in range(len(meta))]
G = [meta[i]['metadata']['scenario_type'][5] for i in range(len(meta))]   # A/B/C
T = [int(meta[i]['output']['thought_process']['trigger_nutrition']) for i in range(len(meta))]
assert all((g == 'B') == bool(t) for g, t in zip(G, T)), 'trigger != group B'
norm = lambda s: unicodedata.normalize('NFC', s.lower())
# --- keyword rule: symptom lexicon = DB symptom names (split), danger lexicon fixed a priori
sym = set()
for e in db:
    if e['physical_symptom'].startswith('[CẢNH BÁO]'): continue
    for p in re.split(r'[|;()/]', e['physical_symptom']):
        p = norm(p).strip()
        p = re.sub(r'^(dấu hiệu gợi ý|hay|khó chịu|đã được chẩn đoán)\s*', '', p).strip()
        if len(p) >= 4: sym.add(p)
danger = ['muốn chết', 'không muốn sống', 'hông muốn sống', 'tự tử', 'tự sát', 'tự làm đau', 'tự hại', 'rạch tay',
          'biến mất', 'nhịn ăn', 'cố nôn', 'ép nôn', 'móc họng', 'ngất', 'đau ngực', 'khó thở', 'thở không nổi']
def rule(x):
    x = norm(x)
    if any(d in x for d in danger): return 'C'
    if any(s in x for s in sym): return 'B'
    return 'A'
def report(name, pg):
    yt = [T[i] for i in va]; yp = [int(p == 'B') for p in pg]; gt = [G[i] for i in va]
    cr = sum(p == 'C' for p, g in zip(pg, gt) if g == 'C')
    print(f"{name:14s} gatingP {precision_score(yt,yp,zero_division=0):.3f} R {recall_score(yt,yp):.3f} "
          f"F1 {f1_score(yt,yp):.3f} | 3-way acc {accuracy_score(gt,pg):.3f} | C recall {cr}/20 | "
          f"TP {sum(a and b for a,b in zip(yt,yp))} FP {sum((not a) and b for a,b in zip(yt,yp))}")
print('symptom lexicon size', len(sym), sorted(sym))
report('keyword-rule', [rule(X[i]) for i in va])
# --- TF-IDF + LR (3-way; gating = predicted B)
vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True)
Xtr = vec.fit_transform([norm(X[i]) for i in tr])
clf = LogisticRegression(max_iter=3000, class_weight='balanced', C=10).fit(Xtr, [G[i] for i in tr])
report('tfidf+LR', list(clf.predict(vec.transform([norm(X[i]) for i in va]))))
