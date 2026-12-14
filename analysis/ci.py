import numpy as np
rng = np.random.default_rng(0)
def f1_ci(tp, fn, fp, tn, B=10000):
    lab = np.array([1]*tp + [1]*fn + [0]*fp + [0]*tn); pred = np.array([1]*tp + [0]*fn + [1]*fp + [0]*tn)
    n = len(lab); s = []
    for _ in range(B):
        i = rng.integers(0, n, n); l, p = lab[i], pred[i]
        t = (l & p).sum(); d = l.sum() + p.sum(); s.append(2*t/d if d else 0)
    return np.percentile(s, [2.5, 97.5])
for name, c in {'epoch3': (110,2,0,88), 'detailed': (5,107,0,88), 'tfidf': (108,4,6,82), 'keyword': (27,85,1,87)}.items():
    print(name, np.round(f1_ci(*c), 3))
