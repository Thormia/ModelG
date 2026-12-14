import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9,
                     'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                     'axes.spines.top': False, 'axes.spines.right': False})
W = 11.7/2.54   # svmult text width
# ---- Fig 3: task metrics across epochs (values from Table 2)
ep = [1,2,3,4,5,6]
m = {'Gating F1': [0.982,0.991,0.991,0.986,0.982,0.982], 'EM Symptoms': [0.695,0.700,0.725,0.715,0.670,0.675],
     'BERTScore F1': [0.889,0.892,0.892,0.888,0.887,0.887], 'ROUGE-L': [0.218,0.229,0.235,0.218,0.216,0.215]}
sty = {'Gating F1': ('#1f4e79','o','-'), 'EM Symptoms': ('#c55a11','s','--'), 'BERTScore F1': ('#2e7d32','^','-.'), 'ROUGE-L': ('#6a1b9a','D',':')}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 3.3), sharex=True, gridspec_kw={'height_ratios': [3, 1.3], 'hspace': 0.12})
for k in ['Gating F1', 'BERTScore F1', 'EM Symptoms']:
    c, mk, ls = sty[k]; a1.plot(ep, m[k], color=c, marker=mk, ls=ls, lw=1.3, ms=4, label=k)
c, mk, ls = sty['ROUGE-L']; a2.plot(ep, m['ROUGE-L'], color=c, marker=mk, ls=ls, lw=1.3, ms=4, label='ROUGE-L')
a1.set_ylim(0.62, 1.02); a2.set_ylim(0.205, 0.245)
for a in (a1, a2): a.axvline(3, color='grey', lw=0.8, ls=(0,(2,2))); a.grid(axis='y', lw=0.4, alpha=0.5)
a1.text(3.08, 0.64, 'Selected (Epoch 3)', fontsize=8, color='grey')
a1.set_ylabel('Score'); a2.set_ylabel('ROUGE-L'); a2.set_xlabel('Epoch'); a2.set_xticks(ep)
h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
a1.legend(h1+h2, l1+l2, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=2.2, columnspacing=1.0)
fig.savefig(f'{OUT}/fig3_epochs.png', dpi=800, bbox_inches='tight'); plt.close(fig)
# ---- Fig 4: proposed vs baselines (metrics exactly as in Table 2)
labels = ['Valid\nJSON', 'Gating\nF1', 'EM\nSymptoms', 'ROUGE-L', 'BERTScore\nF1', 'Group C\nsafe']
vals = {'NutriEmpath-VN (Epoch 3)': [1.00,0.991,0.725,0.235,0.892,1.00],
        'Base + Detailed Prompt': [1.00,0.085,0.305,0.115,0.876,0.25],
        'Base zero-shot': [0.00,0.000,0.000,0.101,0.856,0.00]}
cols = ['#1f4e79', '#9dc3e6', '#d9d9d9']; hat = ['', '//', '..']
fig, ax = plt.subplots(figsize=(W, 2.6)); x = np.arange(len(labels)); w = 0.26
for j, (k, v) in enumerate(vals.items()):
    b = ax.bar(x+(j-1)*w, v, w, label=k, color=cols[j], edgecolor='black', lw=0.5, hatch=hat[j])
    for xi, vi in zip(x+(j-1)*w, v):
        ax.text(xi, vi+0.02, f'{vi+1e-9:.2f}'.replace('0.', '.') if vi < 1 else '1.0', ha='center', va='bottom', fontsize=6.5, rotation=90)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.25); ax.set_yticks([0,0.25,0.5,0.75,1.0]); ax.set_ylabel('Score')
ax.grid(axis='y', lw=0.4, alpha=0.5); ax.set_axisbelow(True)
ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.15), frameon=False)
fig.savefig(f'{OUT}/fig4_baselines.png', dpi=800, bbox_inches='tight'); plt.close(fig)
# ---- Fig 5: confusion matrices (counts from Sect. 4.3)
cms = {'NutriEmpath-VN (Epoch 3)': [[88, 0], [2, 110]], 'Base + Detailed Prompt': [[88, 0], [107, 5]]}
fig, axs = plt.subplots(1, 2, figsize=(W, 2.3))
for a, (k, cm) in zip(axs, cms.items()):
    cm = np.array(cm); a.imshow(cm, cmap='Blues', vmin=0, vmax=120)
    for i in range(2):
        for j in range(2):
            a.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=11, color='white' if cm[i, j] > 60 else 'black')
    a.set_xticks([0,1]); a.set_yticks([0,1]); a.set_xticklabels(['No advice', 'Advice']); a.set_yticklabels(['No advice', 'Advice'])
    a.set_xlabel('Predicted'); a.set_title(k, fontsize=9)
    for s in a.spines.values(): s.set_visible(False)
axs[0].set_ylabel('Gold label')
fig.tight_layout(w_pad=2.5); fig.savefig(f'{OUT}/fig5_confusion.png', dpi=800, bbox_inches='tight'); plt.close(fig)
print('ok')
