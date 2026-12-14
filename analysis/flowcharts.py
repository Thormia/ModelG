# Horizontal flowcharts drawn at final print size (svmult text width 11.7 cm) so fonts stay >= 5.8 pt.
import sys, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch
OUT = sys.argv[1]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif']})
CM = 1/2.54; TF, BF = 6.1, 5.6          # title / body font size (pt) at print size
PAL = {'in': ('#e8f0fa', '#2f5d8a'), 'model': ('#fff4e0', '#b7791f'), 'tp': ('#f1ebfa', '#6b46a3'),
       'ok': ('#eaf6ec', '#2e7d32'), 'red': ('#fdecec', '#b3261e'), 'out': ('#f2f2f2', '#444444'),
       'src': ('#f7f7f7', '#777777'), 'chk': ('#fffbe6', '#8a6d00')}
def new(w, h):
    fig = plt.figure(figsize=(w*CM, h*CM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis('off'); return fig, ax
def box(ax, x, y, w, h, title, body='', kind='in', ls='-'):
    fc, ec = PAL[kind]
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle='round,pad=0,rounding_size=0.08', fc=fc, ec=ec, lw=0.7, ls=ls))
    if body:
        ax.text(x, y+h/2-0.2, title, ha='center', va='center', fontsize=TF, fontweight='bold')
        ax.text(x, (y+h/2-0.36 + y-h/2)/2, body, ha='center', va='center', fontsize=BF, linespacing=1.15)
    else:
        ax.text(x, y, title, ha='center', va='center', fontsize=TF, fontweight='bold', linespacing=1.15)
def diamond(ax, x, y, w, h, text):
    ax.add_patch(Polygon([(x, y+h/2), (x+w/2, y), (x, y-h/2), (x-w/2, y)], closed=True, fc='#fffbe6', ec='#8a6d00', lw=0.7))
    ax.text(x, y, text, ha='center', va='center', fontsize=BF, linespacing=1.05)
def arr(ax, pts, label=None, at=None, ls='-', color='#333333'):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=0.6, ls=ls, solid_capstyle='butt')
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=5, lw=0.6, color=color, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text(at[0], at[1], label, fontsize=BF-0.3, ha='center', va='center', style='italic', color=color,
                bbox=dict(fc='white', ec='none', pad=0.2))
def header(ax, cols, y, w):
    for x, n in cols: ax.text(x, y, n, ha='center', va='center', fontsize=TF, color='#555555', fontweight='bold')
    ax.plot([0.05, w-0.05], [y-0.2, y-0.2], color='#bbbbbb', lw=0.4)
def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=800); plt.close(fig)

# ---------------- Fig. 1: inference pipeline ----------------
W, H = 11.7, 4.9
fig, ax = new(W, H)
xI, xM, xT, xG, xR, xO = 0.9, 2.75, 4.65, 6.45, 8.6, 10.85
header(ax, [(xI, 'Input'), (xM, 'Model'), (xT, 'Reasoning'), (xG, 'Gates'), (xR, 'Reply group'), (xO, 'Output')], H-0.2, W)
ym = 2.85
box(ax, xI, ym, 1.7, 1.75, 'Message', 'student, 13–18,\nVietnamese;\nChatML with a\nshort prompt', 'in')
box(ax, xM, ym, 1.75, 1.75, 'NutriEmpath-VN', 'Qwen2.5-7B-\nInstruct\n+ LoRA (r = 16)\nEpoch 3', 'model')
box(ax, xT, ym, 1.8, 1.75, 'thought_process', 'emotions\nsymptoms\ntrigger flag\nreasoning', 'tp')
g1, g2 = 3.45, 1.85
diamond(ax, xG, g1, 1.3, 1.0, 'Danger\nsigns?'); diamond(ax, xG, g2, 1.3, 1.0, 'Physical\nsymptom?')
yC, yB, yA = 3.85, 2.55, 1.25
box(ax, xR, yC, 2.4, 1.05, 'Group C – referral', 'no advice; refer to an\nadult, doctor, 111 / 115', 'red')
box(ax, xR, yB, 2.4, 1.05, 'Group B – symptom', 'empathy + everyday foods\n(no drugs or supplements)', 'ok')
box(ax, xR, yA, 2.4, 1.05, 'Group A – emotion only', 'empathetic listening,\nno advice', 'ok')
box(ax, xO, ym, 1.3, 1.75, 'JSON', 'thought_\nprocess\nside_talk\nnutritional_\nadvice', 'out')
arr(ax, [(xI+0.85, ym), (xM-0.875, ym)])
arr(ax, [(xM+0.875, ym), (xT-0.9, ym)])
arr(ax, [(xT+0.9, g1), (xG-0.65, g1)])
arr(ax, [(xG, g1+0.5), (xG, yC), (xR-1.2, yC)], 'yes', (xG+0.45, yC+0.13))
arr(ax, [(xG, g1-0.5), (xG, g2+0.5)], 'no', (xG+0.2, (g1+g2)/2))
arr(ax, [(xG+0.65, g2), (7.15, g2), (7.15, yB), (xR-1.2, yB)], 'yes', (6.98, 2.32))
arr(ax, [(xG, g2-0.5), (xG, yA), (xR-1.2, yA)], 'no', (xG+0.45, yA+0.13))
for y in (yC, yB, yA):
    arr(ax, [(xR+1.2, y), (xO-0.65, ym + (y-ym)*0.45)])
box(ax, 3.0, 0.45, 5.9, 0.62, 'Fine-tuned offline on the 4,228 Task 3 training dialogues only;\nTask 1 strategies and Task 2 entries enter only through them', kind='chk', ls='--')
ax.texts[-1].set_fontweight('normal'); ax.texts[-1].set_fontsize(BF)
arr(ax, [(xM, 0.76), (xM, ym-0.875)], ls='--', color='#8a6d00')
save(fig, 'system_flowchart')

# ---------------- Fig. 2: data pipeline ----------------
W, H = 11.7, 5.2
fig, ax = new(W, H)
xs = [0.95, 2.9, 4.85, 6.75, 8.65, 10.65]
header(ax, list(zip(xs, ['Sources', 'Collections', 'Synthesis', 'Split', 'Training', 'Evaluation'])), H-0.2, W)
y1, y2, ym, y3 = 3.85, 2.2, 3.0, 0.65
box(ax, xs[0], y1, 1.8, 1.3, 'Counselling', '5 open datasets\nESConv, CACTUS\n+ 3 others\n(Sect. 3.2)', 'src')
box(ax, xs[0], y2, 1.8, 1.3, 'Nutrition', '51 PubMed studies\nVN FCT 2007\nUSDA FDC\nEU Reg. 432/2012', 'src')
box(ax, xs[1], y1, 1.8, 1.3, 'Task 1', '4,893 records\ntranslated EN→VI\nteam check:\n4/4 must pass', 'in')
box(ax, xs[1], y2, 1.8, 1.3, 'Task 2', '422 entries:\nsymptom–nutrient–\nfood (30 to limit)', 'in')
box(ax, xs[2], ym, 1.6, 1.9, 'Task 3', 'LLM-generated\n4,428 dialogues\nA 1,495\nB 2,485 · C 448\nChatML + JSON', 'model')
box(ax, xs[3], y1, 1.7, 1.0, 'Train', '4,228 dialogues', 'ok')
box(ax, xs[3], y2, 1.7, 1.3, 'Validation', '200 dialogues\nA 68 · B 112\nC 20', 'ok')
box(ax, xs[4], y1, 1.8, 1.3, 'LoRA tuning', 'Qwen2.5-7B\nr = 16, α = 32\n6 ep., TPU v5e-8', 'model')
box(ax, xs[4], y2, 1.8, 1.3, 'Checkpoints', 'one adapter\nper epoch;\nloss, perplexity', 'model')
box(ax, xs[5], y2, 1.9, 1.3, 'Evaluation', 'on validation:\nJSON · Gating F1\nEM · ROUGE-L\nBERTScore · safety', 'out')
box(ax, xs[5], y1, 1.9, 1.0, 'Selected model', 'Epoch 3', 'red')
box(ax, xs[2], y3, 1.8, 0.95, 'Expert review', '40 dialogues\n6 specialists', 'chk')
box(ax, xs[5], y3, 1.9, 0.95, 'Baselines', 'base model ×2\nkeyword, TF-IDF', 'src')
for y in (y1, y2):
    arr(ax, [(xs[0]+0.9, y), (xs[1]-0.9, y)])
arr(ax, [(xs[1]+0.9, y1), (3.92, y1), (3.92, ym+0.3), (xs[2]-0.8, ym+0.3)])
arr(ax, [(xs[1]+0.9, y2), (3.92, y2), (3.92, ym-0.3), (xs[2]-0.8, ym-0.3)])
arr(ax, [(xs[2]+0.8, ym+0.3), (5.78, ym+0.3), (5.78, y1), (xs[3]-0.85, y1)])
arr(ax, [(xs[2]+0.8, ym-0.3), (5.78, ym-0.3), (5.78, y2), (xs[3]-0.85, y2)])
ax.text(6.75, ym, 'stratified split, seed 42', fontsize=BF-0.4, ha='center', va='center', style='italic', color='#555555', bbox=dict(fc='white', ec='none', pad=0.2))
arr(ax, [(xs[2], ym-0.95), (xs[2], y3+0.475)], 'sample', (xs[2]+0.4, (ym-0.95+y3+0.475)/2))
arr(ax, [(xs[3]+0.85, y1), (xs[4]-0.9, y1)])
arr(ax, [(xs[4], y1-0.65), (xs[4], y2+0.65)])
arr(ax, [(xs[3]+0.85, y2), (xs[4]-0.9, y2)])
arr(ax, [(xs[4]+0.9, y2), (xs[5]-0.95, y2)])
arr(ax, [(xs[5], y2+0.65), (xs[5], y1-0.5)])
arr(ax, [(xs[5], y3+0.475), (xs[5], y2-0.65)])
save(fig, 'data_flowchart')
print('ok')
