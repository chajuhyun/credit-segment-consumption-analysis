"""README 그래프 3개 생성. 수치는 outputs/rerun_*.txt 와 노트북 출력값에서 옮김."""
import os
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999999', 'text.color': '#191919',
                     'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666'})
HI, LO, INK = '#257de0', '#f47230', '#191919'
OUT = os.path.join(os.path.dirname(__file__), '..', 'assets')


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)


# 1. 군집별 연체 회원 비율 (원본 parquet, rerun_*.txt [군집별 연체] c_orig)
months = ['2018.07', '2018.08', '2018.12']
hi, lo = [0.66, 0.47, 0.41], [3.44, 3.01, 3.07]
fig, ax = plt.subplots(figsize=(6, 4))
x = range(len(months)); w = 0.36
for off, vals, c, lab in [(-w / 2, hi, HI, '고신용 군집'), (w / 2, lo, LO, '저신용 군집')]:
    bars = ax.bar([i + off for i in x], vals, w * 0.92, color=c, label=lab)
    ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9, color=INK)
ax.set_xticks(list(x), months); ax.set_ylabel('연체 회원 비율 (%)'); ax.set_ylim(0, 4)
ax.grid(axis='y', color='#eeeeee'); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper right')
ax.set_title('군집별 연체 회원 비율 (원본 월 40만 명)', loc='left', fontsize=12, color=INK)
save(fig, 'delinquency_by_cluster.png')

# 2. 1순위 쇼핑 업종 비중 (노트북 70,560명, 업종별 고객 수)
cats = ['온라인', '도소매', '마트', '슈퍼마켓', '편의점', '백화점', '쇼핑기타', '아울렛']
hc = [11575, 6019, 3711, 1626, 796, 278, 135, 44]
lc = [7830, 6163, 2709, 1400, 666, 209, 124, 30]
hs = [v / sum(hc) * 100 for v in hc]; ls = [v / sum(lc) * 100 for v in lc]
fig, ax = plt.subplots(figsize=(6, 4))
y = range(len(cats)); h = 0.38
for off, vals, c, lab in [(-h / 2, hs, HI, '고신용 군집'), (h / 2, ls, LO, '저신용 군집')]:
    bars = ax.barh([i + off for i in y], vals, h * 0.92, color=c, label=lab)
    ax.bar_label(bars, labels=[f'{v:.1f}%' if v >= 5 else '' for v in vals], padding=3, fontsize=8, color=INK)
ax.set_yticks(list(y), cats); ax.invert_yaxis(); ax.set_xlabel('비중 (%)'); ax.set_xlim(0, 55)
ax.grid(axis='x', color='#eeeeee'); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='lower right')
ax.set_title('1순위 쇼핑 업종 비중 (χ²=337.3, V=0.088)', loc='left', fontsize=12, color=INK)
save(fig, 'top1_shopping_share.png')

# 3. Segment별 연체 비율 vs 쇼핑 이용금액 중앙값 (rerun_201807.txt) — 두 축 대신 두 패널
seg = ['A', 'B', 'C', 'D', 'E']
dq = [1.85, 4.17, 2.89, 3.05, 1.85]
shop = [16867, 20829, 7874, 5128, 809]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
b = a1.bar(seg, dq, 0.6, color=LO)
a1.bar_label(b, fmt='%.1f%%', padding=3, fontsize=9, color=INK)
a1.set_ylim(0, 5.2); a1.set_title('연체 회원 비율 (%)', loc='left', fontsize=11, color=INK)
a1.annotate('B는 24명', (1.32, 4.25), fontsize=8, color='#666666')
b = a2.bar(seg, shop, 0.6, color=HI)
a2.bar_label(b, labels=[f'{v:,}' for v in shop], padding=3, fontsize=9, color=INK)
a2.set_ylim(0, 24000); a2.set_title('쇼핑 이용금액 중앙값', loc='left', fontsize=11, color=INK)
for a in (a1, a2):
    a.grid(axis='y', color='#eeeeee'); a.set_axisbelow(True); a.set_xlabel('Segment')
fig.suptitle('Segment는 연체 서열보다 이용 실적 서열에 가깝다 (2018.07)', x=0.01, ha='left', fontsize=12, color=INK)
fig.tight_layout()
save(fig, 'segment_delinquency_vs_shopping.png')
print('ok')
