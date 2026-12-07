"""README 그래프 3개 생성. 모두 outputs/rerun_*.txt (경진대회 원본 월 40만 명)를 읽는다.
군집은 입회일자 방향을 고친 c_fix 기준.
사용법: python reproduce/rerun.py ... 로 outputs 를 만든 뒤 python reproduce/make_charts.py"""
import os, re, ast
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def rerun_out(month):
    return open(os.path.join(HERE, 'outputs', f'rerun_{month}.txt'), encoding='utf-8-sig').read()


def dict_after(text, label):  # "label {...}" 한 줄의 딕셔너리
    return ast.literal_eval(re.search(rf'^{re.escape(label)} (\{{.*\}})\s*$', text, re.M).group(1))


from matplotlib import font_manager
_have = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((f for f in ['Malgun Gothic', 'AppleGothic', 'NanumGothic'] if f in _have), 'DejaVu Sans')  # OS별 한글 글꼴
plt.rcParams.update({'font.family': KFONT, 'axes.unicode_minus': False,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999999', 'text.color': '#191919',
                     'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666'})
HI, LO, INK = '#257de0', '#f47230', '#191919'
OUT = os.path.join(HERE, '..', 'assets')


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)


# 1. 군집별 연체 회원 비율 (rerun_*.txt [군집별 연체] c_fix)
MONTHS = ['201807', '201808', '201812']
months = [f'{m[:4]}.{m[4:]}' for m in MONTHS]
dq_by_cluster = [dict_after(rerun_out(m).split('[군집별 연체]')[1], 'c_fix')['회원여부_연체'] for m in MONTHS]
hi = [d['고'] * 100 for d in dq_by_cluster]; lo = [d['저'] * 100 for d in dq_by_cluster]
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

# 2. 1순위 쇼핑 업종 비중 (rerun_201807.txt [_1순위쇼핑업종, c_fix], 업종 값이 있는 고객 기준)
blk = rerun_out('201807').split('[_1순위쇼핑업종, c_fix]')[1].split(chr(10) + '[')[0]
chi2, V = re.search(r'chi2=([\d.]+).*?V=([\d.]+)', blk).groups()
rows = sorted(((m[0], float(m[1]), float(m[2])) for m in re.findall(r'^(\S+)\s+([\d.]+)\s+([\d.]+)\s*$', blk, re.M)),
              key=lambda r: -r[1])
cats = [r[0] for r in rows]; hs = [r[1] for r in rows]; ls = [r[2] for r in rows]
fig, ax = plt.subplots(figsize=(6, 4))
y = range(len(cats)); h = 0.38
for off, vals, c, lab in [(-h / 2, hs, HI, '고신용 군집'), (h / 2, ls, LO, '저신용 군집')]:
    bars = ax.barh([i + off for i in y], vals, h * 0.92, color=c, label=lab)
    ax.bar_label(bars, labels=[f'{v:.1f}%' if v >= 5 else '' for v in vals], padding=3, fontsize=8, color=INK)
ax.set_yticks(list(y), cats); ax.invert_yaxis(); ax.set_xlabel('비중 (%)'); ax.set_xlim(0, 55)
ax.grid(axis='x', color='#eeeeee'); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='lower right')
ax.set_title(f'1순위 쇼핑 업종 비중 (2018.07, V={float(V):.3f})', loc='left', fontsize=12, color=INK)
save(fig, 'top1_shopping_share.png')

# 3. Segment별 연체 비율 vs 쇼핑 이용금액 중앙값 (rerun_201807.txt) — 두 축 대신 두 패널
seg = ['A', 'B', 'C', 'D', 'E']
t = rerun_out('201807')
block = t.split('[Segment별 연체]')[1]
dq = [float(re.search(rf'^{s}\s+([\d.]+)', block, re.M).group(1)) * 100 for s in seg]
dq = [round(v, 2) for v in dq]  # 0.0185*100 = 1.8499.. 부동소수 오차 보정 (1.85 → 1.9%)
med = dict_after(t, 'Segment별 쇼핑총액 중앙값')
shop = [int(med[s]) for s in seg]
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
