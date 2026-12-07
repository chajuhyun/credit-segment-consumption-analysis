"""원본 parquet 한 달치(40만 명)로 발표 당시 파이프라인 재실행 + 당시 확인하지 않은 항목 점검.
사용법: python rerun.py <train 폴더> <YYYYMM>
쇼핑·TM 비교는 원래 군집(c_orig)과 입회일자 방향을 고친 군집(c_fix) 둘 다 출력한다."""
import sys, glob
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

root, month = sys.argv[1], sys.argv[2]
cols = {
    '1.': ['ID', 'Segment', '입회일자_신용', '입회경과개월수_신용', '회원여부_연체'],
    '2.': ['ID', '월상환론한도금액'],
    '3.': ['ID', '이용금액_일시불_R12M', '이용금액_체크_R12M', '정상청구원금_B5M',
           '연속무실적개월수_기본_24M_카드', '연속유실적개월수_기본_24M_카드',
           '_1순위쇼핑업종', '_2순위쇼핑업종', '_3순위쇼핑업종',
           '쇼핑_도소매_이용금액', '쇼핑_백화점_이용금액', '쇼핑_마트_이용금액', '쇼핑_슈퍼마켓_이용금액',
           '쇼핑_편의점_이용금액', '쇼핑_아울렛_이용금액', '쇼핑_온라인_이용금액', '쇼핑_기타_이용금액'],
    '5.': ['ID', '연체잔액_B0M', '최종연체개월수_R15M'],
    '7.': ['ID', '컨택건수_이용유도_TM_R6M'],
}
df = None
for pre, c in cols.items():
    f = glob.glob(f'{root}/{pre}*/{month}_train_*.parquet')[0]
    t = pd.read_parquet(f, columns=c)
    df = t if df is None else df.merge(t, on='ID')
N = len(df)
print('rows', N)

# 1. Segment 분포
seg = df['Segment'].value_counts().sort_index()
print('\n[Segment]'); print(pd.DataFrame({'n': seg, 'pct': (seg / N * 100).round(2)}))

# Segment별 연체 지표 (Segment = 신용 서열 전제 확인)
df['연체있음'] = (df['연체잔액_B0M'] > 0).astype(int)
print('\n[Segment별 연체]')
print(df.groupby('Segment').agg(회원여부_연체=('회원여부_연체', 'mean'), 연체잔액있음=('연체있음', 'mean'),
                                무실적=('연속무실적개월수_기본_24M_카드', 'mean'),
                                유실적=('연속유실적개월수_기본_24M_카드', 'mean')).round(4))

# 2. 발표 당시 파이프라인 재현
F = ['정상청구원금_B5M', '이용금액_일시불_R12M', '이용금액_체크_R12M', '월상환론한도금액', '입회일자_신용']
W = {'정상청구원금_B5M': .3, '월상환론한도금액': .3, '이용금액_일시불_R12M': .2, '이용금액_체크_R12M': .1}

def cluster(frame, date_col, date_sign=1):
    x = frame[list(W) + [date_col]].astype(float).fillna(0)
    s = pd.DataFrame(MinMaxScaler().fit_transform(x), columns=x.columns)
    score = sum(w * s[k] for k, w in W.items()) + 0.1 * date_sign * s[date_col]
    lab = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(score.to_frame())
    hi = pd.Series(score.values).groupby(lab).mean().idxmax()
    return np.where(lab == hi, '고', '저'), score

df['c_orig'], df['score_orig'] = cluster(df, '입회일자_신용')
df['c_fix'], df['score_fix'] = cluster(df, '입회경과개월수_신용')
for c in ['c_orig', 'c_fix']:
    print(f'\n[{c}] 크기', df[c].value_counts().to_dict())
    print(pd.crosstab(df['Segment'], df[c]))
print('\n원래 vs 수정 군집 일치율', (df['c_orig'] == df['c_fix']).mean().round(4))

# 군집 평균 (노트북 값과 비교용)
print('\n[군집 평균, 원래]'); print(df.groupby('c_orig')[F].mean().round(0).T)

# Cohen's d
def d(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp

def rb(a, b):  # Mann-Whitney에 맞는 효과크기 (rank-biserial, a가 크면 +)
    return 2 * mannwhitneyu(a, b).statistic / (len(a) * len(b)) - 1
print('\n[Cohen d, 원래 군집]  (입회일자는 YYYYMMDD 정수라 입회경과개월수로도 함께 계산)')
for f in F + ['입회경과개월수_신용']:
    print(f, round(d(df.loc[df.c_orig == '고', f].astype(float), df.loc[df.c_orig == '저', f].astype(float)), 3))

# 실루엣: KMeans 입력과 같은 1차원 신용유사점수 기준 (표본 3,000명, 전체는 메모리 부족)
rng = np.random.RandomState(0); idx = rng.choice(N, 3000, replace=False)
print('\nsilhouette 원래(1차원 점수 기준)', round(silhouette_score(df['score_orig'].values[idx].reshape(-1, 1), df['c_orig'].values[idx]), 3))
X5 = MinMaxScaler().fit_transform(df[F].astype(float).fillna(0).values[idx])
print('silhouette 원래(입력 변수 5개 MinMax 공간 기준)', round(silhouette_score(X5, df['c_orig'].values[idx]), 3))

# 월상환론 단독 군집과 일치율
m = df['월상환론한도금액'].astype(float).fillna(0).values.reshape(-1, 1)
lab = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(MinMaxScaler().fit_transform(m))
hi = pd.Series(m.ravel()).groupby(lab).mean().idxmax()
only = np.where(lab == hi, '고', '저')
print('월상환론 단독 군집 크기', pd.Series(only).value_counts().to_dict(), '원래 군집과 일치율', round((only == df['c_orig'].values).mean(), 4))
print('월상환론 0인 비율', round((m.ravel() == 0).mean(), 4), '/ 원래 저군집 중 0 비율', round((df.loc[df.c_orig == '저', '월상환론한도금액'] == 0).mean(), 4))

# 3. 외부 검증: 군집별 연체
print('\n[군집별 연체]')
for c in ['c_orig', 'c_fix']:
    print(c, df.groupby(c)[['회원여부_연체', '연체있음']].mean().round(4).to_dict())

# 4. 쇼핑 업종 구성 (1~3순위, 8개 전체)
def v(ct):
    chi2, p, dof, _ = chi2_contingency(ct); return chi2, p, dof, np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
print('\n[1순위 쇼핑업종 결측률] (crosstab은 결측을 빼고 비율을 계산하므로 군집별 결측 편향 확인)')
for c in ['c_orig', 'c_fix']:
    print(c, df['_1순위쇼핑업종'].isna().groupby(df[c]).mean().round(4).to_dict())
for c in ['c_orig', 'c_fix']:
    for r in ['_1순위쇼핑업종', '_2순위쇼핑업종', '_3순위쇼핑업종']:
        ct = pd.crosstab(df[r], df[c]); chi2, p, dof, vv = v(ct)
        print(f'\n[{r}, {c}] chi2={chi2:.1f} p={p:.2e} dof={dof} V={vv:.3f}')
        print((ct / ct.sum() * 100).round(1))

# 5. 쇼핑 '양' 검정
shop = [c for c in df.columns if c.startswith('쇼핑_')]
df['쇼핑총액'] = df[shop].sum(axis=1)
for c in ['c_orig', 'c_fix']:
    a, b = df.loc[df[c] == '고', '쇼핑총액'], df.loc[df[c] == '저', '쇼핑총액']
    print(f'\n[쇼핑총액, {c}] 고 평균/중앙', round(a.mean()), a.median(), '저', round(b.mean()), b.median(),
          'MWU p', mannwhitneyu(a, b).pvalue, 'd', round(d(a, b), 3), 'rank-biserial', round(rb(a, b), 3))
rank = df['Segment'].map({'A': 5, 'B': 4, 'C': 3, 'D': 2, 'E': 1})
print('Segment별 쇼핑총액 중앙값', df.groupby('Segment')['쇼핑총액'].median().to_dict())
print('Spearman(Segment 서열, 쇼핑총액)', spearmanr(rank, df['쇼핑총액']))

# 6. TM
for c in ['c_orig', 'c_fix']:
    a, b = df.loc[df[c] == '고', '컨택건수_이용유도_TM_R6M'], df.loc[df[c] == '저', '컨택건수_이용유도_TM_R6M']
    print(f'\n[TM, {c}] 고', round(a.mean(), 3), a.median(), '저', round(b.mean(), 3), b.median(), 'MWU p', mannwhitneyu(a, b).pvalue, 'd', round(d(a, b), 3))
print('Segment별 TM 평균', df.groupby('Segment')['컨택건수_이용유도_TM_R6M'].mean().round(3).to_dict())

# 7. 순환성 점검: 군집 점수의 60%가 소비 금액이라 "쇼핑을 더 많이 한다"가 당연할 수 있음.
#    소비 변수가 없는 '월상환론 한도 단독' 군집(only)으로 연체·쇼핑을 다시 비교한다.
df['c_only'] = only
print('\n[순환성 점검: 월상환론 한도 단독 군집]')
print('연체', df.groupby('c_only')['회원여부_연체'].mean().round(4).to_dict())
a, b = df.loc[df.c_only == '고', '쇼핑총액'], df.loc[df.c_only == '저', '쇼핑총액']
print('[쇼핑총액, c_only] 고 평균/중앙', round(a.mean()), a.median(), '저', round(b.mean()), b.median(),
      'MWU p', mannwhitneyu(a, b).pvalue, 'd', round(d(a, b), 3), 'rank-biserial', round(rb(a, b), 3))
ct = pd.crosstab(df['_1순위쇼핑업종'], df['c_only']); chi2, p, dof, vv = v(ct)
print(f'[_1순위쇼핑업종, c_only] chi2={chi2:.1f} p={p:.2e} V={vv:.3f}')
print((ct / ct.sum() * 100).round(1))

# 8. 스케일링 민감도: 금액 변수가 크게 치우쳐 MinMax에서는 월상환론 한도가 점수를 좌우함.
#    log1p 변환 뒤 같은 가중치로 다시 군집(c_log)을 만들어 결론이 유지되는지 본다. (음수 금액은 0으로 자름)
x = df[list(W) + ['입회경과개월수_신용']].astype(float).fillna(0).clip(lower=0)
s = pd.DataFrame(MinMaxScaler().fit_transform(np.log1p(x)), columns=x.columns)
score = sum(w * s[k] for k, w in W.items()) + 0.1 * s['입회경과개월수_신용']
lab = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(score.to_frame())
df['c_log'] = np.where(lab == pd.Series(score.values).groupby(lab).mean().idxmax(), '고', '저')
print('\n[스케일링 민감도: log1p 후 군집 c_log]')
print('크기', df['c_log'].value_counts().to_dict(), 'c_fix와 일치율', round((df['c_log'] == df['c_fix']).mean(), 4))
print('저군집 중 월상환론 0 비율', round((df.loc[df.c_log == '저', '월상환론한도금액'] == 0).mean(), 4),
      '/ 고군집 중 Segment E 비율', round((df.loc[df.c_log == '고', 'Segment'] == 'E').mean(), 4))
print('연체', df.groupby('c_log')['회원여부_연체'].mean().round(4).to_dict())
a, b = df.loc[df.c_log == '고', '쇼핑총액'], df.loc[df.c_log == '저', '쇼핑총액']
print('[쇼핑총액, c_log] 고 중앙', a.median(), '저', b.median(), 'rank-biserial', round(rb(a, b), 3))
ct = pd.crosstab(df['_1순위쇼핑업종'], df['c_log']); chi2, p, dof, vv = v(ct)
print(f'[_1순위쇼핑업종, c_log] chi2={chi2:.1f} p={p:.2e} V={vv:.3f}')
print((ct / ct.sum() * 100).round(1))
