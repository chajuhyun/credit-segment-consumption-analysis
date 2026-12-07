"""STEP 6 군집 특성 확인의 구간화 비교: pd.cut(bins=4, 등간격) vs pd.qcut(q=4, 분위수).
발표 당시 군집(rerun.py의 c_orig, 입회일자 그대로)을 다시 만들어 사후 구간화 방식만 바꿔 비교한다.
사용법: python qcut_rerun.py <train 폴더> <YYYYMM>"""
import sys, glob
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

root, month = sys.argv[1], sys.argv[2]
cols = {'1.': ['ID', '입회일자_신용'], '2.': ['ID', '월상환론한도금액'],
        '3.': ['ID', '이용금액_일시불_R12M', '이용금액_체크_R12M', '정상청구원금_B5M']}
df = None
for pre, c in cols.items():
    t = pd.read_parquet(glob.glob(f'{root}/{pre}*/{month}_train_*.parquet')[0], columns=c)
    df = t if df is None else df.merge(t, on='ID')

W = {'정상청구원금_B5M': .3, '월상환론한도금액': .3, '이용금액_일시불_R12M': .2, '이용금액_체크_R12M': .1, '입회일자_신용': .1}
x = df[list(W)].astype(float).fillna(0)
s = pd.DataFrame(MinMaxScaler().fit_transform(x), columns=x.columns)
score = sum(w * s[k] for k, w in W.items())
lab = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(score.to_frame())
g = np.where(lab == pd.Series(score.values).groupby(lab).mean().idxmax(), '고', '저')

def test(b):
    ct = pd.crosstab(b, g); chi2, p, _, _ = chi2_contingency(ct)
    return chi2, p, np.sqrt(chi2 / ct.values.sum()), ct.shape[0], ct.sum(axis=1).max() / ct.values.sum()

print(month, len(df))
for f in W:
    v = df[f].astype(float).fillna(0)
    c = test(pd.cut(v, bins=4, labels=False))
    q = test(pd.qcut(v, q=4, labels=False, duplicates='drop'))  # 0이 많으면 구간이 합쳐져 4개보다 적어짐
    print(f"{f}: cut chi2={c[0]:.0f} V={c[2]:.3f} 구간{c[3]} 최대구간비율={c[4]:.3f} | qcut chi2={q[0]:.0f} V={q[2]:.3f} 구간{q[3]} 최대구간비율={q[4]:.3f}")
