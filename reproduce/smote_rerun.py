"""누수 컬럼을 뺀 상태로 LightGBM 중요도: 원본 vs SMOTE 비교 + Segment 프로파일(히트맵용) 재계산.
메모리(여유 ~1GB) 때문에: 2018.07에서 Segment 비율대로 70,560명 표본, float32, SMOTE는 학습 세트 원본 중요도 상위 100개 변수로.
8:2 층화 분할 후 학습 세트에만 SMOTE를 적용하고, 평가 세트 macro-F1로 원본과 비교한다. 결측은 학습 세트 중앙값으로 채운다.
한계: B는 표본에 4명(학습 3명·평가 1명)뿐이라 SMOTE(k_neighbors=2)가 극소수 점으로 합성하고, B의 F1은 평가 1명으로 정해진다.
사용법: python smote_rerun.py <train 폴더> [YYYYMM, 기본 201807]"""
import sys, glob, os
import numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.parquet as pq
import lightgbm as lgb
from imblearn.over_sampling import SMOTE

root, N = sys.argv[1], 70560
month = sys.argv[2] if len(sys.argv) > 2 else '201807'
mem = pq.read_table(glob.glob(f'{root}/1.*/{month}_*.parquet')[0], columns=['ID', 'Segment']).to_pandas()
frac = N / len(mem)
ids = mem.groupby('Segment', group_keys=False).apply(lambda g: g.sample(max(1, round(len(g) * frac)), random_state=42))['ID']
idset = set(ids)
print('sample', len(ids), mem[mem.ID.isin(idset)].Segment.value_counts().to_dict())

del mem
df = None
for f in sorted(glob.glob(f'{root}/*/{month}_*.parquet')):
    parts = []
    for b in pq.ParquetFile(f).iter_batches(batch_size=10000):  # 배치 단위로 읽어 메모리 1GB 미만 유지
        p = b.to_pandas()
        p = p[p['ID'].isin(idset)]
        num = p.select_dtypes('number').columns
        p[num] = p[num].astype('float32')
        parts.append(p)
    t = pd.concat(parts, ignore_index=True); del parts
    t = t.drop(columns=[c for c in ['기준년월'] if c in t] + ([] if df is None else ['Segment'] if 'Segment' in t else []))
    df = t if df is None else df.merge(t, on='ID')
    print(os.path.basename(f), df.shape, flush=True)
print('merged', df.shape)

y = df['Segment'].map({k: i for i, k in enumerate('ABCDE')}).values
X = df.drop(columns=[c for c in df.columns if 'Seg' in c or 'ID' in c or 'Unnamed' in c])
del df
import gc
X = pd.get_dummies(X, dtype='float32')
cols = list(X.columns)
X = X.to_numpy(dtype="float32")  # NaN은 LightGBM이 처리, SMOTE 직전 100개 열에서만 학습 세트 중앙값으로 채움
gc.collect()
print('X', X.shape)

def imp(Xm, ym, names):  # LightGBM이 한글 열 이름을 못 받아 numpy로 학습
    m = lgb.LGBMClassifier(verbose=-1, random_state=42, max_bin=63, force_col_wise=True)
    m.fit(Xm, ym)
    r = pd.Series(m.booster_.feature_importance('split'), index=names).sort_values(ascending=False)
    del m; gc.collect(); return r

# 학습/평가 8:2 층화 분할을 가장 먼저 → 변수 선택·결측 대치·SMOTE 모두 학습 세트만 사용, 평가 세트는 macro-F1에만
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
ytr, yte = y[tr], y[te]
Xtr_all = X[tr]; Xte_all = X[te]; del X; gc.collect()
print('\n학습', np.bincount(ytr), '평가', np.bincount(yte))

orig = imp(Xtr_all, ytr, cols)
print('\n[원본, 누수 제거, 학습 세트] 상위 20'); print(orig.head(20).to_string())
leak = [c for c in orig.head(20).index if 'Seg' in c or 'Unnamed' in c or c == 'ID']
print('누수 컬럼 in top20:', leak)

K = 100
top = list(orig.head(K).index); top4 = top[:4]
pos = [cols.index(c) for c in top]
Xtr = np.ascontiguousarray(Xtr_all[:, pos]); Xte = np.ascontiguousarray(Xte_all[:, pos]); del Xtr_all, Xte_all; gc.collect()
P = pd.DataFrame(np.vstack([Xtr[:, :4], Xte[:, :4]]), columns=top4); yP = np.concatenate([ytr, yte])
med = np.nan_to_num(np.nanmedian(Xtr, axis=0))  # 결측은 학습 세트 중앙값으로 (0 일괄 대치 대신)
Xtr = np.where(np.isnan(Xtr), med, Xtr).astype('float32'); Xte = np.where(np.isnan(Xte), med, Xte).astype('float32')

def fit_eval(Xm, ym):
    m = lgb.LGBMClassifier(verbose=-1, random_state=42, max_bin=63, force_col_wise=True).fit(Xm, ym)
    r = pd.Series(m.booster_.feature_importance('split'), index=top).sort_values(ascending=False)
    p = m.predict(Xte)
    f = f1_score(yte, p, average='macro'), f1_score(yte, p, average=None, labels=range(5))
    del m; gc.collect(); return r, f

orig100, f_o = fit_eval(Xtr, ytr)
Xr, yr = SMOTE(random_state=42, k_neighbors=2).fit_resample(Xtr, ytr)
Xr = Xr.astype('float32', copy=False)
print('SMOTE 후 학습', np.bincount(yr))
sm, f_s = fit_eval(Xr, yr); del Xr; gc.collect()
print(f'\n[평가 세트 macro-F1] 원본 {f_o[0]:.4f} / SMOTE {f_s[0]:.4f}')
print('클래스별 F1 A~E 원본', np.round(f_o[1], 3), '/ SMOTE', np.round(f_s[1], 3))
print(f'\n[원본, 상위 {K}개 변수] 상위 20'); print(orig100.head(20).to_string())
print(f'\n[SMOTE, 상위 {K}개 변수] 상위 20'); print(sm.head(20).to_string())
a, b = set(orig100.head(20).index), set(sm.head(20).index)
print('\n상위 20 겹침', len(a & b), '/ 20')
print(f'Spearman 순위상관({K}개)', round(orig100.rank().corr(sm.rank(), method='spearman'), 3))
print('원본에만:', sorted(a - b)); print('SMOTE에만:', sorted(b - a))

# 히트맵 재계산: 누수 없는 원본 중요도 상위 4개 변수의 Segment별 MinMax 평균
prof = pd.DataFrame(P.values, columns=top4).assign(Seg=list('ABCDE'[i] for i in yP)).groupby('Seg').mean()
print('\n[Segment 프로파일, 원값]'); print(prof.round(1).to_string())
print('[MinMax]'); print(((prof - prof.min()) / (prof.max() - prof.min())).round(2).to_string())
