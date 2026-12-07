"""누수 컬럼을 뺀 상태로 LightGBM 중요도: 원본 vs SMOTE 비교 + Segment 프로파일(히트맵용) 재계산.
메모리(여유 ~1GB) 때문에: 2018.07에서 Segment 비율대로 70,560명 표본, float32, SMOTE는 원본 중요도 상위 100개 변수로.
한계: B는 표본에 4명뿐이라 SMOTE(k_neighbors=2)가 극소수 점으로 합성하고, SMOTE 직전 결측은 0으로 채웠다.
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
X = X.to_numpy(dtype="float32")  # NaN은 LightGBM이 처리, SMOTE 직전 100개 열에서만 0으로 채움
gc.collect()
print('X', X.shape)

def imp(Xm, ym, names):  # LightGBM이 한글 열 이름을 못 받아 numpy로 학습
    m = lgb.LGBMClassifier(verbose=-1, random_state=42, max_bin=63, force_col_wise=True)
    m.fit(Xm, ym)
    r = pd.Series(m.booster_.feature_importance('split'), index=names).sort_values(ascending=False)
    del m; gc.collect(); return r

orig = imp(X, y, cols)
print('\n[원본, 누수 제거] 상위 20'); print(orig.head(20).to_string())
leak = [c for c in orig.head(20).index if 'Seg' in c or 'Unnamed' in c or c == 'ID']
print('누수 컬럼 in top20:', leak)

K = 100
top = list(orig.head(K).index); top4 = top[:4]
pos = [cols.index(c) for c in top]
Xs = np.nan_to_num(np.ascontiguousarray(X[:, pos]), copy=False); del X; gc.collect()
P = pd.DataFrame(Xs[:, :4], columns=top4)
orig100 = imp(Xs, y, top)
Xr, yr = SMOTE(random_state=42, k_neighbors=2).fit_resample(Xs, y)
Xr = Xr.astype('float32', copy=False)
print('\nSMOTE 후', np.bincount(yr))
del Xs; gc.collect()
sm = imp(Xr, yr, top)
print(f'\n[원본, 상위 {K}개 변수] 상위 20'); print(orig100.head(20).to_string())
print(f'\n[SMOTE, 상위 {K}개 변수] 상위 20'); print(sm.head(20).to_string())
a, b = set(orig100.head(20).index), set(sm.head(20).index)
print('\n상위 20 겹침', len(a & b), '/ 20')
print(f'Spearman 순위상관({K}개)', round(orig100.rank().corr(sm.rank(), method='spearman'), 3))
print('원본에만:', sorted(a - b)); print('SMOTE에만:', sorted(b - a))

# 히트맵 재계산: 누수 없는 원본 중요도 상위 4개 변수의 Segment별 MinMax 평균
prof = pd.DataFrame(P.values, columns=top4).assign(Seg=list('ABCDE'[i] for i in y)).groupby('Seg').mean()
print('\n[Segment 프로파일, 원값]'); print(prof.round(1).to_string())
print('[MinMax]'); print(((prof - prof.min()) / (prof.max() - prof.min())).round(2).to_string())
