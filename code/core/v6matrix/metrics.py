import math
import numpy as np


def score(mse,mae,base_mse,base_mae):
    mse,mae=np.asarray(mse,float),np.asarray(mae,float)
    bm,ba=np.asarray(base_mse,float),np.asarray(base_mae,float)
    if mse.ndim!=1 or len(mse)==0 or mae.shape!=mse.shape:raise ValueError('Invalid origin errors')
    if not np.isfinite(mse).all() or not np.isfinite(mae).all() or (mse<0).any():raise ValueError('Nonfinite/negative errors')
    def delta(x,b):return float(100*(x/b-1)) if b>0 else (0. if x==0 else None)
    count=max(1,math.ceil(len(mse)*.1))
    return dict(mse=float(mse.mean()),mae=float(mae.mean()),delta_mse_pct=delta(mse.mean(),bm.mean()),
        delta_mae_pct=delta(mae.mean(),ba.mean()),win_rate=float((mse<bm).mean()),
        degradation_rate=float((mse>1.05*bm).mean()),worst_10pct_mse=float(np.partition(mse,len(mse)-count)[-count:].mean()),n_test_origins=len(mse))
