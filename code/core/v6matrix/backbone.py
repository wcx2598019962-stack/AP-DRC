"""Train-only epoch selection, full-Train refit, one complete frozen cache."""
from __future__ import annotations
import argparse
import ast
import importlib
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from v6matrix import protocol as S

TSL=S.ROOT/'vendor/Time-Series-Library'


def vendor_path():
    if str(TSL) not in sys.path:sys.path.insert(0,str(TSL))


def defaults():
    tree=ast.parse((TSL/'run.py').read_text(encoding='utf-8'))
    main=next(n for n in tree.body if isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")
    body=[n for n in main.body if (isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='parser')
          or (isinstance(n,ast.Expr) and 'add_argument' in ast.unparse(n))]
    scope={'argparse':argparse};exec(compile(ast.Module(body=body,type_ignores=[]),'TSL_defaults','exec'),scope)
    return vars(scope['parser'].parse_args(['--task_name','long_term_forecast','--is_training','1','--model_id','matrix','--model','DLinear','--data','ETTh1']))


def arguments(task,proto):
    from v6x.spec import official_table,resolve_flags,NUMERIC
    d=defaults();table,sources=official_table(TSL)
    flags,source=resolve_flags(table,sources,task['dataset'],task['backbone'],task['horizon'])
    for k,v in flags.items():
        if k not in d:continue
        if k in NUMERIC:
            try:v=float(v) if '.' in str(v) else int(v)
            except ValueError:continue
        d[k]=v
    d.update(model=task['backbone'],task_name='long_term_forecast',seq_len=96,label_len=48,pred_len=task['horizon'],
        enc_in=proto['channels'],dec_in=proto['channels'],c_out=proto['channels'],features='M',target='OT',
        freq=proto['freq'],num_workers=0,use_amp=False,use_gpu=True,augmentation_ratio=0,seed=task['seed'])
    return SimpleNamespace(**d),dict(source=source,applied_flags=flags)


def read_series(task,data_root):
    entry=S.DATASETS[task['dataset']];path=Path(data_root)/entry['path']
    with path.open('rb') as f:rows=sum(1 for _ in f)-1
    proto=S.protocol(task['dataset'],task['horizon'],rows)
    frame=pd.read_csv(path,nrows=proto['end'])
    cols=[c for c in frame.columns if c not in ['date','OT']]
    if 'OT' in frame:cols.append('OT')
    raw=frame[cols].to_numpy(dtype=np.float64)
    if raw.shape[1]!=proto['channels'] or not np.isfinite(raw).all():raise ValueError('Unexpected channels or nonfinite input')
    dates=pd.to_datetime(frame['date'])
    step=86400/proto['day'];diff=np.diff(dates.astype('int64').to_numpy())/1e9
    if dates.isna().any():raise ValueError('Unparseable timestamp')
    irregular=diff!=step
    if irregular.any():
        # The supplied standard Weather file has one duplicate and a missing-time gap.
        # Keep its benchmark row order/count/values; D=144 remains the nominal cadence.
        positive=diff[diff>0]
        if task['dataset']!='Weather' or (diff<0).any() or not len(positive) or np.median(positive)!=step:
            raise ValueError('Unexpected timestamp cadence')
    timestamp_audit=dict(nominal_step_seconds=step,irregular_intervals=int(irregular.sum()),
        duplicate_intervals=int((diff==0).sum()),gap_intervals=int((diff>step).sum()),
        original_rows_preserved=True,resampling=False,sorting=False)
    vendor_path();from utils.timefeatures import time_features
    stamp=time_features(pd.DatetimeIndex(dates),freq=proto['freq']).T.astype(np.float32)
    mean=raw[:proto['train_end']].mean(0);sd=raw[:proto['train_end']].std(0);sd=np.where(sd>1e-12,sd,1.)
    data=((raw-mean)/sd).astype(np.float32)
    return proto,raw,data,stamp,dict(mean=mean,scale=sd,columns=cols,csv_sha256=S.digest(path),timestamp_audit=timestamp_audit)


def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False


class Windows:
    def __init__(self,data,stamp,ids,h):self.data,self.stamp,self.ids,self.h=data,stamp,np.asarray(ids),h
    def __len__(self):return len(self.ids)
    def __getitem__(self,index):
        t=int(self.ids[index]);h=self.h
        return tuple(np.array(x,dtype=np.float32,copy=True) for x in [self.data[t-96:t],self.data[t:t+h],
              self.stamp[t-96:t],self.stamp[t-48:t+h],self.data[t-48:t]])


def forward(model,args,batch,device):
    import torch
    x,y,xm,ym,tail=[v.float().to(device) for v in batch]
    dec=torch.cat([tail,torch.zeros((len(x),args.pred_len,args.enc_in),device=device)],1)
    pred=model(x,xm,dec,ym)
    if isinstance(pred,tuple):pred=pred[0]
    pred=pred[:,-args.pred_len:,:]
    if pred.shape!=y.shape:raise ValueError(f'Backbone output {pred.shape} != truth {y.shape}')
    return pred,y


def build(args,device):
    vendor_path()
    return importlib.import_module('models.'+args.model).Model(args).float().to(device)


def fit_and_cache(task,proto,raw,data,stamp,out,meta,audit,before_export=lambda model,device:None):
    import torch
    from torch.utils.data import DataLoader
    from utils.tools import adjust_learning_rate
    args,args_meta=arguments(task,proto);device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    S.write_json(out/'ARGS.json',dict(arguments=vars(args),source=args_meta))
    saved=out/'BACKBONE.json'
    if saved.exists():
        rec=S.read_json(saved)
        if rec['protocol_version']!=S.VERSION or rec['checkpoint_sha256']!=S.digest(out/'backbone.pth') or rec['data_sha256']!=meta['csv_sha256']:
            raise RuntimeError('Existing new-protocol checkpoint identity mismatch')
        seed_all(task['seed']);model=build(args,device)
        model.load_state_dict(torch.load(out/'backbone.pth',map_location=device,weights_only=True));model.eval()
        if not (out/'SCALER.npz').exists():np.savez(out/'SCALER.npz',mean=meta['mean'],scale=meta['scale'])
        export_cache(model,args,data,stamp,proto,out,audit,device,before_export)
        return
    end,h=proto['train_end'],proto['horizon'];inner=int(end*.8)
    train_ids=np.arange(96,inner-h+1);cv_ids=np.arange(inner,end-h+1)
    if not len(train_ids) or not len(cv_ids):raise ValueError('Inner Train split too short')
    cv_mean=raw[:inner].mean(0);cv_sd=raw[:inner].std(0);cv_sd=np.where(cv_sd>1e-12,cv_sd,1.)
    inner_data=((raw[:end]-cv_mean)/cv_sd).astype(np.float32)
    seed_all(task['seed']);model=build(args,device)
    def loader(values,ids,shuffle):return DataLoader(Windows(values,stamp,ids,h),batch_size=int(args.batch_size),shuffle=shuffle,num_workers=0,drop_last=False)
    best,best_epoch,bad=float('inf'),1,0
    with audit.stage('backbone_train_inner_epoch_selection'):
        train=loader(inner_data,train_ids,True);val=loader(inner_data,cv_ids,False)
        optim=torch.optim.Adam(model.parameters(),lr=float(args.learning_rate))
        for ep in range(1,int(args.train_epochs)+1):
            start=time.perf_counter();model.train();loss_sum=0.;count=0
            for batch in train:
                optim.zero_grad(set_to_none=True);pred,y=forward(model,args,batch,device)
                loss=torch.mean((pred-y)**2)
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                loss.backward();optim.step();loss_sum+=float(loss.detach())*len(y);count+=len(y)
            model.eval();vsum=0.;vcount=0
            with torch.no_grad():
                for batch in val:
                    pred,y=forward(model,args,batch,device);vsum+=float(torch.sum((pred-y)**2));vcount+=y.numel()
            value=vsum/vcount
            print(f'INNER epoch={ep} train_mse={loss_sum/count:.8f} val_mse={value:.8f} seconds={time.perf_counter()-start:.3f}',flush=True)
            if value<best:best,best_epoch,bad=value,ep,0
            else:bad+=1
            adjust_learning_rate(optim,ep+1,args)
            if bad>=int(args.patience):break
        del model,optim,train,val,inner_data,pred,y,loss,batch
        if device.type=='cuda':torch.cuda.empty_cache()
    # Fresh initialization and independent scaler, no warm start from the inner fit.
    seed_all(task['seed']);model=build(args,device)
    with audit.stage('backbone_full_train_refit'):
        train=loader(data,np.arange(96,end-h+1),True)
        optim=torch.optim.Adam(model.parameters(),lr=float(args.learning_rate))
        for ep in range(1,best_epoch+1):
            start=time.perf_counter();model.train();total=0.;count=0
            for batch in train:
                optim.zero_grad(set_to_none=True);pred,y=forward(model,args,batch,device);loss=torch.mean((pred-y)**2)
                if not torch.isfinite(loss):raise ValueError('Nonfinite full-Train loss')
                loss.backward();optim.step();total+=float(loss.detach())*len(y);count+=len(y)
            print(f'REFIT epoch={ep}/{best_epoch} mse={total/count:.8f} seconds={time.perf_counter()-start:.3f}',flush=True)
            adjust_learning_rate(optim,ep+1,args)
        model.eval();torch.save(model.state_dict(),out/'backbone.pth')
        S.write_json(out/'BACKBONE.json',dict(protocol_version=S.VERSION,best_epoch=best_epoch,cv_mse=best,
            checkpoint_sha256=S.digest(out/'backbone.pth'),data_sha256=meta['csv_sha256'],
            scaler_fit=[0,end],inner_train=[0,inner],inner_validation=[inner,end],test_access_during_training=0,
            full_train_complete_origin_count=end-h-96+1,timestamp_audit=meta['timestamp_audit']))
        del optim,train,pred,y,loss,batch
    np.save(out/'normalized_series.npy',data);np.savez(out/'SCALER.npz',mean=meta['mean'],scale=meta['scale'])
    export_cache(model,args,data,stamp,proto,out,audit,device,before_export)


def export_cache(model,args,data,stamp,proto,out,audit,device,before_export):
    import torch
    from torch.utils.data import DataLoader
    h=proto['horizon']
    if not (out/'normalized_series.npy').exists():np.save(out/'normalized_series.npy',data)
    cache_dir=before_export(model,device) or out
    cache_dir.mkdir(parents=True,exist_ok=True)
    ids=np.arange(96,proto['end']-h+1)
    with audit.stage('frozen_backbone_complete_prediction_cache'):
        from numpy.lib.format import open_memmap
        path=cache_dir/'prediction_cache.npy';partial=cache_dir/'prediction_cache.partial.npy'
        cache=open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(ids),h,proto['channels']))
        inference=DataLoader(Windows(data,stamp,ids,h),batch_size=int(args.batch_size),shuffle=False,num_workers=0,drop_last=False);offset=0
        with torch.no_grad():
            for batch in inference:
                pred,_=forward(model,args,batch,device);a=pred.cpu().numpy().astype(np.float32)
                if not np.isfinite(a).all():raise ValueError('Nonfinite backbone cache')
                cache[offset:offset+len(a)]=a;offset+=len(a)
                if offset%1024<len(a):
                    cache.flush()
                    if hasattr(cache._mmap,'madvise'):
                        import mmap
                        cache._mmap.madvise(mmap.MADV_DONTNEED)
                        import os
                        if hasattr(os,'posix_fadvise'):
                            with partial.open('rb') as handle:os.posix_fadvise(handle.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        cache.flush();del cache,model,inference
        partial.replace(path)
        if offset!=len(ids):raise RuntimeError('Incomplete full prediction export')
        S.write_json(out/'CACHE.json',dict(protocol_version=S.VERSION,seq_len=96,horizon=h,shape=[len(ids),h,proto['channels']],
            origins=[96,proto['end']-h+1],sha256=S.digest(path),backbone_sha256=S.digest(out/'backbone.pth'),
            **({'storage':'system'} if cache_dir!=out else {}),
            truths='normalized_series.npy 2D views; no duplicated 3D truth tensor'))
    if device.type=='cuda':torch.cuda.empty_cache()


def model_smoke():
    import torch
    vendor_path();result=[]
    for name in S.MODELS:
        for d in ['ETTh1','Weather']:
            t=dict(dataset=d,backbone=name,horizon=96,seed=2024);p=S.protocol(d,96,17420 if d=='ETTh1' else 52696)
            a,_=arguments(t,p);model=build(a,torch.device('cpu'));v=p['channels'];k=4 if p['freq']=='h' else 5
            batch=[torch.zeros(1,96,v),torch.zeros(1,96,v),torch.zeros(1,96,k),torch.zeros(1,144,k),torch.zeros(1,48,v)]
            with torch.no_grad():pred,y=forward(model,a,batch,torch.device('cpu'))
            result.append(dict(model=name,dataset=d,shape=list(pred.shape)));del model
    return result
