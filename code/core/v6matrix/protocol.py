from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
VERSION='trainF_valhalves_3seed_v1'
SEEDS=(2024,2025,2026)
MODELS=('DLinear','PatchTST','TimesNet','TimeXer')
HORIZONS=(96,192,336,720)
DATASETS={
 'ETTh1':dict(path='ETT-small/ETTh1.csv',variables=7,day=24,freq='h'),
 'ETTh2':dict(path='ETT-small/ETTh2.csv',variables=7,day=24,freq='h'),
 'ETTm1':dict(path='ETT-small/ETTm1.csv',variables=7,day=96,freq='t'),
 'ETTm2':dict(path='ETT-small/ETTm2.csv',variables=7,day=96,freq='t'),
 'Weather':dict(path='weather/weather.csv',variables=21,day=144,freq='t'),
 'Electricity':dict(path='electricity/Electricity.csv',variables=321,day=24,freq='h')}
ALPHAS=(.1,1.,10.)
KAPPAS=(.25,.5,1.,2.,4.)
BUDGETS=(.005,.01,.02,.04,.08,.16)
MAIN=('Base','EMA Bias','Offline Ridge','Shared V6')
ABLATIONS=('V6-Raw','V6-Fixed','V6-Stage1 Only','V6 w/o Cluster Sandwich','V6-Full')


def protocol(dataset,horizon,rows):
    if horizon not in HORIZONS:raise ValueError('Unsupported horizon')
    if dataset.startswith('ETTh'):train,val,end=8640,11520,14400
    elif dataset.startswith('ETTm'):train,val,end=34560,46080,57600
    else:train,val,end=int(rows*.7),rows-int(rows*.2),rows
    if rows<end:raise ValueError('Dataset shorter than strict evaluation boundary')
    mid=train+(val-train)//2;s=DATASETS[dataset]
    p=dict(version=VERSION,dataset=dataset,horizon=horizon,rows=rows,end=end,channels=s['variables'],
        day=s['day'],freq=s['freq'],seq_len=96,label_len=48,fit=[0,train],calibration=[train,mid],
        policy=[mid,val],test=[val,end],train_end=train,anchor=96,stride=5,window=28*s['day'],refresh=max(1,s['day']//4))
    for name in ['fit','calibration','policy','test']:
        if not len(origins(p,name)):raise ValueError('Empty complete-origin segment: '+name)
    return p


def origins(proto,segment):
    lo,hi=proto[segment];h=proto['horizon']
    x=np.arange(max(proto['seq_len'],lo),hi-h+1,dtype=np.int64)
    if segment in ['calibration','policy']:x=x[(x-proto['anchor'])%5==0]
    return x


def tasks():
    return [dict(dataset=d,backbone=m,horizon=h,seed=s,task_id=f'{d}__{m}__H{h}__s{s}')
            for d in DATASETS for m in MODELS for h in HORIZONS for s in SEEDS]


def needs_ablation(t):return t['dataset'] in ['ETTh1','ETTm2','Weather','Electricity'] and t['backbone'] in ['DLinear','TimeXer']


def task_dir(root,t):return Path(root)/'tasks'/t['dataset']/t['backbone']/f"H{t['horizon']}"/f"seed{t['seed']}"


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        offset=0;released=0;large=Path(path).stat().st_size>256*2**20
        for block in iter(lambda:f.read(8*2**20),b''):
            h.update(block);offset+=len(block)
            if large and hasattr(os,'posix_fadvise') and offset-released>=64*2**20:
                os.posix_fadvise(f.fileno(),released,offset-released,os.POSIX_FADV_DONTNEED);released=offset
    return h.hexdigest()


def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
