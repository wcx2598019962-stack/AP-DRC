"""Causal F/C/P/Test replay. No test-selected parameters, no CRC imports."""
from __future__ import annotations
import hashlib
import time
import numpy as np
from phase2_server import ridge as R
from v6x import v6 as V
from v6matrix import protocol as S


class MatureHistory:
    def __init__(self,cache):
        self.cache=cache;self.history=V.ResidualWindows(cache.H,cache.data.shape[1]);self.last_time=cache.L-1
    def tick(self,t):
        if t!=self.last_time+1:raise ValueError('History must advance without gaps')
        p=t-self.cache.H
        if p>=self.cache.L:self.history._add(self.cache.residual(p,t))
        self.last_time=t
        return self.history.value()


def feature_frames(cache,stop,neighbors):
    history=MatureHistory(cache);p=cache.protocol
    for t in range(cache.L,stop):
        stats=history.tick(t);W=cache.data[t-cache.L:t][None]
        base=cache.base(t)[None];sd,trend=V.context_stats(W);slope=V.path_slope(base)
        st=tuple(a[None] for a in stats)
        x=V.features(slice(0,p['channels']),base,W,sd,trend,slope,st,st[0].sum(2),[t],p['day'],neighbors)
        yield t,x,stats[0]
        if (t-cache.L)%256==0:cache.release_pages()


def preprocess(cache,p):
    fit=S.origins(p,'fit');v=p['channels'];h=p['horizon']
    center=np.zeros(v);centered_cov=np.zeros((v,v));sq=np.zeros((h,v));count=0;observations=0
    for t in fit:
        e=cache.residual(int(t),p['fit'][1]);flat=e.reshape(-1,v)
        local_mean=flat.mean(0);local=flat-local_mean;delta=local_mean-center
        updated=observations+len(flat)
        centered_cov+=local.T@local+np.outer(delta,delta)*(observations*len(flat)/updated)
        center+=delta*len(flat)/updated;observations=updated;sq+=e*e;count+=1
        if count%256==0:cache.release_pages()
    norm=np.sqrt(np.maximum(np.diag(centered_cov),0));valid=norm>1e-12
    denom=norm[:,None]*norm[None,:]
    corr=np.divide(centered_cov,denom,out=np.zeros_like(centered_cov),where=valid[:,None]&valid[None,:])
    neighbors=np.full((v,3),-1,int)
    for j in range(v):
        candidates=sorted((k for k in range(v) if k!=j),key=lambda k:(-abs(corr[j,k]),k))
        neighbors[j,:min(3,len(candidates))]=candidates[:3]
    scale=np.maximum(sq/count,1e-12)
    sums=squares=None;rows=0
    for _,x,_ in feature_frames(cache,int(fit[-1])+1,neighbors):
        a,b,n=V.group_sums(x)
        if sums is None:sums=np.zeros_like(a);squares=np.zeros_like(b)
        sums+=a;squares+=b;rows+=n
    mean=sums/rows;variance=np.maximum(squares/rows-mean*mean,0)
    sd=np.sqrt(variance);sd=np.where(sd>1e-6,sd,1.)
    return neighbors,scale,mean,sd


def parameter_hash(*arrays):
    d=hashlib.sha256()
    for a in arrays:d.update(np.ascontiguousarray(a).tobytes())
    return d.hexdigest()


def iid_covariance(engine,buf):
    y2=np.zeros(engine.G)
    for t in engine.previous:
        e=buf[t][1]
        yy=R.group_rows(e[None,...,None])[...,0]
        y2+=np.sum(yy*yy,axis=1)
    beta=engine.beta;a,b=engine.a,engine.b;n=24*len(engine.previous)
    rss=np.maximum(y2-2*np.sum(beta*b,1)+np.einsum('gi,gij,gj->g',beta,a,beta),0)
    penalty=np.eye(27)*engine.alpha*n;penalty[0,0]=max(1e-12,n*1e-12)
    inverse=np.linalg.inv(a+penalty[None])
    return (inverse@a@inverse)*((rss/max(n-27,1))[:,None,None])


def iid_sigma(engine,x,cov):
    z=R.group_rows(x.astype(np.float64));z=np.concatenate([np.ones((*z.shape[:2],1)),z],-1)
    var=np.maximum(np.sum((z@cov)*z,-1),0)+engine.bias[:,None]**2
    return np.sqrt(R.ungroup(var,len(x),x.shape[2])+1e-6*np.maximum(engine.scale,1e-12))


def choose_alpha(totals):return min(S.ALPHAS,key=lambda a:(totals[a],-a))


def choose_gate(totals):return min(totals,key=lambda pair:(totals[pair],-pair[0],pair[1]))


def evaluate(cache,p,ablation=False,event=lambda **x:None):
    cache.protocol=p
    started=time.perf_counter();neighbors,scale,mean,sd=preprocess(cache,p)
    frozen_hash=parameter_hash(neighbors,scale,mean,sd)
    print('F preprocessing complete',len(S.origins(p,'fit')),flush=True)
    cset=set(map(int,S.origins(p,'calibration')));pset=set(map(int,S.origins(p,'policy')))
    test=S.origins(p,'test');n=len(test);names=list(S.MAIN)+(list(S.ABLATIONS) if ablation else [])
    errors={name:dict(mse=np.zeros(n),mae=np.zeros(n)) for name in names}
    latency={name:0. for name in names}
    cal={a:0. for a in S.ALPHAS};offline_cal={a:0. for a in S.ALPHAS}
    gates={(k,b):0. for k in S.KAPPAS for b in S.BUDGETS};fixed=np.zeros(3)
    A=bvec=None;nfit=0;offline={};engines={};buf={};keep=None;chosen=None
    cov_iid=None;cov_time=None;iid_total=0.;test_engine_identity=None;pretest=None
    fit_last=p['fit'][1]-p['horizon'];cstart,cend=p['calibration'];test_start=p['test'][0]
    last=p['end']-p['horizon'];fit_seconds=None;test_clock=None
    history=MatureHistory(cache)
    for t in range(cache.L,last+1):
        if t==test_start:fit_seconds=time.perf_counter()-started;test_clock=time.perf_counter()
        tick=time.perf_counter();stats=history.tick(t);history_elapsed=time.perf_counter()-tick
        base_clock=time.perf_counter();base=cache.base(t)[None];base_elapsed=time.perf_counter()-base_clock
        W=cache.data[t-cache.L:t][None]
        feature_clock=time.perf_counter();st=tuple(z[None] for z in stats)
        context_sd,trend=V.context_stats(W)
        x=V.features(slice(0,p['channels']),base,W,context_sd,trend,V.path_slope(base),st,st[0].sum(2),[t],p['day'],neighbors)
        x=R.standardize(x,mean,sd);feature_elapsed=time.perf_counter()-feature_clock
        if t<=fit_last:
            ee=cache.residual(t,p['fit'][1])[None];da,db,nn=R.moments(x,ee)
            if A is None:A,bvec=da,db
            else:A+=da;bvec+=db
            nfit+=nn
        if (t-p['anchor'])%5==0:buf[t]=(x[0],None)
        bk=int(V.bucket(t,p['anchor'],p['refresh']))
        cutoff=bk-p['horizon']-p['window']+1-p['refresh']-2
        if t<cstart:
            for q in [q for q in buf if q<cutoff]:del buf[q]
            if (t-cache.L)%256==0:cache.release_pages()
            continue
        if not engines:
            offline={a:R.solve_ridge(A,bvec,nfit,a) for a in S.ALPHAS}
            del A,bvec
            engines={a:V.Engine(a,p['horizon'],p['channels'],p['window'],p['refresh'],p['anchor'],scale) for a in S.ALPHAS}
        if t==cend:
            keep=choose_alpha(cal);offline_alpha=choose_alpha(offline_cal)
            engines={keep:engines[keep]}
            offline_beta=offline[offline_alpha];offline={}
            print('C selected',keep,'offline',offline_alpha,flush=True)
        if t==test_start:
            kappa,budget=choose_gate(gates)
            lambdas=np.arange(101)/100
            values=fixed[0]-2*lambdas*fixed[1]+lambdas*lambdas*fixed[2]
            lam=float(lambdas[int(np.argmin(values))])
            chosen=dict(alpha=keep,kappa=kappa,budget=budget,fixed_lambda=lam,offline_alpha=offline_alpha)
            engine=engines[keep];test_engine_identity=id(engine)
            pretest=dict(engine_identity=id(engine),sufficient_A_sha256=parameter_hash(engine.a),sufficient_b_sha256=parameter_hash(engine.b),
                issued_count=len(engine.issued),last_update=engine.now,preprocessing_sha256=frozen_hash)
            print('P selected; continuing same state into Test',chosen,flush=True)
        active=list(engines)
        engine_clock=time.perf_counter();predictions={};sigmas={};refreshed=False
        for alpha in active:
            engine=engines[alpha]
            if engine.now!=bk:
                for q,(xx,e) in list(buf.items()):
                    if q+p['horizon']<=bk and e is None:buf[q]=(xx,cache.residual(q,bk))
                engine.update(bk,buf);refreshed=True
                trace=engine.traces[-1]
                if trace['last_training_origin']+p['horizon']>bk:raise RuntimeError('Maturity violation')
                event(time=t,refresh=bk,alpha=alpha,phase='C' if t<cend else ('P' if t<test_start else 'Test'),
                      last_training_target=trace['last_training_origin']+p['horizon']-1,
                      training_origins=trace['training_origins'],issued_count=len(engine.issued))
            mu,sigma=engine.issue(x,[t],[t]);predictions[alpha]=mu[0];sigmas[alpha]=sigma[0]
        engine_elapsed=time.perf_counter()-engine_clock
        if t in cset:
            e=cache.residual(t,cend)
            for alpha in active:
                cal[alpha]+=float(np.mean((e-predictions[alpha])**2))
                offline_mu=R.predict(x,offline[alpha])[0]
                offline_cal[alpha]+=float(np.mean((e-offline_mu)**2))
        if t in pset:
            e=cache.residual(t,p['policy'][1]);mu=predictions[keep].astype(float);sigma=sigmas[keep]
            e2=float(np.mean(e*e));fixed+=np.array([e2,np.mean(e*mu),np.mean(mu*mu)])
            for k in S.KAPPAS:
                rho=V.direct_action(mu,sigma,scale,k);r=rho*mu
                risk=float(np.mean(rho*rho*sigma*sigma/scale));er=float(np.mean(e*r));r2=float(np.mean(r*r))
                for budget in S.BUDGETS:
                    cc=1/np.sqrt(1+risk/budget);gates[(k,budget)]+=e2-2*cc*er+cc*cc*r2
        if t>=test_start:
            engine=engines[keep]
            if id(engine)!=test_engine_identity:raise RuntimeError('Online state recreated in Test')
            e=cache.residual(t,p['test'][1]);mu=predictions[keep].astype(float);sigma=sigmas[keep];i=t-test_start
            def collect(name,correction,seconds):
                clock=time.perf_counter();forecast=base[0]+correction
                latency[name]+=seconds+time.perf_counter()-clock
                err=cache.data[t:t+p['horizon']].astype(float)-forecast
                errors[name]['mse'][i]=float(np.mean(err*err));errors[name]['mae'][i]=float(np.mean(np.abs(err)))
            collect('Base',0.,base_elapsed)
            collect('EMA Bias',stats[0],base_elapsed+history_elapsed)
            clock=time.perf_counter();off=R.predict(x,offline_beta)[0]
            collect('Offline Ridge',off,base_elapsed+history_elapsed+feature_elapsed+time.perf_counter()-clock)
            clock=time.perf_counter();rho=V.direct_action(mu,sigma,scale,chosen['kappa'])
            risk=float(np.mean(rho*rho*sigma*sigma/scale));cc=1/np.sqrt(1+risk/chosen['budget'])
            action=cc*rho*mu;gate_elapsed=time.perf_counter()-clock
            common=base_elapsed+history_elapsed+feature_elapsed+engine_elapsed
            collect('Shared V6',action,common+gate_elapsed)
            if ablation:
                collect('V6-Raw',mu,common)
                collect('V6-Fixed',chosen['fixed_lambda']*mu,common)
                collect('V6-Stage1 Only',rho*mu,common+gate_elapsed)
                clock=time.perf_counter()
                if cov_time!=engine.now:
                    cov_iid=iid_covariance(engine,buf);cov_time=engine.now
                sigma_iid=iid_sigma(engine,x,cov_iid)[0]
                rr=V.direct_action(mu,sigma_iid,scale,chosen['kappa'])
                ii=float(np.mean(rr*rr*sigma_iid*sigma_iid/scale))
                delta=rr*mu/np.sqrt(1+ii/chosen['budget']);iid_elapsed=time.perf_counter()-clock;iid_total+=iid_elapsed
                collect('V6 w/o Cluster Sandwich',delta,common+iid_elapsed)
                collect('V6-Full',action,common+gate_elapsed)
        for q in [q for q in buf if q<cutoff]:del buf[q]
        if (t-cache.L)%256==0:cache.release_pages()
    if frozen_hash!=parameter_hash(neighbors,scale,mean,sd):raise RuntimeError('Preprocessing changed in Test')
    if not chosen:raise RuntimeError('Selection did not finish')
    proof=dict(protocol_version=S.VERSION,pretest=pretest,test_continues_policy_state=True,
        preprocessing_sha256=frozen_hash,fit_origins=len(S.origins(p,'fit')),calibration_origins=len(cset),policy_origins=len(pset),
        test_origins=len(test),maximum_test_target=last+p['horizon']-1,excluded_rows_from=p['end'],
        alpha_candidates={str(a):cal[a]/len(cset) for a in S.ALPHAS},
        gates=[dict(kappa=k,budget=b,mse=v/len(pset)) for (k,b),v in gates.items()],
        fit_and_selection_seconds=fit_seconds,test_replay_seconds=time.perf_counter()-test_clock,
        total_evaluation_seconds=time.perf_counter()-started,
        main_latency_scope='shared-cache feature + online update + method inference, amortized per test origin; backbone generation excluded')
    arrays={'origins':test}
    for index,name in enumerate(names):
        arrays[f'm{index}_mse']=errors[name]['mse'];arrays[f'm{index}_mae']=errors[name]['mae']
    return dict(selection=chosen,proof=proof,errors=errors,latency_ms={name:1000*latency[name]/n for name in names},
                method_array_order=names),arrays,dict(neighbors=neighbors,scale=scale,mean=mean,sd=sd)
