"""Hardware admission and synthetic GPU timing; never selects accuracy parameters."""
import gc
import json
import time
from pathlib import Path
from v6matrix import protocol as S


def run(output,performance=True):
    import torch
    from v6matrix import backbone as B
    B.vendor_path()
    info=dict(cuda_version=torch.version.cuda,torch_version=torch.__version__,
        gpu_count=torch.cuda.device_count(),cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
        memory_limit_gib=int(Path('/sys/fs/cgroup/memory.max').read_text())/2**30,
        started=time.time(),model_shapes=B.model_smoke(),probes=[])
    if info['gpu_count']!=1:raise RuntimeError('This launch policy requires one visible GPU')
    device=torch.device('cuda:0');info['gpu_name']=torch.cuda.get_device_name(0)
    for name in S.MODELS:
        for ds in ['Weather','Electricity']:
            for h in [96,720]:
                task=dict(dataset=ds,backbone=name,horizon=h,seed=2024)
                p=S.protocol(ds,h,52696 if ds=='Weather' else 26304)
                args,_=B.arguments(task,p);B.seed_all(2024)
                model=B.build(args,device);batch_size=int(args.batch_size);v=p['channels'];k=5 if p['freq']=='t' else 4
                batch=[torch.randn(batch_size,96,v,device=device),torch.randn(batch_size,h,v,device=device),
                    torch.zeros(batch_size,96,k,device=device),torch.zeros(batch_size,h+48,k,device=device),torch.randn(batch_size,48,v,device=device)]
                optim=torch.optim.Adam(model.parameters(),lr=float(args.learning_rate));durations=[]
                torch.cuda.reset_peak_memory_stats()
                for repeat in range(2):
                    model.train();optim.zero_grad(set_to_none=True);torch.cuda.synchronize();started=time.perf_counter()
                    pred,y=B.forward(model,args,batch,device);loss=((pred-y)**2).mean();loss.backward();optim.step()
                    torch.cuda.synchronize();durations.append(time.perf_counter()-started)
                model.eval();torch.cuda.synchronize();started=time.perf_counter()
                with torch.no_grad():pred,_=B.forward(model,args,batch,device)
                torch.cuda.synchronize();forward=time.perf_counter()-started
                row=dict(backbone=name,dataset=ds,horizon=h,batch_size=batch_size,train_step_seconds=durations[-1],
                    forward_batch_seconds=forward,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30,
                    parameters=sum(x.numel() for x in model.parameters()),scope='synthetic shape/resource probe, not a fitted experiment')
                info['probes'].append(row);print('PROBE',json.dumps(row),flush=True)
                S.write_json(output,info)
                del optim,model,batch,pred,y,loss;gc.collect();torch.cuda.empty_cache()
    info['finished']=time.time();S.write_json(output,info);return info


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
