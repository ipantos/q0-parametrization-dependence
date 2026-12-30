"""Independent proposal draws with exact CAMB weights. The nine GPs with fixed ell and sigma_f are the names in GRID;
the same code also runs the parametric models (PARAM). GP-F is sampled by sample_gpf.py."""
from posterior import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from argparse import ArgumentParser
import zlib,time
PARAM=['LCDM','wCDM','CPL','BA','JBP','LOG']
GRID=['GP_'+ell+'_'+sig for ell in ['0.3','1.2','5'] for sig in ['0.3','0.6','0.9']]
MODELS=['CPL','GP_0.3_0.9','GP_1.2_0.6','JBP','BA','LOG','LCDM','wCDM','GP_5_0.3']+[g for g in GRID if g not in ['GP_0.3_0.9','GP_1.2_0.6','GP_5_0.3']]
def path(name,seed):return CHAINS/(name+'__'+str(seed)+'.npz')
def run(name,seq,n):
    file=path(name,seq)
    if file.exists():return 'existing '+str(file.stem)
    start=time.time()
    seed=zlib.crc32(name.encode())+seq*100007
    x,h,ob,om,p,base=generate(name,n,seed)
    good=np.flatnonzero(np.isfinite(base))
    result=[exact(name,h[i],ob[i],om[i],p[i]) for i in good]
    q,y,b,dm=[np.asarray(z) for z in zip(*result)]
    bc=baochi(b)
    sc=snchi(dm,SN)
    assert np.isfinite(np.c_[q,y,b,sc]).all()
    logw=base[good]-.5*(y*y).sum(1)
    np.savez(file,n=n,good=good,x=x[good],h=h[good],param=p[good],q=q,y=y,bao=b,bc=bc,sn=sc,base=logw)
    return '%s %d (%d usable) %.1fs'%(name,seq,len(q),time.time()-start)
def get(name,seeds):
    blocks=[]
    for seed in seeds:
        with np.load(path(name,seed)) as data:
            blocks.append({k:data[k] for k in data.files})
    return {k:np.concatenate([a[k] for a in blocks]) for k in blocks[0] if k!='n'}
def logw(draws,survey,cut=None):
    weights=draws['base']-draws['bc'][:,survey]*.5
    if cut is not None: weights=weights-draws['sn'][:,cut]*.5
    return weights
def normalized(w):return np.exp(w-logsumexp(w))
if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--models',type=str,nargs='+',default=GRID)
    a.add_argument('--seeds',type=int,nargs='+',default=[10,11,12,13])
    a.add_argument('--size',type=int,default=9216)
    a.add_argument('--workers',type=int,default=9)
    args=a.parse_args()
    CHAINS.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run,m,s,args.size) for m in args.models for s in args.seeds if not path(m,s).exists()]
        for job in as_completed(jobs):
            print(job.result(),flush=True)
