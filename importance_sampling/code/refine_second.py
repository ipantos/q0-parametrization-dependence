"""Mocks still below the criterion (effective number 200, largest weight 0.04) after refine.py: 9216 new draws each."""
import csv
from mocks import *
def job(i):
    m='GP_0.3_0.9'; dest=CHAINS/f'refine2_{m}_{i}.npz'
    if not dest.exists():
        ds=np.random.default_rng(20261220).multivariate_normal(np.zeros(13),COV[:13,:13],size=200)
        OBS[:13]=np.load(TMP/'truth.npz')['b']+ds[i-1]
        seed=535068+i; mu,cov=proposal(m,0,np.random.default_rng(seed))
        x,h,ob,om,p,base=generate(m,9216,seed+30000,[(mu,k*cov) for k in [1.,1.1,1.35,1.8]])
        good=np.flatnonzero(np.isfinite(base)); res=[exact(m,h[j],ob[j],om[j],p[j]) for j in good]
        q,y,b,dm=[np.asarray(z) for z in zip(*res)]; v=b[:,:13]-OBS[:13]
        np.savez(dest,q=q,lw=base[good]-.5*(y*y).sum(1)-.5*((v@INV[:13,:13])*v).sum(1))
    d=np.load(dest); w=normalized(d['lw']); a=stats(d['q'],w); t=np.load(TMP/'truth.npz')['q'].item()
    return i,dict(**a,ess=1/(w@w),max_weight=w.max(),covers68=int(a['lo68']<=t<=a['hi68']),covers95=int(a['lo95']<=t<=a['hi95']))
if __name__=='__main__':
    rows=list(csv.DictReader(open(OUT/'mock_refined.csv')))
    bad=[int(r['mock']) for r in rows if int(r['mock'])>0 and (float(r['ess'])<200 or float(r['max_weight'])>.04)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,u in pool.map(job,bad):
            print(i,'ess %d max weight %.3f mean %.2f sd %.2f'%(u['ess'],u['max_weight'],u['mean'],u['sd']),flush=True)
            next(r for r in rows if int(r['mock'])==i).update(u)
    write('mock_final.csv',rows)
