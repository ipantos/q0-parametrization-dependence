"""Conditional mock study for the DESI BAO experiment, with CMB summary at truth.
Use the same 200 noise realizations, including the full DR2 covariance, for all fits.
A separate bank, centred on the fiducial model, supplies exact CAMB predictions."""
from sample import *
from scipy.optimize import brentq
import posterior
from archive import write,stats
from physics import INV,OBS
from scipy.special import logsumexp
def make_truth():
    ob,om=FID[1:]
    def f(h):
        return exact('LCDM',h,ob,om,np.array([-1.,0.]))
    h=brentq(lambda h:f(h)[1][0],.58,.78)
    q,y,b,d=f(h)
    np.savez(TMP/'truth.npz',h=h,q=q,y=y,b=b[:13])
    print('fiducial h, q, standardized CMB',h,q,y)
def make_bank(name,s,n):
    dest=CHAINS/f'mock-{name}-{s}.npz'
    if dest.exists():return 'existing '+dest.stem
    # Change only the 13 DESI central values for proposal training (new worker).
    OBS[:13]=np.load(TMP/'truth.npz')['b']
    seed=85038+251*s+zlib.crc32(name.encode())
    mu,cov=proposal(name,0,np.random.default_rng(seed))
    pilot=[(mu,k*cov) for k in [1.,1.,1.65,2.1]]
    x,h,ob,om,p,base=generate(name,n,seed+30000,pilot)
    good=np.flatnonzero(np.isfinite(base))
    result=[exact(name,h[i],ob[i],om[i],p[i]) for i in good]
    q,y,b,dm=[np.asarray(z) for z in zip(*result)]
    np.savez(dest,q=q,b=b[:,:13],base=base[good]-.5*(y*y).sum(1))
    return str(dest.stem)+' complete'
def test(name,ds):
    truth=np.load(TMP/'truth.npz')
    qtrue=truth['q'].item()
    blocks=[np.load(f) for f in sorted(CHAINS.glob('mock-'+name+'-*.npz'))]
    if not blocks:return []
    q,b,base=[np.concatenate([block[k] for block in blocks]) for k in ['q','b','base']]
    inv=INV[:13,:13]
    v=b-truth['b']
    prod=v@inv
    noise0=base-.5*(prod*v).sum(1)
    rows=[]
    for i,di in enumerate(ds):
        weights=normalized(noise0+prod@di)
        a=stats(q,weights)
        rows.append(dict(model=name,mock=i,truth=qtrue,**a,ess=1/(weights@weights),max_weight=np.max(weights),
                         covers68=int(a['lo68']<=qtrue<=a['hi68']),covers95=int(a['lo95']<=qtrue<=a['hi95'])))
    return rows
if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--models',type=str,nargs='+',default=['CPL','GP_0.3_0.9'])
    a.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3])
    a.add_argument('--size',type=int,default=5400)
    a.add_argument('--workers',type=int,default=5)
    a.add_argument('--report',action='store_true')
    args=a.parse_args()
    if not args.report:
        make_truth()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(make_bank,m,s,args.size) for s in args.seeds for m in args.models]
            for job in as_completed(jobs):print(job.result(),flush=True)
    ds=np.r_[np.zeros((1,13)),np.random.default_rng(20261220).multivariate_normal(np.zeros(13),COV[:13,:13],size=200)]
    rows=[]
    for model in args.models:
        r=test(model,ds);rows.extend(r)
        if not r:continue
        print(model,'noiseless',r[0])
        for k in ['mean','sd','p_positive','covers68','covers95','ess','max_weight']:
            a=np.array([v[k] for v in r[1:]])
            print(k,np.mean(a),np.quantile(a,[0,.5,1]))
    if rows:write('mock_recovery.csv',rows)
