"""Independent, mock-specific draws for cases with low ESS or concentrated weights."""
from mocks import *
import csv
def refine(key):
    m,i=key
    dest=CHAINS/f'refine_{m}_{i}.npz'
    if dest.exists():return str(dest.stem)+' existing'
    ds=np.random.default_rng(20261220).multivariate_normal(np.zeros(13),COV[:13,:13],size=200)
    OBS[:13]=np.load(TMP/'truth.npz')['b']+ds[i-1]
    seed=235068+i+zlib.crc32(m.encode())
    mu,cov=proposal(m,0,np.random.default_rng(seed))
    pilot=[(mu,k*cov) for k in [1.,1.,1.1,1.35]]
    x,h,ob,om,p,base=generate(m,2304,seed+30000,pilot)
    good=np.flatnonzero(np.isfinite(base))
    result=[exact(m,h[j],ob[j],om[j],p[j]) for j in good]
    q,y,b,dm=[np.asarray(z) for z in zip(*result)]
    v=b[:,:13]-OBS[:13]
    log=base[good]-.5*(y*y).sum(1)-.5*((v@INV[:13,:13])*v).sum(1)
    np.savez(dest,q=q,lw=log)
    return dest.stem+' complete'
if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--workers',type=int,default=7)
    args=parser.parse_args()
    with open(OUT/'mock_recovery.csv') as f:raw=list(csv.DictReader(f))
    jobs=[(v['model'],int(v['mock'])) for v in raw if float(v['ess'])<200 or float(v['max_weight'])>.04]
    print('Targeted rechecks',len(jobs))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for message in pool.map(refine,jobs):print(message,flush=True)
    for v in raw:
        m,i=v['model'],int(v['mock'])
        v['targeted']=int((m,i) in jobs)
        if not v['targeted']:continue
        d=np.load(CHAINS/f'refine_{m}_{i}.npz')
        w=normalized(d['lw'])
        a=stats(d['q'],w)
        truth=float(v['truth'])
        v.update(**a,ess=1/(w@w),max_weight=np.max(w),covers68=int(a['lo68']<=truth<=a['hi68']),covers95=int(a['lo95']<=truth<=a['hi95']))
    write('mock_final.csv',raw)
    for m in ['CPL','GP_0.3_0.9']:
        r=[v for v in raw if v['model']==m and int(v['mock'])>0]
        print(m)
        for k in ['mean','sd','p_positive','covers68','covers95','ess','max_weight']:
            a=np.array([float(v[k]) for v in r])
            print(k,np.mean(a),np.quantile(a,[0,.5,1]))
