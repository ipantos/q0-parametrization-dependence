"""Importance estimates, independent Metropolis diagnostics, redshift histories and cuts."""
from sample import *
from archive import write, stats, quantile
from scipy.special import ndtri
from scipy.stats import rankdata
import csv
def rhats(x):
    # Split each chain, rank-normalize both ordinary and folded values.
    n=x.shape[1]//2
    x=np.concatenate([x[:,:n,:],x[:,-n:,:]],axis=0)
    def one(a):
        s=a.shape
        y=ndtri((rankdata(a.reshape(-1,s[2]),axis=0)-.375)/(s[0]*s[1]+.25)).reshape(s)
        W=y.var(axis=1,ddof=1).mean(0)
        B=y.mean(axis=1).var(0,ddof=1)
        return np.sqrt((n-1)/n+B/W)
    return np.maximum(one(x),one(abs(x-np.median(x,axis=(0,1)))))
def independent_mh(name,seed,survey,cut):
    r=np.load(path(name,seed))
    v=logw(r,survey,cut)
    log=np.full(int(r['n']),-np.inf)
    log[r['good']]=v
    # Original independent order, one unscreened proposal per transition.
    rr=np.random.default_rng(20260+seed+300*survey+30*int(cut is None))
    lu=np.log(rr.random(len(log)))
    ind=np.empty(len(log),int)
    k=np.flatnonzero(np.isfinite(log))[0]
    for j in range(len(log)):
        if j>k and lu[j]<log[j]-log[k]: k=j
        ind[j]=k
    keep=ind[len(ind)//4:]
    u=np.searchsorted(r['good'],keep)
    a=np.c_[r['q'],r['h'],r['x']][u]
    return a,np.mean(np.diff(keep)>0)
def history(name,d):
    z=ZQ
    p=d['param']
    om=FID[2]+d['x'][:,:3]@L[2]
    h=d['h']
    r=np.load(TMP/'radiation.npy')
    f=CubicSpline(*r)
    dr=radiation(z)*f(np.log1p(z),1)
    mat=om[:,None]*(1+z)**3
    de=(h*h-om-BASE)[:,None]*density(name,p,z,gpbasis(z,True))
    if name.startswith('GP'):
        w=p@gpbasis(z).T-1
    else:w=wz(z,p[:,0:1],p[:,1:2],name)
    q=-1+.5*(3*mat+dr+3*(1+w)*de)/(mat+de+radiation(z))
    assert np.max(abs(q[:,0]-d['q']))<5.e-6
    q[:,0]=d['q']
    return q
def describe(w,q):
    wn=normalized(w)
    st=stats(q,wn)
    return dict(**st,ess=1/(wn@wn),max_weight=wn.max(),
                se_p=np.linalg.norm(wn*((q>0)-st['p_positive'])),se_mean=np.linalg.norm(wn*(q-st['mean'])))
def seeds_for(name):
    # The three long runs replace, rather than double count, initial production runs.
    return list(range(10,14)) if all(path(name,n).exists() for n in range(10,14)) else list(range(4))
def records(name,seeds,rows,curves,cuts,means,mhrows):
    d=get(name,seeds)
    gp=name.startswith('GP')
    w0=d['param'][:,0]-int(gp)
    q=d['q']
    prof=history(name,d)
    for survey,s in enumerate(['DESI','SDSS']):
        for cut in (None,0):
            tag=dict(model=name,bao=s,sn='no' if cut is None else 'PP')
            lw=logw(d,survey,cut);wt=normalized(lw)
            summ=describe(lw,q)
            if gp:
                chol=model_info(name)[1]
                for shift in (-.2,.2):
                    a=np.linalg.solve(chol,np.full(11,shift))
                    sw=lw+d['x'][:,3:]@a-.5*a@a
                    means.append(dict(**tag,shift=shift,**describe(sw,q)))
            if name in ['CPL','GP_0.3_0.9','GP_1.2_0.6','GP_5_0.3','LCDM']:
                for z,qs in zip(ZQ,prof.T):
                    curves.append(dict(**tag,z=round(z,3),**stats(qs,wt)))
            vals=[independent_mh(name,i,survey,cut) for i in seeds]
            chains=np.stack([a for a,r in vals])
            rh=rhats(chains)
            val=chains[:,:,0]
            vals2=dict(n_chains=len(seeds),rhat_q=rh[0],max_rhat=max(rh),mh_q=val.mean(),mh_sd=val.std(),mh_p=(val>0).mean(),
                       acceptance=np.mean([r for a,r in vals]))
            mhrows.append(dict(**tag,**vals2))
            rows.append(dict(**tag,**summ,w0=wt@w0,sd_w0=np.sqrt(wt@(w0-wt@w0)**2),H0=wt@d['h']*100,
                             w1=wt@d['param'][:,1] if (not gp and name not in ['LCDM','wCDM']) else '',**vals2))
        for j,c in enumerate(CUTS):
            cuts.append(dict(model=name,bao=s,cut=c,**describe(logw(d,survey,j),q)))
    for cut in (None,0):
        cuts.append(dict(model=name,bao='SDSS-MGS',cut='no' if cut is None else .01,**describe(logw(d,2,cut),q)))
def main():
    rows=[];curves=[];cuts=[];means=[];mhrows=[]
    for name in MODELS:
        seeds=seeds_for(name)
        if not all(path(name,n).exists() for n in seeds):continue
        records(name,seeds,rows,curves,cuts,means,mhrows)
    for key,data in [('posteriors',rows),('qz',curves),('redshift',cuts),('mean_sensitivity',means),('convergence',mhrows)]:
        if data:write(key+'.csv',data)
    for r in rows:
        print(r['model'],r['bao'],r['sn'],*(round(r[k],4) for k in ('mean','sd','p_positive','rhat_q','max_rhat')),round(r['ess']))
    if not rows:return
    print('Minimum ESS',min(r['ess'] for r in rows),'minimum cut ESS',min(r['ess'] for r in cuts))
    print('Max variation in chain means vs weighted means relative to sigma',max(abs(r['mean']-r['mh_q'])/r['sd'] for r in rows))
    print('Worst difference in sign probability',max(abs(r['p_positive']-r['mh_p']) for r in rows))
    if means:print('Mean shift check min ESS',min(r['ess'] for r in means))
if __name__=='__main__':main()
