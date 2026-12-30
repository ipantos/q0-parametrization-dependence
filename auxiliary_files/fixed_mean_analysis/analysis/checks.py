"""Prior sensitivity, direct numerical checks and publication tables."""
from diagnostics import *
from scipy.optimize import brentq
import posterior
def prior_tests():
    res=[]
    for name in ['CPL','BA','JBP','LOG']:
        d=get(name,seeds_for(name))
        v=d['param'][:,1]*wz(.5,0.,1.,name)
        keep=(v>=-2./3)&(v<=4./9)
        for survey,b in enumerate(['DESI','SDSS']):
            for cut in (None,0):
                lw=logw(d,survey,cut)
                w=normalized(lw)
                st=describe(np.where(keep,lw,-np.inf),d['q'])
                res.append(dict(model=name,bao=b,sn='no' if cut is None else 'PP',fraction=w@keep,
                                prior_edge=w@(d['param'][:,1]<-2.8),**st))
    write('prior_test.csv',res)
def integration():
    old=posterior.params
    def boost(*arg):
        p=old(*arg)
        p.set_accuracy(AccuracyBoost=2.0)
        return p
    def pred(name,h,ob,om,p,mode):
        posterior.params=boost if mode else old
        try:
            q,yy,ba,dm=posterior.exact(name,h,ob,om,p)
        finally:posterior.params=old
        return np.r_[q,yy@yy,baochi(ba)[:2],snchi(dm,SN)[0]]
    out=[]
    for name in ('CPL','JBP','BA','LOG','GP_0.3_0.9'):
        d=get(name,seeds_for(name))
        indices=np.random.default_rng(20261222).choice(len(d['x']),32,replace=False)
        if name=='LOG':indices=np.r_[indices,np.argsort(d['param'][:,1])[-8:]]
        for k in indices:
            ob,om=(FID+L@d['x'][k,:3])[1:]
            r=pred(name,d['h'][k],ob,om,d['param'][k],True)
            dif=r-np.r_[d['q'][k],d['y'][k]@d['y'][k],d['bc'][k,:2],d['sn'][k,0]]
            out.append(dict(model=name,index=k,dq=dif[0],dcmb=dif[1],ddesi=dif[2],dsdss=dif[3],dsn=dif[4]))
    write('accuracy.csv',out)
    print('accuracy',len(out),{k:max(abs(row[k]) for row in out) for k in list(out[0])[2:]})
def sn_check():
    """Benchmark interpolation and the projection on every cut against the full dense likelihood."""
    folder=D/'sn/PantheonPlus'
    a=np.loadtxt(folder/'Pantheon+SH0ES.dat',skiprows=1,usecols=(2,6,8))
    cov=np.loadtxt(folder/'Pantheon+SH0ES_STAT+SYS.cov',skiprows=1).reshape(len(a),len(a))
    ref=[]
    for cut in CUTS:
        mask=a[:,0]>cut
        w=np.linalg.inv(cov[np.ix_(mask,mask)])
        ref.append((mask,w))
    res=[]
    for name in ('CPL','GP_0.3_0.9'):
        d=get(name,seeds_for(name))
        for j in np.random.default_rng(192).choice(len(d['x']),24,replace=False):
            ob,om=(FID+L@d['x'][j,:3])[1:]
            p=params(ob,om,d['h'][j])
            if name=='CPL':p.set_dark_energy(w=d['param'][j,0],wa=d['param'][j,1],dark_energy_model='ppf')
            else:p.set_dark_energy_w_a((1/(1+GPZ))[::-1],(GPE@d['param'][j]-1)[::-1],dark_energy_model='ppf')
            b=camb.get_background(p)
            dm=b.comoving_radial_distance(a[:,0])
            for i,(mask,w) in enumerate(ref):
                resid=a[mask,2]-5*np.log10((1+a[mask,1])*dm[mask])
                offset=(w@resid).sum()/w.sum()
                chi=(resid-offset)@w@(resid-offset)
                res.append(dict(model=name,index=j,cut=CUTS[i],dchi=d['sn'][j,i]-chi))
    write('sn_projection.csv',res)
    print('SN projection',len(res),max(abs(r['dchi']) for r in res))
if __name__=='__main__':
    import sys
    for cmd in sys.argv[1:]:{'prior':prior_tests,'accuracy':integration,'sn':sn_check}[cmd]()
