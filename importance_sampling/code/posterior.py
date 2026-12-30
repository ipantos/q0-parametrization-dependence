"""Proposal coordinate transform followed by exact CAMB likelihood evaluation."""
from physics import *
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, ndtr
from scipy.stats import multivariate_t

def quad(segments):
    zz=[];ww=[]
    for a,b,n in segments:
        x,w=leggauss(n)
        l,r=np.log1p([a,b])
        z=np.expm1(l+(x+1)*(r-l)/2)
        zz.extend(z);ww.extend(w*(1+z)*(r-l)/2)
    return np.array(zz),np.array(ww)
ZG,WG=quad([(0,2.5,44),(2.5,2.6,6),(2.6,1090,48)])
ZALL=np.r_[ZG,ZBAO,ZN,0]
RAD=radiation(ZALL)
BASE=RAD[-1]
EINT=gpbasis(ZALL,True)
WCAL=np.load(TMP/'calibration.npy')
SN=np.load(TMP/'sn.npz')['matrices']
ZALLMASK=ZALL>0
ZUN,IDX=np.unique(ZALL[len(ZG):],return_inverse=True)
ZUN=np.unique(np.r_[ZUN,np.arange(241)/100])
IB=np.searchsorted(ZUN,ZBAO)
INS=np.searchsorted(ZUN,ZN)
SPL=CubicSpline(NODE,np.eye(11))
INTC=gpbasis(ZUN,True)
RU=radiation(ZUN)
ZTAB=np.r_[np.linspace(0,2.6,261)[:-1],np.geomspace(2.6,1e5,400)]
GPZ=np.r_[np.linspace(0,2.5,251),np.linspace(2.51,2.6,10),np.geomspace(2.65,1e5,200)]
GPE=gpbasis(GPZ)
ZGUARD=np.geomspace(1090,1e5,400)

def hyper(x):
    """GP_free: ln(ell) uniform in [ln 0.3, ln 5] and sigma_f uniform in [0.3, 0.9],
    both written through unit normals x[:,4], x[:,5]."""
    return np.exp(np.log(.3)+np.log(5/.3)*ndtr(x[:,4])),.3+.6*ndtr(x[:,5])
def prior_shape(model,x):
    if model.startswith('GP'):
        # Uniform prior on the mean m, unit normals for the nodes.
        return np.where((x[:,3]>-3)&(x[:,3]<1),-(x[:,4:]**2).sum(1)/2,-np.inf)
    if model=='LCDM':return np.zeros(len(x))
    cond=(x[:,3]>-3)&(x[:,3]<1)
    if x.shape[1]==5:
        cond&=(x[:,4]>-3)&(x[:,4]<2)
        if model=='LOG':cond&=x[:,3]+x[:,4]<0
    return np.where(cond,0.,-np.inf)
def unpack(model,x):
    if model=='GP_free':
        ell,amp=hyper(x)
        c=np.exp(-.5*((NODE[:,None]-NODE)/ell[:,None,None])**2)+np.eye(11)*1.e-6
        m=x[:,3:4]+1
        return np.hstack([m+amp[:,None]*np.einsum('nij,nj->ni',np.linalg.cholesky(c),x[:,6:]),m])
    if model.startswith('GP'):
        m=x[:,3:4]+1
        return np.hstack([m+x[:,4:]@model_info(model)[1].T,m])
    w=x[:,3] if x.shape[1]>3 else -np.ones(len(x))
    a=x[:,4] if x.shape[1]>4 else np.zeros(len(x))
    return np.c_[w,a]
def density(model,par,z,mat):
    if model.startswith('GP'):return np.exp(3*par@mat.T)
    return evolution(z,par[:,0:1],par[:,1:2],model)
def coords(model,x):
    """y=mean+L x, dv/dx includes dH0/dtheta_proxy and the Omega_bc prior.
    Never replace the measured CMB likelihood by the proxy at production."""
    y=FID+x[:,:3]@L.T
    th,ob,om=y.T
    b=(ob-.02223208)/.00015;m=(om-.14207901)/.00125
    rs,rd=(np.c_[np.ones(len(b)),b,m,b*b,b*m,m*m]@WCAL).T
    p=unpack(model,x)
    e0=om[:,None]*(1+ZG)**3+RAD[:len(ZG)]
    f=density(model,p,ZG,EINT[:len(ZG)])
    target=rs/th*100/C
    h=np.full(len(x),.68)
    lo=np.maximum(.397,np.sqrt(om/.7))
    hi=np.minimum(1.001,np.sqrt(om/.05))
    for _ in range(10):
        inv=(e0+(h[:,None]**2-om[:,None]-BASE)*f)**(-.5)
        err=(inv@WG)-target
        deriv=h*((inv**3*f)@WG)
        delta=err/deriv
        hh=np.clip(h+delta,lo,hi)
        if np.max(np.abs(hh-h))<1e-10:break
        h=hh
    lp=prior_shape(model,x)+np.log(target/th/deriv)-2*np.log(h)
    ok=(h>.4)&(h<1)&(om/h**2>.05)&(om/h**2<.7)&(ob>.005)&(ob<.1)&(ob<om)&(abs(err)<1.e-8)
    if model=='LOG':
        for zz in (1090.,1.e5):
            r= (h*h-om-4.18e-5)*evolution(zz,p[:,0],p[:,1],model)
            ok&= r/(om*(1+zz)**3+4.18e-5*(1+zz)**4+r)<.01
    if model=='CPL':ok&=p[:,0]+p[:,1]<0
    # Ensure no appreciable early dark energy for the compressed CMB likelihood.
    early=density(model,p,np.array([1090.]),gpbasis1090)[:,0]*(h*h-om-BASE)
    ok&=early/(om*1091**3+Rad1090+early)<.01
    return h,ob,om,p,rd,np.where(ok,lp,-np.inf)
gpbasis1090=gpbasis(np.array([1090.]),True)
Rad1090=radiation(1090.)
def approximate(model,x,need_sn=True):
    """Fast approximation for pilot tuning. Uses full BAO covariance and grids."""
    h,ob,om,p,rd,lp=coords(model,x)
    e=om[:,None]*(1+ZUN)**3+RU+(h**2-om-BASE)[:,None]*density(model,p,ZUN,INTC)
    dh=C/100/np.sqrt(e)
    dm=np.c_[np.zeros(len(h)),np.cumsum((dh[:,1:]+dh[:,:-1])*(np.diff(ZUN)/2),axis=1)]
    pred=bao_prediction(dm[:,IB],dh[:,IB],rd[:,None])
    chi=baochi(pred)
    if need_sn:cs=snchi(dm[:,INS],SN[:1])[:,0]
    else:cs=0
    return lp-(x[:,:3]**2).sum(1)/2,chi,cs
def exact(model,h,ob,om,par):
    """CAMB background, same table convention and join as the public implementation."""
    p=params(ob,om,h)
    if model.startswith('GP'):
        t=GPZ
        w=GPE@par-1
        p.set_dark_energy_w_a((1/(1+t))[::-1],w[::-1],dark_energy_model='ppf')
        w0=par[0]-1
    else:
        w0,a=par
        if model in ['BA','JBP','LOG']:
            p.set_dark_energy_w_a((1/(1+ZTAB))[::-1],wz(ZTAB,w0,a,model)[::-1],dark_energy_model='ppf')
        elif model!='LCDM':p.set_dark_energy(w=w0,wa=a,dark_energy_model='ppf')
    r=camb.get_background(p)
    d=r.get_derived_params()
    t=d['thetastar']/100.
    x=LI@(np.array([t,ob,om])-FID)
    q=.5*(om/h**2+r.get_Omega('nu'))+r.get_Omega('photon')+r.get_Omega('neutrino')+.5*(1+3*w0)*r.get_Omega('de')
    dm=r.comoving_radial_distance(np.r_[ZBAO,ZN])
    dh=C/r.hubble_parameter(ZBAO)
    pred=bao_prediction(dm[:len(ZBAO)],dh,d['rdrag'])
    return q,x,pred,dm[len(ZBAO):]
def guess(model):
    d,_=model_info(model)
    if d==17:return np.r_[np.zeros(3),-1.,np.zeros(13)],np.r_[np.ones(3),.4,np.ones(13)]
    if d==15:return np.r_[np.zeros(3),-1.,np.zeros(11)],np.r_[np.ones(3),.4,np.ones(11)]
    return np.array([0.,0.,0.,-.85,-.45])[:d],np.array([1.,1.,1.,.28,.8])[:d]
def group_log(approx,group):
    lp,chi,sn=approx
    return lp-.5*chi[:,group%2]-(.5*sn if group>=2 else 0)
def proposal(model,group,rng):
    # BFGS locates the peak. Refine the covariance using small pilot importance samples.
    origin,scale=guess(model)
    def cost(u):
        a=group_log(approximate(model,(origin+u*scale)[None,:],group>=2),group)[0]
        return -a if np.isfinite(a) else 1.e6
    m=minimize(cost,np.zeros_like(origin),method='BFGS',options={'gtol':.001,'maxiter':50,'eps':1.e-5})
    mu=origin+scale*m.x
    d=len(mu)
    cov=(m.hess_inv*scale)*scale[:,None]
    ev,U=np.linalg.eigh(cov)
    cov=(U*np.clip(ev,1.e-5,4))@U.T
    for j in range(4):
        rv=multivariate_t(loc=mu,shape=cov*(1.3 if j==0 else 1.06),df=9 if j<2 else 18)
        x=rv.rvs(size=2400,random_state=rng)
        with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
            log=group_log(approximate(model,x,group>=2),group)-rv.logpdf(x)
        log[~np.isfinite(log)]=-np.inf
        wt=np.exp(log-logsumexp(log))
        if not np.all(np.isfinite(wt)):raise ValueError((model,group,'proposal failed'))
        # Only the pilot is regularized. No trimming of the production weights.
        wt=np.minimum(wt,np.quantile(wt,.996))
        wt/=wt.sum()
        mu=wt@x
        cov=np.cov(x.T,aweights=wt)+np.eye(d)*1.e-7
    return mu,cov
def generate(model,n,seed,pilot=None):
    rng=np.random.default_rng(seed)
    if pilot is None:pilot=[proposal(model,j,rng) for j in range(4)]
    proposals=[multivariate_t(loc=mu,shape=cov*1.04,df=25) for mu,cov in pilot]
    label=rng.choice(4,size=n)
    x=np.empty((n,len(pilot[0][0])))
    for j,rv in enumerate(proposals):
        mask=label==j
        if mask.any(): x[mask]=rv.rvs(size=mask.sum(),random_state=rng)
    logg=logsumexp(np.array([rv.logpdf(x) for rv in proposals]),axis=0)-np.log(4)
    h,ob,om,par,rd,lp=coords(model,x)
    return x,h,ob,om,par,lp-logg
if __name__=='__main__':
    import sys,time
    for name in sys.argv[1:]:
        t=time.time()
        x,h,ob,om,par,log=generate(name,4000,1234)
        print(name,'pilot',time.time()-t,'valid',np.isfinite(log).mean())
        a=approximate(name,x)
        for g in range(4):
            w=group_log(a,g)+log-a[0]-(x[:,:3]**2).sum(1)/2
            w[~np.isfinite(w)]=-np.inf
            w=np.exp(w-logsumexp(w))
            w0=par[:,0]-int(name.startswith('GP'))
            print(g,round(1/(w@w)),w@w0,w@(.5+1.5*w0*(1-(om+.000645)/h**2)))
        t=time.time(); det=[]
        for i in np.flatnonzero(np.isfinite(log))[:25]:
            q,y,bao,dm=exact(name,h[i],ob[i],om[i],par[i])
            det.append([np.max(abs(x[i,:3]-y)),np.max(abs(baochi(bao)[:2]-a[1][i,:2])),snchi(dm,SN)[0]-a[2][i]])
        print('time per draw',(time.time()-t)/len(det),'max errors',np.max(np.abs(det),axis=0))
