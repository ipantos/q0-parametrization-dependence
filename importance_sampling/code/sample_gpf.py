"""GP-F, called GP_free in the files: GP with free m, ell and sigma_f. (ell, sigma_f) are proposed from their prior; the other 15 coordinates from
Student mixtures tuned on a 16 x 3 grid of (ell, sigma_f). The weights use the exact prior and likelihood."""
from sample import *
from scipy.special import ndtri
NL,NS=16,3
def generate10(n,seed):
    rng=np.random.default_rng(seed); u=rng.random((n,2)); u=np.clip(u,1e-12,1-1e-12)
    cell=np.minimum((u*[NL,NS]).astype(int),[NL-1,NS-1]); lab=rng.choice(4,size=n)
    x15=np.empty((n,15)); lg=np.empty(n)
    for i in range(NL):
        for j in range(NS):
            k=np.flatnonzero((cell==[i,j]).all(1))
            if not len(k):continue
            l=.3*(5/.3)**((i+.5)/NL); s=.3+.6*(j+.5)/NS
            pil=[proposal(f'GP_{l!r}_{s!r}',g,rng) for g in range(4)]
            rv=[multivariate_t(loc=mu,shape=c*1.12,df=15) for mu,c in pil]
            for g in range(4):
                a=k[lab[k]==g]
                if len(a):x15[a]=rv[g].rvs(size=len(a),random_state=rng).reshape(-1,15)
            lg[k]=logsumexp([r.logpdf(x15[k]) for r in rv],axis=0)-np.log(4)
    # Keep the curve w(z)-m of the cell centre when sigma_f changes: u -> u*sigma_centre/sigma_f, with its Jacobian.
    ratio=(.3+.6*(cell[:,1]+.5)/NS)/(.3+.6*u[:,1]); x15[:,4:]*=ratio[:,None]; lg-=11*np.log(ratio)
    t=ndtri(u); x=np.c_[x15[:,:4],t,x15[:,4:]]
    h,ob,om,par,rd,lp=coords('GP_free',x)
    return x,h,ob,om,par,lp-(lg-.5*(t**2).sum(1))
def run10(seq,n):
    file=path('GP_free',seq)
    if file.exists():return 'existing'
    start=time.time(); x,h,ob,om,p,base=generate10(n,zlib.crc32(b'GP_free')+seq*100007)
    good=np.flatnonzero(np.isfinite(base)); q,y,b,dm=[np.asarray(z) for z in zip(*[exact('GP_free',h[i],ob[i],om[i],p[i]) for i in good])]
    bc=baochi(b);sc=snchi(dm,SN); assert np.isfinite(np.c_[q,y,b,sc]).all()
    np.savez(file,n=n,good=good,x=x[good],h=h[good],param=p[good],q=q,y=y,bao=b,bc=bc,sn=sc,base=base[good]-.5*(y*y).sum(1))
    return 'GP_free %d (%d usable) %.1fs'%(seq,len(q),time.time()-start)
if __name__=='__main__':
    n,seeds=18432,[10,11,12,13]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for r in as_completed([pool.submit(run10,s,n) for s in seeds]):print(r.result(),flush=True)
