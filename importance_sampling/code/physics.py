"""Models, compressed CMB, BAO and Pantheon+ likelihoods. All final predictions use CAMB.
The cheaper background is used only to design and transform proposals.
The folder data/ next to code/ holds the public BAO and supernova files (see the README)."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline, UnivariateSpline, RectBivariateSpline
from scipy.linalg import block_diag
from numpy.polynomial.legendre import leggauss
import camb
ROOT=Path(__file__).resolve().parents[1]
TMP=ROOT/'inputs'
D=ROOT/'data'
B=D/'bao'
CHAINS=ROOT/'draws'
OUT=ROOT/'results'
C=299792.458
FID=np.array([.01041027,.02223208,.14207901])
L=np.linalg.cholesky(1e-9*np.array([[.0066209942,.124442058,-1.19287532],[.124442058,21.3441666,-94.0008323],[-1.19287532,-94.0008323,1488.41714]]))
LI=np.linalg.inv(L)
NODE=np.arange(11)/4
CUTS=[.01,.05,.10,.15,.20,.295]
ZN=np.geomspace(.01,2.4,88)
ZQ=np.arange(0,1.51,.05)
def model_info(model):
    if model=='GP_free':return 17,None
    gp=model.startswith('GP')
    if gp:
        _,ell,amp=model.split('_')
        chol=float(amp)*np.linalg.cholesky(np.exp(-.5*((NODE[:,None]-NODE)/float(ell))**2)+np.eye(11)*1.e-6)
        return 15,chol
    return {'LCDM':3,'wCDM':4,'CPL':5,'BA':5,'JBP':5,'LOG':5}[model],None

def params(ob,om,h):
    p=camb.CAMBparams()
    p.set_cosmology(H0=h*100,ombh2=ob,omch2=om-ob,mnu=.06,nnu=3.044,num_massive_neutrinos=1)
    p.WantCls=False
    p.WantTransfer=False
    return p

def wz(z,w,a,model):
    if model=='BA': return w+a*z*(1+z)/(1+z*z)
    if model=='JBP': return w+a*z/(1+z)**2
    if model=='LOG': return w+a*np.log1p(z)
    return w+a*z/(1+z)

def evolution(z,w,a,model):
    log=np.log1p(z)
    if model=='BA':term=.5*np.log1p(z*z)
    elif model=='JBP':term=.5*(z/(1+z))**2
    elif model=='LOG':term=.5*log**2
    else:term=log-z/(1+z)
    return np.exp(3*((1+w)*log+a*term))

def gpbasis(z,integral=False):
    """GP spline through z=2.5, linear join to the mean m between 2.5 and 2.6, and w=m above.
    Columns 0-10 multiply w+1 at the nodes, column 11 multiplies m+1."""
    t=np.minimum(z,2.5)
    spl=CubicSpline(NODE,np.eye(11))
    if not integral:
        a=np.column_stack([spl(t),np.zeros(len(z))])
        r=np.clip((2.6-z[z>2.5])*10,0,1)
        a[z>2.5,10]=r
        a[z>2.5,11]=1-r
        return a
    # Integrate the cubic piece by piece, preserving the join at 2.5.
    aa=np.zeros((len(z),11))
    xx,ww=leggauss(7)
    for l,r in zip(NODE[:-1],NODE[1:]):
        length=np.maximum(np.minimum(t,r)-l,0)[:,None]/2
        g=l+length*(xx+1.)
        aa+=np.einsum('ijk,ij->ik',spl(g),(ww*length)/(1+g))
    u=np.clip(z-2.5,0,.1)
    join=36*np.log1p(u/3.5)-10*u
    aa[:,-1]+=join
    return np.column_stack([aa,np.log1p(np.maximum(z-2.5,0)/3.5)-join])

def calibrate():
    """Two-dimensional local interpolation for proposal coordinates only."""
    data=[]
    for b in np.linspace(-3,3,5):
        for m in np.linspace(-3,3,5):
            ob=.02223208+.00015*b
            om=.14207901+.00125*m
            r=camb.get_background(params(ob,om,.68))
            d=r.get_derived_params()
            data.append([1,b,m,b*b,b*m,m*m,d['thetastar']/100*r.comoving_radial_distance(1090),d['rdrag']])
    data=np.array(data)
    np.save(TMP/'calibration.npy',np.linalg.lstsq(data[:,:6],data[:,6:],rcond=None)[0])
    # Radiation and massive neutrino energy density in H^2/(100 km/s/Mpc)^2.
    r=camb.get_background(params(FID[1],FID[2],.68))
    z=np.expm1(np.linspace(0,np.log1p(1100),2001))
    v=(r.hubble_parameter(z)/100)**2-FID[2]*(1+z)**3-r.get_Omega('de')*.68**2
    np.save(TMP/'radiation.npy',np.array([np.log1p(z),np.log(v)]))
def radiation(z):
    x,y=np.load(TMP/'radiation.npy')
    return np.exp(CubicSpline(x,y)(np.log1p(z)))

def prep_sn():
    folder=D/'sn/PantheonPlus'
    file=folder/'Pantheon+SH0ES.dat'
    a=np.loadtxt(file,skiprows=1,usecols=(2,6,8))
    cov=np.loadtxt(folder/'Pantheon+SH0ES_STAT+SYS.cov',skiprows=1).reshape(len(a),len(a))
    matrices=[]; counts=[]
    for cut in CUTS:
        m=a[:,0]>cut
        z,zh,mag=a[m].T
        w=np.linalg.inv(cov[np.ix_(m,m)])
        v=w.sum(axis=0)
        w-=np.outer(v,v)/v.sum()
        # Interpolate log(D_M/z) in log z. The projection preserves full SN covariance.
        design=CubicSpline(np.log(ZN),np.eye(len(ZN)))(np.log(z))
        design=np.column_stack([design,5*np.log10(z*(1+zh))-mag])
        matrices.append(design.T@w@design)
        counts.append(len(z))
    np.savez(TMP/'sn.npz',matrices=matrices,counts=counts)
    print('SN counts',counts)

def readbao():
    alldata=[]
    for f,c in [('desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt','desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt'),
                ('sdss_DR12_LRG_BAO_DMDH.dat','sdss_DR12_LRG_BAO_DMDH_covtot.txt'),
                ('sdss_DR16_LRG_BAO_DMDH.dat','sdss_DR16_LRG_BAO_DMDH_covtot.txt'),
                ('sdss_DR16_QSO_BAO_DMDH.txt','sdss_DR16_QSO_BAO_DMDH_covtot.txt')]:
        u=np.loadtxt(B/f,dtype=str)
        alldata.append((u,np.loadtxt(B/c)))
    a=np.vstack([u for u,c in alldata]+[np.array([['0.15','','DV'],['0.845','','DV'],['2.334','','DM'],['2.334','','DH']])])
    return a[:,0].astype(float),np.array([{'DV':0,'DM':1,'DH':2}[s[:2]] for s in a[:,2]]),a[:-4,1].astype(float),block_diag(*[c for u,c in alldata])
ZBAO,OBT,OBS,COV=readbao()
INV=np.linalg.inv(COV)
def bao_prediction(dm,dh,rd):
    a=dm/rd;b=dh/rd
    return np.where(OBT==0,np.cbrt(a*a*b*ZBAO),np.where(OBT==1,a,b))
mgschi=np.loadtxt(B/'sdss_MGS_prob.txt')
mgs=UnivariateSpline(np.linspace(.8005,1.1985,len(mgschi)),mgschi,s=0,ext=3)
xe,ye=np.loadtxt(B/'sdss_DR16_ELG_BAO_DVtable.txt').T
elg=UnivariateSpline(xe,-2*np.log(ye),s=0,ext=3)
lya=[]
for file in ('LYAUTO','LYxQSO'):
    gx,gy,val=np.loadtxt(B/('sdss_DR16_'+file+'_BAO_DMDHgrid.txt')).T
    nx,ny=np.unique(gx),np.unique(gy)
    lya.append(RectBivariateSpline(nx,ny,-2*np.log(val).reshape(len(nx),len(ny))))
def baochi(pred):
    r=pred[...,:-4]-OBS
    terms=r*(r@INV)
    mg,el,x,y=pred[...,-4:].T
    t=mg/4.29720761315
    a=np.where((t>=.8005)&(t<=1.1985),mgs(t),np.inf)
    b=np.where((el>=xe[0])&(el<=xe[-1]),elg(el),np.inf)
    sd=terms[...,13:].sum(-1)+b+sum(l.ev(x,y) for l in lya)
    return np.stack([terms[...,:13].sum(-1),sd+a,sd],axis=-1)
def snchi(dm,mat):
    s=5*np.log10(dm/ZN/4500.)
    x=np.concatenate([s,np.ones(s.shape[:-1]+(1,))],axis=-1)
    return np.stack([((x@w)*x).sum(-1) for w in mat],axis=-1)

if __name__=='__main__':
    calibrate()
    prep_sn()
