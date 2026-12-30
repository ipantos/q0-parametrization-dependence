"""Recompute all 48 original posterior summaries with multiplicity weights and audit the new likelihood."""
from posterior import *
import json,csv,re
def write(name,rows):
    with open(OUT/name,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
def quantile(x,w,ps):
    i=np.argsort(x)
    return np.interp(ps,np.cumsum(w[i])/np.sum(w),x[i])
def stats(q,w):
    w=w/np.sum(w)
    mu=w@q
    a,b,c,d,e=quantile(q,w,[.025,.15865,.5,.84135,.975])
    return dict(mean=mu,sd=np.sqrt(w@(q-mu)**2),lo95=a,lo68=b,median=c,hi68=d,hi95=e,p_positive=w@(q>0))
def baserow(name):
    if 'mean_' in name:return 'gp_'+name[3:].replace('mean_','_')
    return 'fit_'+name
def analyze():
    repo=TMP/'baseline'
    source=json.loads((repo/'analysis/results.json').read_text())|json.loads((repo/'analysis/results_nobao.json').read_text())
    fid=camb.get_background(params(FID[1],FID[2],.68))
    onu=fid.get_Omega('nu')*.68**2
    orad=(fid.get_Omega('neutrino')+fid.get_Omega('photon'))*.68**2
    results=[];audit=[]
    for file in sorted(repo.glob('*/chains/*/chain.1.txt')):
        key=baserow(file.parent.name)
        ref=source[key]['q0']
        with open(file) as f:header=f.readline().split()[1:]
        data=np.loadtxt(file)
        data=data[int(len(data)*.30):]
        r=dict(zip(header,data.T))
        n=len(data);w=r['weight'].copy()
        h=r['H0']/100
        w0=r.get('w_z0',r.get('w',-np.ones(n)))
        q=.5*(r['Om']+onu/h**2)+orad/h**2+.5*(1+3*w0)*(1-r['Om']-(onu+orad)/h**2)
        qcol=r.get('q0',q)
        stat=stats(qcol,w)
        results.append(dict(run=key,rows=n,**stat,delta_mean=stat['mean']-ref['mean'],delta_sd=stat['sd']-ref['sd'],max_formula_diff=np.max(abs(q-qcol))))
        m=key.split('_')[1]
        if key.startswith('gp_') and m not in ('LCDM','wCDM','CPL'):continue
        for k in (n//10,n//2,n*9//10):
            if key.startswith('gp_'):
                if m!='LCDM':continue
                pars=np.array([r['w'+str(i)][k] for i in range(11)])+1
                model='GP_1.2_0.6' # node values already supplied, same spline for every kernel
            else:
                pars=np.array([w0[k],r.get('wa',r.get('w1p',np.zeros(n)))[k]])
                model=m
            qj,yy,ba,dm=exact(model,h[k],r['ombh2'][k],r['Om'][k]*h[k]**2,pars)
            ib=0 if 'DESI' in key else 1
            audit.append(dict(run=key,kept_index=k,dq=qj-qcol[k],dchi_CMB=yy@yy-r['chi2__cmb_compressed'][k],dchi_BAO=baochi(ba)[ib]-r['chi2__BAO'][k] if 'chi2__BAO' in r else 0.,dchi_SN=snchi(dm,SN)[0]-r['chi2__SN'][k]))
    write('archive_posteriors.csv',results);write('likelihood_checks.csv',audit)
    print('Archived fits and spot checks',len(results),len(audit))
    for group,keys in [(results,['delta_mean','delta_sd','max_formula_diff']),(audit,['dq','dchi_CMB','dchi_BAO','dchi_SN'])]:
        for k in keys:
            v=max(group,key=lambda row:abs(row[k]))
            print(k,v['run'],v[k])
    assert len(results)==48
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    analyze()
