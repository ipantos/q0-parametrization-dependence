"""Weighted statistics and CSV output."""
import csv
import numpy as np
from physics import OUT
def write(name,rows):
    OUT.mkdir(exist_ok=True)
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
