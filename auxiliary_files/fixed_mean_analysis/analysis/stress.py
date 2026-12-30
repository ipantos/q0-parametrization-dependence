from diagnostics import *
# Stress tests for the high-redshift extrapolation and the common slope prior.
def stress():
    rows=[]
    for m in ['LOG','CPL','JBP','BA']:
        d=get(m,seeds_for(m))
        for survey,b in enumerate(['DESI','SDSS']):
            for cut in (None,0):
                lw=logw(d,survey,cut)
                w=normalized(lw)
                tests=[('match_at_%.1f'%z, (lambda dw,j: (dw>=-3*j)&(dw<=2*j))(wz(z,0.,d['param'][:,1],m),wz(z,0.,1.,'JBP'))) for z in (.3,.5,1.)]
                if m=='LOG':tests.append(('log_w1_le_0.10',d['param'][:,1]<=.10))
                for label,mask in tests:
                    st=describe(np.where(mask,lw,-np.inf),d['q'])
                    rows.append(dict(model=m,bao=b,sn='no' if cut is None else 'PP',test=label,retained=w@mask,
                                delta=st['mean']-w@d['q'],**st))
    write('stress.csv',rows)
if __name__=='__main__':stress()
