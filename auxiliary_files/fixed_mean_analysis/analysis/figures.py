"""Produce all figure sources (TikZ) and LaTeX table rows directly from the CSVs."""
from pathlib import Path
import csv
BASE=Path(__file__).resolve().parents[1]
P=BASE/'paper';P.mkdir(exist_ok=True)
def load(name):
    def f(t):
        try:return float(t)
        except:return t
    with open(BASE/'results'/(name+'.csv')) as r:return [{k:f(v) for k,v in row.items()} for row in csv.DictReader(r)]
def save(s,v):
    (P/(s+'.tex')).write_text('\n'.join(v)+'\n',encoding='utf-8')
p={(r['model'],r['bao'],r['sn']):r for r in load('posteriors')}
p0={(r['model'],r['bao'],r['sn']):r for r in load('prior_test')}
z=load('qz');c=load('redshift')
surveys=['DESI','SDSS']
def pm(r):
    return r"$%.3f\pm%.3f$"%(r['mean'],r['sd'])
def prob(r):
    return r'$<0.1$' if r['p_positive']<.001 else '%.1f'%(r['p_positive']*100)
def interval(r):
    return '$[%.2f,%.2f]$'%(r['lo95'],r['hi95'])
def row(*args):
    return ' & '.join(args)+r'\\'
names={'LCDM':r'$\Lambda$CDM','wCDM':r'$w$CDM','CPL':'CPL','BA':'BA','JBP':'JBP','LOG':'Log',
       'GP_0.3_0.9':'GP-S','GP_1.2_0.6':'GP-M','GP_5_0.3':'GP-L'}
models=list(names)
panels={'DESI':'DESI DR2','SDSS':'SDSS DR16'}
out=[]
for survey in surveys:
    if out:out.append(r'\midrule')
    for i,m in enumerate(models):
        a,b=p[m,survey,'no'],p[m,survey,'PP']
        out.append(row(survey if not i else '',names[m],pm(a),interval(a),prob(a),pm(b),interval(b),prob(b)))
save('tab_main',out)
out=[]
for m in models[2:6]:
    a=[]
    for survey in surveys:
        r=p0[m,survey,'no']
        a.extend([prob(p[m,survey,'no']),prob(r),pm(r)])
    out.append(row(names[m],*a))
save('tab_prior',out)
out=[]
for ell in ['0.3','1.2','5']:
    if out:out.append(r'\midrule')
    for amp in ['0.3','0.6','0.9']:
        m='GP_'+ell+'_'+amp
        a=[]
        for survey in surveys:
            for tag in ['no','PP']:
                r=p[m,survey,tag]
                a.extend([pm(r),prob(r)])
        out.append(row(ell,amp,*a))
save('tab_grid',out)
out=[]
arch={r['run']:r for r in load('archive_posteriors')}
for m in models[:6]:
    out.append(row(names[m],*[val for survey in surveys+[''] for val in (pm(arch['fit_'+m+'_P_'+(survey+'_' if survey else '')+'PP']),pm(arch['gp_'+m+'_l1.2_s0.6_P_'+(survey+'_' if survey else '')+'PP']))]))
save('tab_original',out)
for survey in surveys:
    assert all(len([r for r in z if r['bao']==survey and r['sn']=='PP' and r['model']==m])==31 for m in ['CPL','GP_0.3_0.9'])
def pt(x,y):return '(%.4f,%.4f)'%(x,y)
def line(a,b,sty):fig.append(r'\draw['+sty+'] '+pt(*a)+' -- '+pt(*b)+';')
def label(x,y,t,k=''):
    fig.append(r'\node['+k+'] at '+pt(x,y)+' {'+t+'};')
def marker(x,y,k):
    cl=['inkblue','burnt','teal'][k]
    if k==0:fig.append(r'\fill['+cl+'] '+pt(x,y)+' circle (2.05pt);')
    if k==1:fig.append(r'\fill['+cl+'] '+pt(x-.066,y-.066)+' rectangle '+pt(x+.066,y+.066)+';')
    if k==2:fig.append(r'\fill['+cl+'] '+pt(x,y+.09)+' -- '+pt(x+.09,y)+' -- '+pt(x,y-.09)+' -- '+pt(x-.09,y)+' -- cycle;')
def legend(x,y,k,t,err=False):
    col=['inkblue','burnt','teal'][k]
    line((x-.3,y),(x+.3,y),col+',line width=.95pt'+(['',',dashed',',densely dotted'][k] if not err else ''))
    if err:marker(x,y,k)
    label(x+.36,y,t,'anchor=west')
def begin():
    global fig
    fig=[r'\begin{tikzpicture}[font=\sffamily\small,x=1cm,y=1cm,line cap=round]',r'\definecolor{inkblue}{HTML}{205695}',r'\definecolor{burnt}{HTML}{B74413}',r'\definecolor{teal}{HTML}{00806A}']
def end(name):
    fig.append(r'\end{tikzpicture}')
    save(name,fig)
begin()
legend(4.5,6.85,0,'CMB + BAO',True);legend(9,6.85,1,'CMB + BAO + Pantheon+',True)
for j,survey in enumerate(surveys):
    x=1.6+j*7.7
    X=lambda u:x+(u+1.35)*3.93
    label(x+3.5,6.22,panels[survey],r'font=\sffamily\bfseries')
    for v in [-1.25,-1.,-.75,-.5,-.25,0,.25]:
        line((X(v),.04),(X(v),5.89),'black!17' if v else 'black!65,dashed')
        label(X(v),-.235,'$%g$'%v,r'font=\sffamily\footnotesize')
    label(x+3.5,-.76,r'$q_0$')
    for i,m in enumerate(models):
        y=5.56-i*.64
        if not j:label(x-.1,y,names[m],'anchor=east')
        if i in (2,6):line((x,y+.32),(x+7.13,y+.32),'black!25')
        for k,t in enumerate(['no','PP']):
            a=p[m,survey,t]
            y1=y+.092-.184*k
            col=['inkblue','burnt'][k]
            lo,hi=X(a['lo68']),X(a['hi68'])
            line((lo,y1),(hi,y1),col+',line width=.9pt')
            for xs in (lo,hi):line((xs,y1-.05),(xs,y1+.05),col+',line width=.75pt')
            marker(X(a['median']),y1,k)
end('fig_posteriors')

begin()
legend(3.2,9.21,0,'CPL');legend(7.5,9.21,2,'GP-M');legend(11.9,9.21,1,'GP-S')
for j,survey in enumerate(surveys):
    for k,t in enumerate(['no','PP']):
        x=1.8+j*7.45;y=4.8-k*4.8
        X=lambda u:x+6.6*u/.8
        Y=lambda u:y+(u+1.4)*3.5/2.
        label(x+3.3,y+3.87,panels[survey]+(' + Pantheon+' if k else ' without SNe'),r'font=\sffamily\bfseries')
        for v in [-1.0,-.5,0,.5]:
            line((x,Y(v)),(x+6.6,Y(v)),'black!15')
            if not j: label(x-.07,Y(v),'$%g$'%v,'anchor=east')
        if not j:label(x-1.10,y+1.85,'$q(z)$','rotate=90')
        fig+=[r'\begin{scope}',r'\clip '+pt(x,y)+' rectangle '+pt(x+6.6,y+3.5)+';']
        tr=[]
        for m,col,style in [('GP_0.3_0.9','burnt','dashed'),('GP_1.2_0.6','teal','densely dotted'),('CPL','inkblue','solid')]:
            rr=[r for r in z if r['bao']==survey and r['model']==m and r['sn']==t and r['z']<=.80]
            path=lambda rs,key:' -- '.join(pt(X(r['z']),Y(r[key])) for r in rs)
            fig.append(r'\fill['+col+',opacity=.16] '+path(rr,'hi68')+' -- '+path(rr[::-1],'lo68')+' -- cycle;')
            tr.append(r'\draw['+col+',line width=1.05pt,'+style+'] '+path(rr,'median')+';')
        line((x,Y(0)),(x+6.6,Y(0)),'black!60,thin')
        fig.extend(tr);fig.append(r'\end{scope}')
        fig.append(r'\draw[black!45] '+pt(x,y)+' rectangle '+pt(x+6.6,y+3.5)+';')
        for u in [0,.2,.4,.6,.8]:
            label(X(u),y-.26,'$%g$'%u)
        if k:label(x+3.3,y-.68,r'Redshift $z$')
end('fig_history')
begin()
legend(2.4,6.15,0,'CPL',True);legend(6.7,6.15,2,'GP-M',True);legend(11.1,6.15,1,'GP-S',True)
for j,survey in enumerate(surveys):
    x=1.6+j*7.65
    X=lambda u:x+u*6.25/.3
    Y=lambda v:(v+1.6)*4.8/2.5
    label(x+3.24,5.46,panels[survey],r'font=\sffamily\bfseries')
    for v in [-1.5,-1.,-.5,0,.5]:
        line((x-.13,Y(v)),(x+6.55,Y(v)),'black!18' if v else 'black!65,dashed')
        if not j:label(x-.15,Y(v),'$%g$'%v,'anchor=east')
    if not j:label(x-1.19,2.4,'$q_0$','rotate=90')
    for v in [.01,.05,.10,.15,.20,.295]:
        label(X(v),-.24,'$%g$'%v,r'font=\sffamily\footnotesize')
    label(x+3.23,-.76,r'Minimum supernova redshift $z_{\rm cut}$')
    for k,m in enumerate(['CPL','GP_0.3_0.9','GP_1.2_0.6']):
        rr=[r for r in c if r['bao']==survey and r['model']==m]
        col=['inkblue','burnt','teal'][k]
        coords=[]
        for r in rr:
            xi=X(r['cut'])+[-.105,.105,0][k]
            yi=Y(r['median'])
            line((xi,Y(r['lo68'])),(xi,Y(r['hi68'])),col+',line width=.88pt')
            marker(xi,yi,k)
            coords.append(pt(xi,yi))
        fig.append(r'\draw['+col+',line width=.68pt] '+' -- '.join(coords)+';')
end('fig_cuts')
begin()
legend(2.4,6.35,0,r'$\Lambda$CDM mean',True)
legend(7.4,6.35,1,r'$w$CDM mean',True)
legend(12.1,6.35,2,'CPL mean',True)
for j,survey in enumerate(surveys):
    x=2.3+j*7.0
    X=lambda u:x+(u+.6)*9.1
    label(x+2.7,5.75,panels[survey]+r' + Pantheon+',r'font=\sffamily\bfseries')
    label(x+6.05,5.75,r'$\Delta\mu$')
    for v in [-.6,-.5,-.4,-.3,-.2,-.1,0]:
        line((X(v),.25),(X(v),5.37),'black!17')
        label(X(v),.03,'$%g$'%v,r'font=\sffamily\footnotesize')
    label(x+2.72,-.44,r'$q_0$')
    for i,(par,txt) in enumerate([('l5_s0.3','(5, 0.3)'),('l1.2_s0.6','(1.2, 0.6)'),('l0.3_s0.9','(0.3, 0.9)')]):
        y=4.57-i*1.72
        if not j:label(x-.12,y,txt,'anchor=east')
        vals=[]
        for k,m in enumerate(['LCDM','wCDM','CPL']):
            a=arch['gp_'+m+'_'+par+'_P_'+survey+'_PP']
            vals.append(a['mean'])
            y1=y+.36-.36*k
            col=['inkblue','burnt','teal'][k]
            lo,hi=X(a['mean']-a['sd']),X(a['mean']+a['sd'])
            line((lo,y1),(hi,y1),col+',line width=.95pt')
            for xs in (lo,hi):line((xs,y1-.064),(xs,y1+.064),col+',line width=.75pt')
            marker(X(a['mean']),y1,k)
        label(x+6.05,y,'%.3f'%(max(vals)-min(vals)))
label(1.26,5.75,r'$(\ell,\sigma_f)$')
end('fig_means')
