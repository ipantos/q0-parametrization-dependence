"""Table I: q0, 95% interval and deceleration probability (percent) for the six parametric models and the four GPs.
The parametric rows are read from auxiliary_files/fixed_mean_analysis, the GP rows from results/posteriors.csv."""
import csv
from pathlib import Path
R=Path(__file__).resolve().parents[1]
read=lambda f:{(r['model'],r['bao'],r['sn']):r for r in csv.DictReader(open(f))}
par=read(R.parent/'auxiliary_files/fixed_mean_analysis/results/posteriors.csv')
gp=read(R/'results/posteriors.csv')
rows=[(m,m,par) for m in ('LCDM','wCDM','CPL','BA','JBP','LOG')]
rows+=[('GP-S','GP_0.3_0.9',gp),('GP-M','GP_1.2_0.6',gp),('GP-L','GP_5_0.3',gp),('GP-F','GP_free',gp)]
with open(R/'results/table_I.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['bao','model']+[c+s for s in ('','_with_Pantheon+') for c in ('q0','sd','lo95','hi95','p_positive_percent')])
    for bao in ('DESI','SDSS'):
        for label,m,src in rows:
            line=[bao,label]
            for sn in ('no','PP'):
                r={k:float(v) for k,v in src[m,bao,sn].items() if k in ('mean','sd','lo95','hi95','p_positive')}
                p=100*r['p_positive']
                line+=['%.3f'%r['mean'],'%.3f'%r['sd'],'%.2f'%r['lo95'],'%.2f'%r['hi95'],'<0.1' if p<.1 else '%.1f'%p]
            out.writerow(line)
