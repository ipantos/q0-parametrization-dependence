"""Reproduce the q0 revision. Run with Python 3.12 from the package root."""
from pathlib import Path
import argparse, csv, hashlib, subprocess, sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TMP=ROOT/'tmp'/'submission'
DATA=TMP/'likelihoods'/'data'
def command(*args,cwd=ROOT):
    print('>',*args,flush=True)
    subprocess.run([str(x) for x in args],cwd=cwd,check=True)
def script(name,*args):
    command(sys.executable,'-u',HERE/'analysis'/(name+'.py'),*args)
def checkout(folder,repo,rev):
    if not folder.exists():
        folder.parent.mkdir(parents=True,exist_ok=True)
        command('git','init','-q',folder)
        command('git','-C',folder,'remote','add','origin','https://github.com/'+repo+'.git')
        command('git','-C',folder,'fetch','--depth','1','origin',rev)
        command('git','-C',folder,'checkout','--detach','FETCH_HEAD')
    head=subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
    if head!=rev:raise RuntimeError('Expected commit '+rev+' at '+str(folder))
def fetch():
    checkout(TMP/'baseline','ipantos/q0-parametrization-dependence','78b20f93be946555221f6ce35647ca64b411d902')
    checkout(DATA/'bao','CobayaSampler/bao_data','b7b8a36e9bccb063081f811f323cada21ab5fbdd')
    checkout(DATA/'sn','CobayaSampler/sn_data','61d96434cafc2770928322c38e5a750e686368ae')
def build(workers):
    TMP.mkdir(exist_ok=True,parents=True)
    (HERE/'results').mkdir(exist_ok=True)
    fetch()
    script('physics')
    script('archive')
    script('sample','--workers',workers)
    script('sample','--models','JBP','GP_0.3_0.9','CPL','--seeds',10,11,12,13,'--size',9216,'--workers',workers)
    script('diagnostics')
    script('checks','prior','accuracy','sn')
    script('stress')
    script('mocks','--workers',workers)
    script('refine','--workers',workers)
    script('figures')
    verify()
def verify():
    def read(name,n=None):
        with open(HERE/'results'/(name+'.csv'),encoding='utf-8') as f: r=list(csv.DictReader(f))
        if n is not None:assert len(r)==n,(name,len(r))
        return r
    old=read('archive_posteriors',48)
    assert max(abs(float(r[k])) for r in old for k in ('delta_mean','delta_sd'))<1.e-6
    ar=read('likelihood_checks',75)
    assert max(abs(float(r[k])) for r in ar for k in ('dchi_CMB','dchi_BAO','dchi_SN'))<.002
    assert max(abs(float(r['dchi'])) for r in read('sn_projection',288))<.001
    assert max(abs(float(r[k])) for r in read('accuracy',168) for k in ['dcmb','ddesi','dsdss','dsn'])<.1
    post=read('posteriors',60)
    assert len({(r['model'],r['bao'],r['sn']) for r in post})==60
    assert all(0<=float(r['p_positive'])<=1 and int(r['n_chains'])==4 and float(r['lo95'])<=float(r['lo68'])<=float(r['median'])<=float(r['hi68'])<=float(r['hi95']) for r in post)
    assert max(float(r['max_rhat']) for r in post)<1.01
    assert min(float(r['ess']) for r in post)>3000
    for r in read('qz',620):
        if float(r['z'])==0:
            s=next(t for t in post if all(t[k]==r[k] for k in ['model','bao','sn']))
            assert abs(float(s['mean'])-float(r['mean']))<1e-8
    for r in read('redshift',210):
        if r['cut']=='0.01' and r['bao']!='SDSS-MGS':
            s=next(t for t in post if t['sn']=='PP' and all(t[k]==r[k] for k in ['model','bao']))
            assert abs(float(s['mean'])-float(r['mean']))<1e-8
    mocks=read('mock_final',402)
    assert min(float(r['ess']) for r in mocks)>200
    print('PASS. Archived summaries, likelihood tests, intervals, chain checks, mock ESS and figure inputs verified.')
    print('New realizations or different numeric libraries can change the last digits. Check prose values before reuse.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fetch','all','figures','verify'])
    parser.add_argument('--workers',type=int,default=5)
    opts=parser.parse_args()
    if opts.stage=='fetch':fetch()
    elif opts.stage=='all':build(opts.workers)
    elif opts.stage=='figures':script('figures')
    elif opts.stage=='verify':verify()
