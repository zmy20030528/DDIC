from pathlib import Path
import numpy as np,pandas as pd,json,subprocess as sp,hashlib,sys
D=Path(__file__).resolve().parent
for name in ['conventions','Bstats','Cstats']:sp.run([sys.executable,str(D/(name+'.py'))],check=True)
f=np.load(D/'flickr.npz');assert np.array_equal(np.sort(f['Fpairs'].flatten()),np.arange(224));rr=[]
for i,al,expected in [(5,.005,[3,1,1]),(6,.0075,[9,2,1]),(7,.01,[13,5,3]),(11,.03,[108,74,81])]:
 for r in [-1,0,1]:
  q,e=f[f'F{i}r{r}'].T;assert sum(e>0)==expected[r+1];rr.append([al,r,sum(e>0),q.mean(),(f['Fref']-q).mean()])
pd.DataFrame(rr,columns=['alpha','rule','fail','psnr','loss']).to_csv(D/'transfer.csv',index=False)
sha={Path(n).stem:h for h,n in (l.split() for l in (D/'output.sha256').read_text().splitlines())};assert sha['g8']==sha['f128']==sha['rgb6'];s=json.loads((D/'split.json').read_bytes());assert len(s['test'])==790 and len(s['train'])==1576 and not set(x for t in s['train'] for x in t)&set(x for t in s['test'] for x in t)
trace=pd.read_csv(D/'trace.csv');assert len(trace)==6 and np.all(trace.F==trace.P+trace.M) and np.all(trace.ub==trace.P+trace.A)
assert np.loadtxt(D/'rgb7.stats')[31,2]==1 and np.loadtxt(D/'rgb7.counts')[31]==1
print('A/B/C offline checks passed.')
