from pathlib import Path
import numpy as np,json,hashlib,pandas as pd
from scipy.stats import beta
D=Path(__file__).resolve().parent;v=np.load(D/'locked/observations.npz');r=json.loads((D/'locked/record.json').read_bytes());n=500
assert r['protocol']==hashlib.sha256((D/'lock500.md').read_bytes()).hexdigest()
assert len(v['different'])==n and not v['different'].any() and r['fixed']['output']==r['guard']['output'] and r['fixed']['cache']==r['guard']['cache']
assert np.array_equal(v['fixed_ps'],v['guard_ps']) and np.array_equal(v['fixed_err'],v['guard_err'])
rows=[]
for m in ('ca','fixed','guard'):
 a=r[m];sz=v['161' if m=='ca' else '167'];e=v[m+'_err'];w=v[m+'_width'];l=v['ca_ps']-v[m+'_ps'];f=int(sum(e>0));assert len(e)==n and np.all(l[e==0]==0) and np.isfinite(l).all()
 rows.append(dict(arm=m,n=n,bytes=int(sz.sum()),saving=100*(1-sz.sum()/v['161'].sum()),fail=f,upper95=100*beta.ppf(.95,f+1,n-f),psnr=v[m+'_ps'].mean(),loss=l.mean(),worst=l.max(),gt1=sum(l>1),gt5=sum(l>5),restart32=sum(w>=32) if m=='guard' else 0,restart128=sum(w==128) if m=='guard' else 0,side=a['side'],cpu=a['cpu'],synthesis=a['synthesis'],total=a['total'],relative=a['total']/r['ca']['total']))
x=pd.DataFrame(rows);x.to_csv(D/'locked/results.csv',index=False);print(x.round(6).to_string(index=False));print('upper disagreement %',100*beta.ppf(.95,1,500),'speed',r['fixed']['cpu']/r['guard']['cpu'],r['fixed']['total']/r['guard']['total'])
