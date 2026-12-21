from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from scipy.stats import beta
D=Path(__file__).parent;rows=[];r=[];modes=['ca','f8','f16','f32','f128','n8','a8','a16','g8'];x={k:np.load(D/(k+'.npz')) for k in modes};a={m:json.loads((D/(m+'.json')).read_bytes()) for m in modes};assert len(set(a[m]['sha'] for m in modes[1:]))==1
for m in modes:
 v=x[m];st=v['stats'];e=v['err'];c=v['counts'];loss=v['loss'];assert np.isfinite(loss).all();f=int(e.sum());assert f==a[m]['failed'];s=a[m];n=len(e);assert n==1525
 if m in ['a8','n8','a16','g8']:
  idx=np.full(n,int(m[1:]))
  for b in [int(m[1:]),32]:
   src=x['f'+str(b)];i=(src['counts']==0)
   if m[0] in 'ag':i|=(src['stats'][:,5]<np.log(10))|(src['stats'][:,6]>np.log(1e6))
   if m=='g8':i|=(src['counts']==1)&(src['stats'][:,6]>0)
   idx[(idx==b)&i]=32 if b<32 else 128
  assert np.array_equal(idx,st[:,2]);
  for b in [8,16,32,128]:
   src=x['f'+str(b)];mask=idx==b;assert np.array_equal(src['err'][mask],e[mask]);assert np.array_equal(src['counts'][mask],c[mask]);assert np.allclose(src['loss'][mask],loss[mask],atol=1e-4)
 rows.append(dict(mode=m,fail=f,percent=100*f/n,upper=100*beta.ppf(.95,f+1,n-f),mean=loss.mean(),worst=loss.max(),over1=sum(loss>1),no_match=sum(c==0),unique_wrong=sum((c==1)&e),multi_wrong=sum((c>1)&e),rescued=sum(x['f128']['err']&~e),new_error=sum(~x['f128']['err']&e),n32=sum(st[:,2]>=32),n128=sum(st[:,2]==128),side=s['side'],cpu=s['cpu'],synth=s['synth'],total=s['total'],ratio=s['total']/a['ca']['total'],speed=a['f128']['cpu']/s['cpu'],gpu=s['gpu_MiB'],pass_quality=f<=15 and loss.mean()<=.01,pass_cost=s['total']<2*a['ca']['total']))
y=pd.DataFrame(rows);y.to_csv(D/'adaptive.csv',index=False);print(y.round(6).to_string(index=False))
