from pathlib import Path
import json,numpy as np,pandas as pd,itertools
D=Path(__file__).resolve().parent;R=D.parent;T=R/'dataC';N=R/'city24';names=['tab','lat','rgb'];keys=['','lat','rgb'];al={3:.002,4:.005,5:.01,6:.02,7:.03}
def arm(m,i):return np.load((N if m else T)/f'C3a{i}r1{keys[m]}.npz')
rows=[];groups=[];audit=[];cross=[];joint=[]
for ds,base,rates in [('KITTI',R/'dataK',[3,6,11,22]),('City',T,[4.5,10,16,32])]:
 for j,r in enumerate(rates):
  for i,a in al.items():
   b=np.load(base/f'{ds[0]}{j}a0r0.npz')['sizes'];u=np.load(base/f'{ds[0]}{j}a{i}r1.npz')['sizes'];delta=b-u;rows.append([ds,r,a,len(b),b.sum(),u.sum(),delta.mean(),sum(delta<0),sum(delta==0),sum(delta==1),sum(delta>1),*np.percentile(delta,[0,25,50,75,100])])
for i in [6,7]:
 obs=[]
 for m,name in enumerate(names):
  f=arm(m,i);bad=f['verified']>0;raw=f['raw']>0;cnt=f['counts'];w1=(cnt==1)&bad;u=cnt==0;lb=sum(u)+sum(w1);ub=sum(bad);pr=np.loadtxt(D/(name+str(i)+'.stats'))[:,2].astype(bool) if (D/(name+str(i)+'.stats')).exists() else (np.loadtxt(R/'bench25'/(name+'0.stats'))[:,2].astype(bool) if i==6 else None)
  for mode,mask in zip(['none','one','many'],[u,cnt==1,cnt>=2]):groups.append([al[i],name,mode,sum(mask),sum(mask&bad)])
  if pr is None:continue
  assert np.all((u|w1)<=pr) and np.all(pr<=bad) and np.all(bad<=raw);obs.append((pr,raw,bad));audit.append([al[i],name,sum(raw),sum(u),sum(w1),lb,ub,sum(pr),sum(raw&~pr),sum(bad&~pr),sum(bad&pr&~u)])
  if i==6 and (D/(name+'6.cross')).exists():
   v=np.loadtxt(D/(name+'6.cross'));assert np.all(v[:,0]==~pr) and np.all(v[:,3+m]==raw) and np.all(v[:,6+m]==bad);print('diagonal',name,'paths',v[:,1].sum(),'max log error',v[:,2].max());
   for t,sc in enumerate(names):
    fail=v[:,3+t]>0;dec=v[:,6+t]>0;assert not np.any(pr&~dec);cross.append([name,sc,sum(~pr),sum(fail),sum(dec),sum(fail&~pr),sum(dec&~pr),sum(raw&~fail),sum(~raw&fail),sum(bad&~dec),sum(~bad&dec)])
 for a,b in itertools.combinations(range(len(obs)),2):
  mask=~obs[a][0]&~obs[b][0];joint.append([al[i],names[a],names[b],sum(mask),*[sum(obs[j][l]&mask) for l in [1,2] for j in [a,b]]])
for name,data,cols in [('bytes',rows,'dataset lambda5 alpha n caac sent mean longer equal one gt1 min q25 median q75 max'),('matches',groups,'alpha model matches images errors'),('trace',audit,'alpha model F U W1 lb ub P M A pruned_match'),('joint',joint,'alpha first second both raw1 raw2 checked1 checked2'),('cross',cross,'list score retained F Fp M A raw_gain raw_loss checked_gain checked_loss')]:
 if not data:continue
 df=pd.DataFrame(data,columns=cols.split());df.to_csv(D/(name+'.csv'),index=False);print(name,(df.query('alpha==.02') if name=='bytes' else df).to_string(index=False))
