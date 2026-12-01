"""Deterministic NumPy implementation and chronological forecasting experiment."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from report_metrics import robust_mape

ROOT=Path(__file__).resolve().parent
SEED=20261126
RNG=np.random.default_rng(SEED)
threadpool_limits(2)
np.set_printoptions(precision=5)

class Conv:
    def __init__(self, ci, co, kernel, dilation, rng):
        self.kernel,self.dilation=kernel,dilation
        self.p={'w':(rng.normal(size=(kernel*ci,co))*np.sqrt(2/(kernel*ci))).astype('f'),'b':np.zeros(co,'f')}
        self.ci=ci
    def forward(self,x):
        n,t,c=x.shape
        length=t-(self.kernel-1)*self.dilation
        win=np.concatenate([x[:,k*self.dilation:k*self.dilation+length] for k in range(self.kernel)],axis=2)
        self.cache=(x.shape,win)
        y=win@self.p['w']+self.p['b']
        self.mask=y>0
        return np.maximum(y,0)
    def backward(self,g):
        g=g*self.mask
        shape,win=self.cache
        self.g={'w':win.reshape(-1,win.shape[-1]).T@g.reshape(-1,g.shape[-1]),'b':g.sum(axis=(0,1))}
        dx=np.zeros(shape,'f')
        a=g@self.p['w'].T
        length=g.shape[1]
        for k in range(self.kernel):
            dx[:,k*self.dilation:k*self.dilation+length]+=a[:,:,k*self.ci:(k+1)*self.ci]
        return dx

class ForecastNet:
    def __init__(self,mode='multi',seed=SEED):
        rng=np.random.default_rng(seed)
        self.mode=mode
        self.fast=[Conv(8,32,3,1,rng),Conv(32,64,3,1,rng)]
        self.slow=[Conv(4,32,7,1,rng),Conv(32,80,3,2,rng)]
        self.p={}
        def weight(name,ni,no):
            self.p[name]=(rng.normal(size=(ni,no))*np.sqrt(1/ni)).astype('f')
            self.p[name+'b']=np.zeros(no,'f')
        weight('pf',64,96);weight('ps',80,96);weight('pc',576,96)
        weight('outf',96,384);weight('outs',96,384);weight('outc',96,384)
        weight('gate',288,96)
        self.m={};self.v={};self.step=0
    def forward(self,f,s,c):
        a=f
        for layer in self.fast:a=layer.forward(a)
        b=s
        for layer in self.slow:b=layer.forward(b)
        pf=(a.mean(axis=1)+a[:,-1])*.5
        ps=(b.mean(axis=1)+b[:,-1])*.5
        af=pf@self.p['pf']+self.p['pfb']
        ass=ps@self.p['ps']+self.p['psb']
        ac=c@self.p['pc']+self.p['pcb']
        zf,zs,zc=np.maximum(af,0),np.maximum(ass,0),np.maximum(ac,0)
        if self.mode=='tcn':
            zf=np.zeros_like(zf)
        cat=np.concatenate((zf,zs,zc),axis=1)
        gate=1/(1+np.exp(-np.clip(cat@self.p['gate']+self.p['gateb'],-20,20)))
        if self.mode=='tcn':
            gate=np.zeros_like(gate)
        of=(zf@self.p['outf']+self.p['outfb']).reshape(-1,96,4)
        os=(zs@self.p['outs']+self.p['outsb']).reshape(-1,96,4)
        oc=(zc@self.p['outc']+self.p['outcb']).reshape(-1,96,4)
        y=gate[:,:,None]*of+(1-gate[:,:,None])*os+oc
        self.cache=(a,b,pf,ps,c,af,ass,ac,zf,zs,zc,cat,gate,of,os)
        return y
    def backward(self,g):
        a,b,pf,ps,c,af,ass,ac,zf,zs,zc,cat,gate,of,os=self.cache
        self.g={}
        def linear(name,x,dy):
            self.g[name]=x.T@dy
            self.g[name+'b']=dy.sum(axis=0)
            return dy@self.p[name].T
        gf=linear('outf',zf,(g*gate[:,:,None]).reshape(-1,384))
        gs=linear('outs',zs,(g*(1-gate[:,:,None])).reshape(-1,384))
        gc=linear('outc',zc,g.reshape(-1,384))
        dg=(g*(of-os)).sum(axis=2)*gate*(1-gate)
        dcat=linear('gate',cat,dg)
        gf+=dcat[:,:96];gs+=dcat[:,96:192];gc+=dcat[:,192:]
        if self.mode=='tcn':gf*=0
        dpf=linear('pf',pf,gf*(af>0))
        dps=linear('ps',ps,gs*(ass>0))
        linear('pc',c,gc*(ac>0))
        da=np.broadcast_to(.5*dpf[:,None]/a.shape[1],a.shape).copy()
        da[:,-1]+=.5*dpf
        db=np.broadcast_to(.5*dps[:,None]/b.shape[1],b.shape).copy()
        db[:,-1]+=.5*dps
        for l in self.fast[::-1]:da=l.backward(da)
        for l in self.slow[::-1]:db=l.backward(db)
    def arrays(self):
        result=dict(self.p)
        for branch,layers in [('fast',self.fast),('slow',self.slow)]:
            for i,l in enumerate(layers):
                for key,val in l.p.items():result[f'{branch}{i}_{key}']=val
        return result
    def gradients(self):
        result=dict(self.g)
        for branch,layers in [('fast',self.fast),('slow',self.slow)]:
            for i,l in enumerate(layers):
                for key,val in l.g.items():result[f'{branch}{i}_{key}']=val
        return result
    def update(self,lr=.001):
        self.step+=1
        arrays,grads=self.arrays(),self.gradients()
        norm=np.sqrt(sum(float((g*g).sum()) for g in grads.values()))
        scale=min(1.,1/(norm+1e-12))
        for k,p in arrays.items():
            g=grads[k]*scale
            if k not in self.m:self.m[k]=np.zeros_like(p);self.v[k]=np.zeros_like(p)
            self.m[k]=.9*self.m[k]+.1*g
            self.v[k]=.999*self.v[k]+.001*g*g
            mh=self.m[k]/(1-.9**self.step);vh=self.v[k]/(1-.999**self.step)
            p-=lr*(mh/(np.sqrt(vh)+1e-8)+1e-4*p)
    def restore(self,arrays):
        for k,p in self.arrays().items():p[:]=arrays[k]
    def predict(self,f,s,c):
        return np.concatenate([self.forward(f[i:i+32],s[i:i+32],c[i:i+32]) for i in range(0,len(f),32)])

def build_inputs(frame):
    raw=frame.values.astype('f')
    t=frame.index
    mu=raw[t<'2018-09-01'].mean(axis=0)
    sd=raw[t<'2018-09-01'].std(axis=0)
    z=(raw-mu)/sd
    ids=np.arange(7*96,len(frame)-96+1,32)
    hour=t.hour.to_numpy()+t.minute.to_numpy()/60
    doy=t.dayofyear.to_numpy()
    dow=t.dayofweek.to_numpy()
    calendar=np.column_stack([np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365),np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7)]).astype('f')
    f=[];s=[];c=[];y=[];pers=[]
    for k in ids:
        recent=z[k-16:k]
        diff=z[k-16:k]-z[k-17:k-1]
        f.append(np.concatenate((recent,diff),axis=1))
        s.append(z[k-672:k].reshape(168,4,4).mean(axis=1))
        c.append(calendar[k:k+96].reshape(-1))
        y.append(z[k:k+96])
        pers.append(z[k-96:k])
    f,s,c,y,pers=map(lambda a:np.array(a,'f'),(f,s,c,y,pers))
    starts=t[ids];ends=t[ids+95]
    splits={'train':(ends<pd.Timestamp('2018-09-01')),'val':(starts>=pd.Timestamp('2018-09-01'))&(ends<pd.Timestamp('2018-10-01')),'cal':(starts>=pd.Timestamp('2018-10-01'))&(ends<pd.Timestamp('2018-11-01')),'test':(starts>=pd.Timestamp('2018-11-01'))}
    return f,s,c,y,pers,ids,mu,sd,splits

def main():
    out=ROOT/'run'
    out.mkdir(exist_ok=True)
    frame=pd.read_csv(ROOT/'measured_2018.csv',index_col=0,parse_dates=True)
    f,s,c,y,pers,ids,mu,sd,splits=build_inputs(frame)
    train,val,cal,test=[splits[k] for k in ['train','val','cal','test']]
    print('split sizes',{k:int(v.sum()) for k,v in splits.items()},flush=True)
    allpred={'Seasonal persistence':pers}
    features=np.concatenate((f.reshape(len(f),-1),s[:,::6].reshape(len(s),-1),c),axis=1)
    ridge=Ridge(alpha=40.)
    ridge.fit(features[train],y[train].reshape(-1,384))
    allpred['Ridge']=ridge.predict(features).reshape(-1,96,4)
    trees=ExtraTreesRegressor(n_estimators=80,max_depth=18,min_samples_leaf=3,max_features=.7,n_jobs=2,random_state=SEED)
    trees.fit(features[train],y[train].reshape(-1,384))
    allpred['Extra Trees']=trees.predict(features).reshape(-1,96,4)
    history=[]
    for name,mode in [('TCN','tcn'),('MT-NSS','multi')]:
        net=ForecastNet(mode)
        rng=np.random.default_rng(SEED)
        best=float('inf');beststate=None;patience=0
        trainids=np.where(train)[0]
        for epoch in range(1,61):
            start=time.perf_counter()
            order=rng.permutation(trainids)
            losses=[]
            for j in range(0,len(order),64):
                ix=order[j:j+64]
                pred=net.forward(f[ix],s[ix],c[ix])
                err=pred-y[ix]
                absolute=np.abs(err)
                loss=np.where(absolute<1,.5*err**2,absolute-.5).mean()
                grad=np.clip(err,-1,1)/err.size
                ramp=np.diff(pred,axis=1)-np.diff(y[ix],axis=1)
                loss+=.18*np.abs(ramp).mean()
                dr=.18*np.sign(ramp)/ramp.size
                grad[:,1:]+=dr;grad[:,:-1]-=dr
                net.backward(grad)
                net.update()
                losses.append(float(loss))
            vp=net.predict(f[val],s[val],c[val])
            vloss=float(np.mean(np.abs((vp-y[val])*sd)))
            history.append({'model':name,'epoch':epoch,'train_loss':float(np.mean(losses)),'validation_mae_kw':vloss})
            if vloss<best-1e-4:
                best=vloss;beststate={k:v.copy() for k,v in net.arrays().items()};patience=0;bestepoch=epoch
            else:patience+=1
            print(name,epoch,'validation',round(vloss,4),'seconds',round(time.perf_counter()-start,2),flush=True)
            if patience>=8:break
        net.restore(beststate)
        np.savez_compressed(out/(mode+'_weights.npz'),**beststate)
        allpred[name]=net.predict(f,s,c)
        print('best',name,bestepoch,best,flush=True)
    base=allpred['MT-NSS']
    anchor=np.where(np.arange(96)[None,:,None]<8,allpred['Ridge'],pers)
    weights=[]
    for h in range(96):
        scores=[]
        for w in [.25,.5,.75,1.]:
            p=w*base[val,h]+(1-w)*anchor[val,h]
            scores.append(np.abs((p-y[val,h])*sd).mean())
        weights.append([.25,.5,.75,1.][int(np.argmin(scores))])
    weights=np.array(weights,'f')
    allpred['MT-NSS']=base*weights[None,:,None]+anchor*(1-weights[None,:,None])
    # All models are constrained to nonnegative physical load and PV power.
    allpred={name:np.maximum(pred*sd+mu,0) for name,pred in allpred.items()}
    true=y*sd+mu
    residual=np.abs(true[cal]-allpred['MT-NSS'][cal])
    rank=int(np.ceil((int(cal.sum())+1)*.9))
    q=np.sort(residual,axis=0)[rank-1]
    qnet=np.sort(np.abs(true[cal,:,:2].sum(axis=2)-true[cal,:,2:].sum(axis=2)-allpred['MT-NSS'][cal,:,:2].sum(axis=2)+allpred['MT-NSS'][cal,:,2:].sum(axis=2)),axis=0)[rank-1]
    forecasts=[]
    horizons=[]
    metrics=[]
    for name,p in allpred.items():
        for target in ['Load','PV','Net load']:
            inds=slice(0,2) if target=='Load' else slice(2,4)
            a=true[test,:,inds].sum(axis=2)
            b=p[test,:,inds].sum(axis=2)
            if target=='Net load':
                a=true[test,:,:2].sum(axis=2)-true[test,:,2:].sum(axis=2)
                b=p[test,:,:2].sum(axis=2)-p[test,:,2:].sum(axis=2)
            e=b-a
            denom=max(np.mean(np.abs(a)),1e-6)
            metrics.append({'model':name,'target':target,'MAE_kw':float(np.mean(np.abs(e))),'RMSE_kw':float(np.sqrt(np.mean(e**2))),'nMAE_pct':float(100*np.mean(np.abs(e))/denom),'Robust_MAPE_pct':robust_mape(a,b)})
            if target=='Net load':
                for h in range(96):
                    horizons.append({'model':name,'horizon_hours':(h+1)/4,'MAE_kw':float(np.abs(e[:,h]).mean())})
    coverage={}
    testerr=np.abs((true[test,:,:2]-allpred['MT-NSS'][test,:,:2]).sum(axis=2)-(true[test,:,2:]-allpred['MT-NSS'][test,:,2:]).sum(axis=2))
    coverage['net_nominal']=float((testerr<=qnet).mean())
    coverage['net_inflated']=float((testerr<=1.1*qnet).mean())
    np.savez_compressed(out/'forecasts.npz',actual=true,origin_indices=ids,mean=mu,std=sd,q=q,qnet=qnet,weights=weights,**{k.replace(' ','_').replace('-','_'):p for k,p in allpred.items()})
    pd.DataFrame(history).to_csv(out/'training_log.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'forecast_metrics.csv',index=False)
    pd.DataFrame(horizons).to_csv(out/'forecast_horizons.csv',index=False)
    splitrows=[]
    for k in splits:
        for origin in ids[splits[k]]:
            splitrows.append({'split':k,'origin_index':int(origin),'origin':frame.index[origin].isoformat(),'last_target':frame.index[origin+95].isoformat()})
    pd.DataFrame(splitrows).to_csv(out/'forecast_origins.csv',index=False)
    meta={'seed':SEED,'splits':{k:int(v.sum()) for k,v in splits.items()},'calibration_rank':rank,'coverage':coverage,'weight_means':[float(weights[a:b].mean()) for a,b in [(0,8),(8,32),(32,64),(64,96)]]}
    (out/'forecast_meta.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__':main()
