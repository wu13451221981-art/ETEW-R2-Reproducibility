"""Recompute day-ahead plans, communication events and realized dispatch."""
import hashlib
import json
import time
import struct
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.sparse import lil_matrix
from report_metrics import paired_statistics
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'run'
threadpool_limits(2)
DT=.25
CAP=np.array([1500.,1000.])
POWER=np.array([600.,450.])
EFF=.95
BRANCH=np.array([900.,1100.])
SEED=20261126
WEIGHTS=np.array([.001,.004,.004,.08,.08,.04])
THRESHOLDS=[.030,.045,.060,.080,.100,.140]
FRAME=pd.read_csv(ROOT/'measured_2018.csv',index_col=0,parse_dates=True)
RAW=FRAME.values
FORE=np.load(OUT/'forecasts.npz')
ORIGINS=FORE['origin_indices']
LOOKUP={int(origin):k for k,origin in enumerate(ORIGINS)}
SCALE80=.8*RAW[:,:2].sum()/RAW[:,2:].sum()
TRAIN_MIN=RAW[FRAME.index<pd.Timestamp('2018-09-01'),:2].min(axis=0)
DRCAP=np.array([.10,.08])*np.maximum(TRAIN_MIN,1)
TRAIN_LOAD_MAX=RAW[FRAME.index<pd.Timestamp('2018-09-01'),:2].sum(axis=1).max()
CHARGE=(1200.-TRAIN_LOAD_MAX)*CAP/CAP.sum()
HOUR=np.arange(96)/4
PRICE=np.select([HOUR<6,HOUR<16,HOUR<21],[.115,.185,.335],.205)
START=time.time()
plan_cache={}
TRACE_PHASE=None

def idx(day):
    return int(FRAME.index.get_loc(pd.Timestamp(day)))

def daily_prediction(day,forecast='MT_NSS'):
    return FORE[forecast][LOOKUP[idx(day)]].copy()

def planner(day,share=.8,robust=True,forecast='MT_NSS',validation=False):
    key=(day,share,robust,forecast,validation)
    if key in plan_cache:return plan_cache[key]
    multiplier=SCALE80*share/.8
    pred=daily_prediction(day,forecast)
    load=pred[:,:2];pv=pred[:,2:]*multiplier
    net=load-pv
    # 14 variables per period: imp, exp, c1,d1,c2,d2,dr1+,dr1-,dr2+,dr2-,cur1,cur2,E1,E2.
    count=14*96+1
    c=np.zeros(count);bounds=[]
    for t in range(96):
        offset=14*t
        c[offset:offset+14]=[PRICE[t]*DT,-.055*DT,.035*DT,.035*DT,.035*DT,.035*DT,.115*DT,.115*DT,.115*DT,.115*DT,.055*DT,.055*DT,0,0]
        bounds.extend([(0,1200),(0,1200),(0,CHARGE[0]),(0,600),(0,CHARGE[1]),(0,450),(0,DRCAP[0]),(0,DRCAP[0]),(0,DRCAP[1]),(0,DRCAP[1]),(0,pv[t,0]),(0,pv[t,1]),(.15*CAP[0],.9*CAP[0]),(.15*CAP[1],.9*CAP[1])])
    bounds.append((0,1200));c[-1]=.22
    ae=lil_matrix((96*3+4,count));be=np.zeros(96*3+4)
    au=lil_matrix((96*5,count));bu=np.zeros(96*5)
    for t in range(96):
        off=14*t
        ae[3*t,off:off+12]=[1,-1,-1,1,-1,1,1,-1,1,-1,-1,-1]
        be[3*t]=net[t].sum()
        for i,(ci,di,ei) in enumerate([(2,3,12),(4,5,13)]):
            ae[3*t+1+i,off+ei]=1
            ae[3*t+1+i,off+ci]=-EFF*DT
            ae[3*t+1+i,off+di]=DT/EFF
            if t:
                ae[3*t+1+i,off-14+ei]=-1
            else:be[3*t+1+i]=.5*CAP[i]
            if robust and t<95:
                if validation:
                    # Training residuals are used before the later October calibration block.
                    trainmask=ORIGINS+95<idx('2018-09-01')
                    residual=FORE['actual'][trainmask]-FORE['MT_NSS'][trainmask]
                    width=np.quantile(np.abs(residual[:,t,i]-multiplier*residual[:,t,i+2]),.9)
                else:
                    width=1.1*np.sqrt(FORE['q'][t,i]**2+(multiplier*FORE['q'][t,i+2])**2)
                reserve=min(.08*CAP[i],width*DT/EFF)
                bounds[off+ei]=(.15*CAP[i]+reserve,.9*CAP[i]-reserve)
        for i,(ci,di,dp,dm,cur) in enumerate([(2,3,6,7,10),(4,5,8,9,11)]):
            au[5*t+2*i,off+ci]=1;au[5*t+2*i,off+di]=-1
            au[5*t+2*i,off+dp]=-1;au[5*t+2*i,off+dm]=1;au[5*t+2*i,off+cur]=1
            au[5*t+2*i+1]=-au[5*t+2*i]
            bu[5*t+2*i]=BRANCH[i]-net[t,i]
            bu[5*t+2*i+1]=BRANCH[i]+net[t,i]
        au[5*t+4,off]=1;au[5*t+4,-1]=-1
    for i in range(2):
        ae[288+i,14*95+12+i]=1;be[288+i]=.5*CAP[i]
        for t in range(96):
            ae[290+i,14*t+6+2*i]=1
            ae[290+i,14*t+7+2*i]=-1
    sol=linprog(c,A_ub=au.tocsr(),b_ub=bu,A_eq=ae.tocsr(),b_eq=be,bounds=bounds,method='highs',options={'dual_feasibility_tolerance':1e-7,'primal_feasibility_tolerance':1e-7})
    if not sol.success:
        raise RuntimeError((key,sol.message))
    x=sol.x[:-1].reshape(96,14)
    baseline=np.column_stack((x[:,0]-x[:,1],x[:,3]-x[:,2],x[:,5]-x[:,4],x[:,6]-x[:,7],x[:,8]-x[:,9],-x[:,10]-x[:,11]))
    result=(baseline,pred,multiplier)
    plan_cache[key]=result
    return result

def b_for_energy(energy,target):
    difference=energy-target
    return np.where(difference>=0,difference*EFF/DT,difference/(EFF*DT))

def solve_box(target,base,lower,upper,weights=WEIGHTS):
    low=float(np.min(weights*(base-upper)))-1
    high=float(np.max(weights*(base-lower)))+1
    target=float(np.clip(target,lower.sum(),upper.sum()))
    for iteration in range(60):
        price=(low+high)/2
        u=np.clip(base-price/weights,lower,upper)
        error=u.sum()-target
        if abs(error)<1e-6:return u,iteration+1
        if error>0:low=price
        else:high=price
    return u,60

def simulate(day,method='Semantic',share=.8,threshold=.06,loss=.02,latency=.08,seed=SEED,validation=False,log=False,forecast='MT_NSS',robust=True,zoh=False):
    forced_triggers=None
    if zoh:
        _, reference_trace=simulate(day,method,share,threshold,loss,latency,seed,validation,True,forecast,robust,False)
        forced_triggers=reference_trace[['trigger_r1','trigger_r2']].to_numpy(dtype=bool)
    base,pred,multiplier=planner(day,share,robust,forecast,validation)
    actual=RAW[idx(day):idx(day)+96]
    load=actual[:,:2]
    pv=actual[:,2:]*multiplier
    true_n=load-pv
    pred_n=pred[:,:2]-pred[:,2:]*multiplier
    rng=np.random.default_rng(seed+pd.Timestamp(day).dayofyear)
    uniforms=rng.random((96,2))
    delays=rng.exponential(1.,(96,2))*latency
    energy=.5*CAP.copy()
    debt=np.zeros(2)
    residual=np.zeros(2)
    latest_n=pred_n[0].copy()
    raw_ref=pred_n[0].copy()
    age=np.zeros(2,int)
    records=[]
    messages=0
    bytes_total=0
    fail=0
    iterations=[]
    for t in range(96):
        start=energy.copy()
        soc=start/CAP
        current_resid=true_n[t]-pred_n[t]
        innovation=np.abs(current_resid-residual)/np.maximum(100.,np.abs(pred_n[t]))
        socrisk=np.maximum(.25-soc,0)+np.maximum(soc-.8,0)
        importance=.72*innovation+.16*socrisk+.12*np.minimum(age/6,1)
        if method in ['Central deterministic','Central robust']:
            trigger=np.ones(2,bool)
            received=trigger
            payload=240
        elif method=='Rule-based':
            trigger=np.zeros(2,bool);received=trigger;payload=0
        else:
            if method=='Periodic':trigger=np.ones(2,bool)
            elif method.startswith('Raw'):
                trigger=(np.abs(true_n[t]-raw_ref)>38)|(age>=6)|(t==0)
            else:trigger=(importance>threshold)|(age>=6)|(t==0)
            if forced_triggers is not None:
                trigger=forced_triggers[t]
            received=trigger&(uniforms[t]>=loss)&(delays[t]<=2.)
            payload=240 if method=='Raw 240B' else 72
        for node in np.flatnonzero(trigger):
            fields=[float(pred_n[t,node]),float(current_resid[node]),float(min(POWER[node],max((soc[node]-.15)*CAP[node]*EFF/DT,0.))),float(min(CHARGE[node],max((.9-soc[node])*CAP[node]/(DT*EFF),0.))),float(socrisk[node]),float(age[node]),float(t*900)]
            if payload==72:
                packet=struct.pack('<QQ7d',int(node),int(t),*fields)
            else:
                past=np.arange(idx(day)+t-23,idx(day)+t)
                history=RAW[past,node]-multiplier*RAW[past,node+2]
                packet=struct.pack('<30d',*(fields+history.tolist()))
            if len(packet)!=payload:
                raise RuntimeError('Serialized packet length mismatch')
        messages+=int(trigger.sum());bytes_total+=int(trigger.sum())*payload
        fail+=int((trigger&~received).sum())
        residual[received]=current_resid[received]
        latest_n[received]=true_n[t,received]
        raw_ref[received]=true_n[t,received]
        age=np.where(received,0,age+1)
        estimate=(latest_n.copy() if zoh or method.startswith('Raw') else pred_n[t]+residual)
        if method.startswith('Central'):estimate=true_n[t]
        remaining=95-t
        min_end=np.maximum(.15*CAP,.5*CAP-remaining*CHARGE*EFF*DT)
        max_end=np.minimum(.9*CAP,.5*CAP+remaining*POWER*DT/EFF)
        blo=np.maximum(-CHARGE,b_for_energy(energy,max_end))
        bhi=np.minimum(POWER,b_for_energy(energy,min_end))
        dlo=np.maximum(-DRCAP,(-debt-remaining*DRCAP*DT)/DT)
        dhi=np.minimum(DRCAP,(-debt+remaining*DRCAP*DT)/DT)
        lower=np.r_[-1200.,blo,dlo,-float((pred[t,2:]*multiplier).sum())]
        upper=np.r_[1200.,bhi,dhi,0.]
        if method=='Rule-based':
            # A fixed tariff/SOC rule with a day-ahead PCC setpoint.
            b=np.where(PRICE[t]>=.3,150.,np.where(PRICE[t]<=.12,-100.,0.))
            b=np.clip(b,blo,bhi)
            dr=np.zeros(2)
            u=np.r_[base[t,0],b,dr,0.]
            it=0
        else:
            u,it=solve_box(estimate.sum(),base[t],lower,upper)
        iterations.append(it)
        b=u[1:3]
        dr=u[3:5]
        charge=np.maximum(-b,0);discharge=np.maximum(b,0)
        energy=energy+EFF*charge*DT-discharge*DT/EFF
        debt+=dr*DT
        avail=pv[t]
        cur_total=min(max(-u[5],0.),avail.sum())
        cur=cur_total*avail/max(avail.sum(),1e-9)
        # Local inverter curtailment enforces each branch export limit.
        branch=load[t]-avail+charge-discharge-dr+cur
        extra=np.minimum(np.maximum(-BRANCH-branch,0.),avail-cur)
        cur+=extra
        branch+=extra
        # A station export clamp is applied before settlement.
        station_extra=max(-1200.-branch.sum(),0.)
        headroom=np.maximum(avail-cur,0.)
        added=station_extra*headroom/max(headroom.sum(),1e-9)
        cur+=added;branch+=added
        pcc_actual=branch.sum()
        scheduled=float(u[0])
        balancing=pcc_actual-scheduled
        residual_soc=(energy-start-EFF*charge*DT+discharge*DT/EFF)
        rec={'timestamp_local':FRAME.index[idx(day)+t].isoformat(),'step':t,'method':method,'share':share,'pv_multiplier':multiplier,'pcc_scheduled_kw':scheduled,'pcc_actual_kw':pcc_actual,'balancing_signed_kw':balancing,'load_total_kw':load[t].sum(),'pv_unscaled_total_kw':actual[t,2:].sum(),'pv_scaled_total_kw':avail.sum(),'net_load_unscaled_kw':actual[t,:2].sum()-actual[t,2:].sum(),'net_load_scaled_kw':true_n[t].sum(),'forecast_net_load_scaled_kw':pred_n[t].sum(),'curtail_total_kw':cur.sum(),'dr_total_kw':dr.sum(),'flow_residual_kw':float(branch.sum()-pcc_actual),'max_soc_residual_kwh':float(abs(residual_soc).max()),'iterations':it,'payload_bytes':int(trigger.sum())*payload,'messages':int(trigger.sum()),'failed_messages':int((trigger&~received).sum()),'max_aoi_steps':int(age.max())}
        for i in range(2):
            rec.update({f'load_r{i+1}_kw':load[t,i],f'pv_r{i+1}_unscaled_kw':actual[t,i+2],f'pv_r{i+1}_scaled_kw':avail[i],f'bess{i+1}_charge_kw':charge[i],f'bess{i+1}_discharge_kw':discharge[i],f'bess{i+1}_soc_start':start[i]/CAP[i],f'bess{i+1}_soc_end':energy[i]/CAP[i],f'dr_r{i+1}_kw':dr[i],f'curtail_r{i+1}_kw':cur[i],f'branch_r{i+1}_kw':branch[i],f'trigger_r{i+1}':int(trigger[i]),f'received_r{i+1}':int(received[i]),f'aoi_r{i+1}':int(age[i]),f'residual_received_r{i+1}_kw':residual[i],f'importance_r{i+1}':importance[i]})
        records.append(rec)
    f=pd.DataFrame(records)
    grid=(PRICE*np.maximum(f.pcc_actual_kw,0)-.055*np.maximum(-f.pcc_actual_kw,0)).sum()*DT
    throughput=sum(f[f'bess{i+1}_charge_kw'].sum()+f[f'bess{i+1}_discharge_kw'].sum() for i in range(2))*DT
    dre=(f.dr_r1_kw.abs()+f.dr_r2_kw.abs()).sum()*DT
    curt=f.curtail_total_kw.sum()*DT
    balance=f.balancing_signed_kw.abs().sum()*DT
    peak=max(f.pcc_actual_kw.max(),0)
    cost=grid+.035*throughput+.115*dre+.055*curt+.22*peak+.280*balance
    br_ex=sum(np.maximum(f[f'branch_r{i+1}_kw'].abs()-BRANCH[i],0).sum()*DT for i in range(2))
    summary={'day':day,'method':method,'share':share,'threshold':threshold,'loss':loss,'latency':latency,'seed':seed,'cost_usd':float(cost),'grid_cost_usd':float(grid),'degradation_cost_usd':float(.035*throughput),'dr_cost_usd':float(.115*dre),'curtail_cost_usd':float(.055*curt),'peak_cost_usd':float(.22*peak),'balancing_cost_usd':float(.280*balance),'messages':messages,'bytes':bytes_total,'balance_kwh':float(balance),'curtail_kwh':float(curt),'pv_available_kwh':float(pv.sum()*DT),'re_util_pct':float(100*(1-curt/(pv.sum()*DT))),'branch_excess_kwh':float(br_ex),'peak_kw':float(peak),'efc':float(throughput/(2*CAP.sum())),'dr_energy_kwh':float(dre),'max_aoi_steps':int(f.max_aoi_steps.max()),'failed_messages':fail,'max_power_residual_kw':float(f.flow_residual_kw.abs().max()),'max_soc_residual_kwh':float(f.max_soc_residual_kwh.max()),'terminal_soc_error':float(abs(energy/CAP-.5).max()),'dr_neutrality_kwh':float(abs(debt).max()),'iterations_mean':float(np.mean(iterations))}
    if summary['terminal_soc_error']>1e-7 or summary['dr_neutrality_kwh']>1e-7:
        raise RuntimeError(('terminal audit failed',summary))
    if TRACE_PHASE and not log:
        attributes={'day':day,'method':method,'share':share,'threshold':threshold,'loss':loss,'latency':latency,'seed':seed,'validation':validation,'forecast':forecast,'reserve':robust,'zoh':zoh}
        run_id=hashlib.sha256(json.dumps(attributes,sort_keys=True).encode()).hexdigest()[:20]
        f.insert(0,'run_id',run_id)
        for key,value in attributes.items():
            if key not in f:f[key]=value
        path=OUT/(TRACE_PHASE+'_intervals.csv.gz')
        f.to_csv(path,mode='a',compression='gzip',index=False,header=not path.exists())
    if log:
        return summary,f
    return summary

def main():
    global TRACE_PHASE
    for old in OUT.glob('*_intervals.csv.gz'):
        old.unlink()
    valdays=pd.date_range('2018-09-01','2018-09-30').strftime('%Y-%m-%d').tolist()
    testdays=pd.date_range('2018-11-01','2018-12-29',freq='2D').strftime('%Y-%m-%d').tolist()
    eight=['2018-11-02','2018-11-09','2018-11-16','2018-11-23','2018-12-01','2018-12-08','2018-12-15','2018-12-22']
    abdays=[testdays[i] for i in np.rint(np.linspace(0,29,12)).astype(int)]
    val=[]
    TRACE_PHASE='validation'
    for day in valdays:
        val.append(simulate(day,'Periodic',validation=True))
        for threshold in THRESHOLDS:
            val.append(simulate(day,'Semantic',threshold=threshold,validation=True))
    v=pd.DataFrame(val)
    v.to_csv(OUT/'validation_runs.csv',index=False)
    ref=v[v.method=='Periodic'][['cost_usd','bytes']].mean()
    values=[]
    for th in THRESHOLDS:
        x=v[(v.method=='Semantic')&(v.threshold==th)]
        avg=x[['cost_usd','bytes','balance_kwh','messages','max_aoi_steps']].mean().to_dict()
        avg.update(threshold=th,score=avg['cost_usd']/ref.cost_usd+.02*avg['bytes']/ref.bytes)
        values.append(avg)
    sensitivity=pd.DataFrame(values)
    selected=float(sensitivity.loc[sensitivity.score.idxmin(),'threshold'])
    sensitivity['selected']=sensitivity.threshold==selected
    j0=sensitivity.iloc[0].cost_usd;b0=sensitivity.iloc[0].bytes
    sensitivity['eta_ce']=(sensitivity.cost_usd/j0-1)/(1-sensitivity.bytes/b0)
    sensitivity.to_csv(OUT/'validation_thresholds.csv',index=False)
    print('threshold fixed',selected,'validation rows',len(v),flush=True)
    allruns=[];trace=[]
    TRACE_PHASE=None
    methods=['Rule-based','Central deterministic','Central robust','Periodic','Raw 240B','Raw 72B','Semantic']
    for day in testdays:
        for method in methods:
            robust=method!='Central deterministic'
            r,f=simulate(day,method,threshold=selected,robust=robust,log=True)
            allruns.append(r)
            f.insert(0,'run_id',day+'_'+method.replace(' ','_'))
            trace.append(f)
        print('test',day,flush=True)
    mainframe=pd.DataFrame(allruns)
    mainframe.to_csv(OUT/'main_runs.csv',index=False)
    pd.concat(trace,ignore_index=True).to_csv(OUT/'dispatch_all_methods.csv.gz',index=False,compression='gzip')
    summary=mainframe.groupby('method',sort=False).mean(numeric_only=True)
    summary['re_util_pct']=100*(1-summary.curtail_kwh/summary.pv_available_kwh)
    summary.reset_index().to_csv(OUT/'main_summary.csv',index=False)
    for method in methods:
        r,f=simulate('2018-11-23',method,threshold=selected,robust=method!='Central deterministic',log=True)
        f.to_csv(OUT/('representative_'+method.replace(' ','_')+'.csv'),index=False)
    testsens=[]
    TRACE_PHASE='threshold_test'
    for day in eight:
        for th in THRESHOLDS:testsens.append(simulate(day,threshold=th))
    pd.DataFrame(testsens).to_csv(OUT/'test_threshold_runs.csv',index=False)
    abl=[]
    TRACE_PHASE='ablation'
    for day in abdays:
        for label,opts in [('Complete',{}),('Raw 240B',{'method':'Raw 240B'}),('Raw 72B',{'method':'Raw 72B'}),('ZOH',{'zoh':True}),('Periodic',{'method':'Periodic'}),('Without reserve',{'robust':False}),('Seasonal forecast',{'forecast':'Seasonal_persistence'})]:
            r=simulate(day,threshold=selected,**opts)
            r['variant']=label;abl.append(r)
    pd.DataFrame(abl).to_csv(OUT/'ablation_runs.csv',index=False)
    penetration=[]
    TRACE_PHASE='penetration'
    for day in eight:
        for share in [.4,.6,.8,1.]:
            for method in ['Central robust','Periodic','Semantic']:
                penetration.append(simulate(day,method,share=share,threshold=selected))
    pd.DataFrame(penetration).to_csv(OUT/'penetration_runs.csv',index=False)
    ramps=[]
    for day in testdays:
        d=RAW[idx(day):idx(day)+96,2:].sum(axis=1)
        ramps.append((np.abs(np.diff(d)).max(),day))
    ramps.sort()
    stressdays=[ramps[i][1] for i in [0,len(ramps)//2,-1]]
    robustness=[]
    TRACE_PHASE='robustness'
    conditions=[('loss',p,.08) for p in [0,.05,.1,.2,.3]]+[('latency',.1,d) for d in [.08,.5,1.,2.]]
    for kind,loss,latency in conditions:
        for day in stressdays:
            for repeat in range(10):
                for method in ['Periodic','Raw 72B','Semantic']:
                    r=simulate(day,method,threshold=selected,loss=loss,latency=latency,seed=SEED+repeat*10000)
                    r['sweep']=kind;robustness.append(r)
        print('robustness',kind,loss,latency,flush=True)
    pd.DataFrame(robustness).to_csv(OUT/'robustness_runs.csv',index=False)
    TRACE_PHASE=None
    # Standalone optimizer scaling benchmarks with paired feasible instances.
    rng=np.random.default_rng(SEED)
    bench=[]
    for agents in [4,8,16,32,64,128]:
        for repeat in range(30):
            lo=-rng.uniform(10,100,agents);hi=rng.uniform(10,100,agents)
            target=rng.uniform(.2,.8)*(hi.sum()-lo.sum())+lo.sum()
            a=rng.uniform(.5,2,agents);base=np.zeros(agents)
            start=time.perf_counter();sol,it=solve_box(target,base,lo,hi,a);dual=(time.perf_counter()-start)*1000
            start=time.perf_counter()
            central=minimize(lambda x:.5*np.sum(a*x*x),np.full(agents,target/agents).clip(lo,hi),jac=lambda x:a*x,bounds=list(zip(lo,hi)),constraints=[{'type':'eq','fun':lambda x:x.sum()-target,'jac':lambda x:np.ones_like(x)}],method='SLSQP',options={'maxiter':200,'ftol':1e-8})
            tm=(time.perf_counter()-start)*1000
            if not central.success:raise RuntimeError(central.message)
            bench.append({'agents':agents,'repeat':repeat,'dual_ms':dual,'central_ms':tm,'iterations':it,'balance_error_kw':abs(sol.sum()-target),'objective_difference':abs(.5*np.sum(a*sol*sol)-central.fun)})
    pd.DataFrame(bench).to_csv(OUT/'scalability_runs.csv',index=False)
    selections={'validation_days':valdays,'main_days':testdays,'eight_days':eight,'ablation_days':abdays,'robustness_days':stressdays,'selected_threshold':selected,'threshold_score':'mean J / mean periodic J + 0.02 * mean B / mean periodic B','pv_multiplier80':SCALE80,'dr_capacity_kw':DRCAP.tolist(),'charging_envelope_kw':CHARGE.tolist(),'seed':SEED}
    (OUT/'selection.json').write_text(json.dumps(selections,indent=2))
    comparisons=paired_statistics(mainframe)
    (OUT/'statistics.json').write_text(json.dumps(comparisons,indent=2))
    print('completed seconds',round(time.time()-START,2),flush=True)

if __name__=='__main__':main()
