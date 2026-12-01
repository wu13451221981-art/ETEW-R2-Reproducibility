import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook

root=Path(__file__).resolve().parent
index=pd.date_range('2018-01-01','2019-01-01',freq='15min',inclusive='left')
columns=['load_r1_kw','load_r2_kw','pv_r1_kw','pv_r2_kw']
files=['EastCampus.csv','GeiselLibrary.csv','TradeStreetPV.csv','HopkinsParkingPV.csv']
series=[]
counts={}
for col,name in zip(columns,files):
    frame=pd.read_csv(root/'raw_sources'/name)
    frame['timestamp']=pd.to_datetime(frame['DateTime'],format='mixed')
    values=frame.groupby('timestamp')['RealPower'].mean().reindex(index)
    bad=values.isna() | (values<-1)
    counts[col]={'missing':int(values.isna().sum()),'negative_below_minus_one':int((values<-1).sum()),'small_negative':int(((values<0)&(values>=-1)).sum())}
    if col.startswith('load'):
        bad|=values<=0
    values[bad]=np.nan
    groups=(values.notna()).cumsum()
    lengths=values.isna().groupby(groups).sum()
    print(col,counts[col],'maxgap',lengths.max())
    values=values.interpolate(method='linear',limit=8,limit_area='inside')
    if values.isna().any():
        raise ValueError(f'unfilled data {col}')
    values=values.clip(lower=0)
    series.append(values)
frame=pd.DataFrame(dict(zip(columns,series)),index=index)
frame.index.name='timestamp_local'
frame.to_csv(root/'measured_2018.csv',float_format='%.9f')
load=frame.iloc[:,:2].sum(axis=1)
pv=frame.iloc[:,2:].sum(axis=1)
stats={'counts':counts,'records':len(frame),'load_mean':float(load.mean()),'load_min':float(load.min()),'load_max':float(load.max()),'pv_mean':float(pv.mean()),'pv_max':float(pv.max()),'load_energy_kwh':float(load.sum()*.25),'pv_energy_kwh':float(pv.sum()*.25),'measured_pv_share':float(pv.sum()/load.sum()),'scale80':float(.8*load.sum()/pv.sum())}
day=frame.loc['2018-11-23']
stats['representative']={'records':len(day),'unscaled_ramp_max':float(day.iloc[:,2:].sum(axis=1).diff().abs().max())}
wb=load_workbook(root/'legacy/Table_SI_as_supplied.xlsx',data_only=True,read_only=True)
raw=list(wb['Dispatch S1'].values)
headers=raw[0]
uploaded=pd.DataFrame([r for r in raw[1:] if isinstance(r[0],int)],columns=headers)
audit=[]
for _, row in uploaded.iterrows():
    real=day.loc[row.timestamp_local]
    audit.append({'timestamp_local':row.timestamp_local.isoformat(),'uploaded_load_kw':row.load_r1_kw+row.load_r2_kw,'measured_load_kw':float(real.iloc[:2].sum()),'uploaded_pv_kw':row.pv_r1_unscaled_kw+row.pv_r2_unscaled_kw,'measured_pv_kw':float(real.iloc[2:].sum())})
pd.DataFrame(audit).to_csv(root/'uploaded_vs_measured.csv',index=False)
(root/'data_stats.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
