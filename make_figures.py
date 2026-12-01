from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'run'
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
parser=argparse.ArgumentParser(description='Generate R2 numerical figures')
parser.add_argument('--figure', type=int, choices=range(3,9), help='Save only the requested figure')
args=parser.parse_args()
plt.rcParams.update({'font.family':'Liberation Serif','font.size':16,'axes.labelsize':16,'xtick.labelsize':16,'ytick.labelsize':16,'legend.fontsize':14,'axes.linewidth':.9,'savefig.facecolor':'white','svg.fonttype':'none'})
colors=['#2A5674','#B56642','#65836E','#795F8C','#282828']
def save(fig,n):
    if args.figure is None or args.figure==n:
        fig.savefig(FIG/f'Fig{n}.svg',bbox_inches='tight')
        fig.savefig(FIG/f'Fig{n}.png',dpi=900,bbox_inches='tight')
    plt.close(fig)
def tidy(ax):
    ax.grid(True,color='#d8d8d8',linewidth=.5)
    ax.spines[['right','top']].set_visible(False)

h=pd.read_csv(RUN/'forecast_horizons.csv')
fig,ax=plt.subplots(figsize=(8.1,5.2))
names=['Seasonal persistence','Ridge','TCN','Extra Trees','MT-NSS']
for name,c in zip(names,colors):
    a=h[h.model==name]
    ax.plot(a.horizon_hours,a.MAE_kw,color=c,lw=1.6,label=name)
ax.set(xlabel='Forecast horizon (h)',ylabel='Net-load MAE (kW)',xlim=(.25,24))
ax.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0.0,1.02),borderaxespad=0.0)
tidy(ax);fig.tight_layout();save(fig,3)

fore=np.load(RUN/'forecasts.npz')
meas=pd.read_csv(ROOT/'measured_2018.csv',index_col=0,parse_dates=True)
origin=int(meas.index.get_loc('2018-11-23 00:00'))
k=int(np.flatnonzero(fore['origin_indices']==origin)[0])
true=meas.iloc[origin:origin+96].values
pred=fore['MT_NSS'][k]
n=true[:,:2].sum(axis=1)-true[:,2:].sum(axis=1)
p=pred[:,:2].sum(axis=1)-pred[:,2:].sum(axis=1)
x=np.arange(96)/4
q=fore['qnet']*1.1
fig,ax=plt.subplots(figsize=(8.1,5.2))
ax.fill_between(x,p-q,p+q,color='#D4DDE2',label='Calibrated interval',zorder=1)
ax.plot(x,n,color='#282828',lw=1.8,label='Measured net load',zorder=3)
ax.plot(x,p,color=colors[0],ls='--',lw=1.6,label='MT-NSS forecast',zorder=2)
ax.set(xlabel='Local time of day',ylabel='Net load (kW)',xlim=(0,23.75))
ax.set_xticks([0,4,8,12,16,20,23.75],['00:00','04:00','08:00','12:00','16:00','20:00','23:45'])
ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0.0,1.02),borderaxespad=0.0)
tidy(ax);fig.tight_layout();save(fig,4)

rep=pd.read_csv(RUN/'representative_Semantic.csv')
fig,(a,b)=plt.subplots(2,1,figsize=(8.5,7.5),sharex=True)
for col,label,c,ls in [('pv_scaled_total_kw','Scaled PV generation',colors[1],'-'),('net_load_scaled_kw','Physical net load',colors[0],'-'),('pcc_actual_kw','Realized PCC exchange',colors[4],'--')]:
    a.plot(x,rep[col],label=label,color=c,ls=ls,lw=1.5)
netb=sum(rep[f'bess{i}_discharge_kw']-rep[f'bess{i}_charge_kw'] for i in [1,2])
a.plot(x,netb,label='BESS net discharge',color=colors[2],ls=':',lw=1.6)
a.set_ylabel('Power (kW)');a.text(.01,.96,'(a)',transform=a.transAxes,va='top')
a.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(0.62,1.02),borderaxespad=0.0,fontsize=13)
for i,c in [(1,colors[0]),(2,colors[1])]:
    values=np.r_[rep[f'bess{i}_soc_start'].values,rep[f'bess{i}_soc_end'].iloc[-1]]
    b.plot(np.arange(97)/4,values,color=c,label=f'BESS {i}',lw=1.6)
b.set(xlabel='Local time of day',ylabel='State of charge',xlim=(0,24),ylim=(.1,.95))
b.set_xticks([0,4,8,12,16,20,24],['00:00','04:00','08:00','12:00','16:00','20:00','24:00'])
b.text(.01,.96,'(b)',transform=b.transAxes,va='top')
b.legend(frameon=False,loc='lower right',bbox_to_anchor=(1.0,1.02),borderaxespad=0.0)
for ax in [a,b]:tidy(ax)
fig.tight_layout(h_pad=1.0);save(fig,5)

v=pd.read_csv(RUN/'validation_thresholds.csv')
fig,ax=plt.subplots(figsize=(8.1,5.2))
sec=ax.twinx()
l1=ax.plot(v.threshold,v.cost_usd,'o-',color=colors[0],label='Validation cost',lw=1.6)
l2=sec.plot(v.threshold,v.bytes/1000,'s--',color=colors[1],label='Update traffic',lw=1.6)
ax.set(xlabel='Semantic threshold',ylabel='Operating cost (USD/day)')
sec.set_ylabel('Intraday update traffic (kB/day)')
ax.legend(l1+l2,[a.get_label() for a in l1+l2],frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.02),borderaxespad=0.0)
tidy(ax);fig.tight_layout();save(fig,6)

r=pd.read_csv(RUN/'robustness_runs.csv')
a=r[(r.method=='Semantic')&(r.sweep=='latency')].groupby('latency').mean(numeric_only=True).reset_index()
fig,ax=plt.subplots(figsize=(8.1,5.2))
sec=ax.twinx()
l1=ax.plot(a.latency,a.cost_usd,'o-',color=colors[0],label='Operating cost',lw=1.6)
l2=sec.plot(a.latency,a.bytes/1000,'s--',color=colors[1],label='Update traffic',lw=1.6)
ax.set(xlabel='Mean uplink latency (s)',ylabel='Operating cost (USD/day)')
sec.set_ylabel('Intraday update traffic (kB/day)')
ax.legend(l1+l2,[a.get_label() for a in l1+l2],frameon=False,loc='lower left',bbox_to_anchor=(0.0,1.02),borderaxespad=0.0)
tidy(ax);fig.tight_layout();save(fig,7)

fig,ax=plt.subplots(figsize=(8.1,5.2))
for i,r,c in [(1,.045,colors[0]),(2,.039,colors[1])]:
    ax.plot(x,1-r*rep[f'branch_r{i}_kw']/1000,label=f'Feeder {i}',color=c,lw=1.6)
ax.axhline(.95,color='#777777',ls='--',lw=1,label='Voltage bounds')
ax.axhline(1.05,color='#777777',ls='--',lw=1)
ax.set(xlabel='Local time of day',ylabel='Diagnostic voltage (p.u.)',xlim=(0,23.75),ylim=(.945,1.055))
ax.set_xticks([0,4,8,12,16,20,23.75],['00:00','04:00','08:00','12:00','16:00','20:00','23:45'])
ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.02),borderaxespad=0.0,ncol=3)
tidy(ax);fig.tight_layout();save(fig,8)
print('Generated requested numerical figure(s) from R2 run files')
