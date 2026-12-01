"""Recompute manuscript metrics from archived predictions and paired daily runs.
No model fitting or dispatch simulation is performed by this script.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'run'

def robust_mape(a, b):
    floor = 0.1 * np.quantile(np.abs(a), 0.9)
    if floor <= 0:
        raise ValueError('The protected MAPE denominator must be positive for this study.')
    return float(100 * np.mean(np.abs(a-b) / np.maximum(np.abs(a), floor)))

def paired_statistics(mainframe):
    paired = mainframe.pivot(index='day', columns='method', values='cost_usd')
    methods = ['Periodic', 'Raw 72B']
    paired = paired[['Semantic']+methods].sort_index()
    if len(paired) != 30 or paired.isna().any().any():
        raise ValueError('Expected 30 complete matched test days.')
    results = []
    for method in methods:
        res = wilcoxon(paired.Semantic, paired[method], alternative='two-sided')
        results.append({'comparison':'Semantic vs '+method,'paired_days':len(paired),
                        'wilcoxon_statistic':float(res.statistic),'p_value_two_sided':float(res.pvalue)})
    order = sorted(range(len(results)), key=lambda i: results[i]['p_value_two_sided'])
    cumulative = 0.0
    for rank, i in enumerate(order):
        cumulative = max(cumulative, min(1.0, (len(results)-rank)*results[i]['p_value_two_sided']))
        results[i]['p_value_holm']=cumulative
    return results

def main():
    origins = pd.read_csv(RUN/'forecast_origins.csv')
    test_ids = origins.loc[origins['split']=='test','origin_index'].to_numpy()
    with np.load(RUN/'forecasts.npz') as f:
        test = np.isin(f['origin_indices'], test_ids)
        assert test.sum() == 181
        truth = f['actual'][test]
        rows=[]
        for name in ['Seasonal persistence','Ridge','TCN','Extra Trees','MT-NSS']:
            pred=f[name.replace(' ','_').replace('-','_')][test]
            for target in ['Load','PV','Net load']:
                a=truth[:,:,:2].sum(axis=2); b=pred[:,:,:2].sum(axis=2)
                if target=='PV':
                    a=truth[:,:,2:].sum(axis=2); b=pred[:,:,2:].sum(axis=2)
                elif target=='Net load':
                    a=a-truth[:,:,2:].sum(axis=2); b=b-pred[:,:,2:].sum(axis=2)
                rows.append({'model':name,'target':target,'Robust_MAPE_pct':robust_mape(a,b)})
    # Retain original MAE, RMSE, nMAE outputs; add the independently calculated metric.
    metrics=pd.read_csv(RUN/'forecast_metrics.csv').drop(columns=['Robust_MAPE_pct'],errors='ignore')
    metrics=metrics.merge(pd.DataFrame(rows),on=['model','target'],validate='one_to_one')
    assert len(metrics)==15
    metrics.to_csv(RUN/'forecast_metrics.csv',index=False)
    results=paired_statistics(pd.read_csv(RUN/'main_runs.csv'))
    (RUN/'statistics.json').write_text(json.dumps(results,indent=2)+'\n')
    r=pd.read_csv(RUN/'robustness_runs.csv')
    key=['day','method','share','threshold','loss','latency','seed']
    unique=len(r.drop_duplicates(key)); assert len(r)==810 and unique==720
    fields=['cost_usd','bytes','balance_kwh','max_aoi_steps']
    summary=r[r.method=='Semantic'].groupby(['sweep','loss','latency'])[fields].agg('mean').reset_index()
    summary.to_csv(RUN/'robustness_semantic_summary.csv',index=False)
    print('15 protected MAPE values; two paired Holm-adjusted tests; nine semantic sweep rows.')

if __name__=='__main__': main()
