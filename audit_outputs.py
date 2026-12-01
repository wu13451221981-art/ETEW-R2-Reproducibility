"""Independently recompute physical invariants from exported interval files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent/'run'
files=[R/'dispatch_all_methods.csv.gz']+sorted(R.glob('*_intervals.csv.gz'))
rows=[]
maximum_soc=0.
for path in files:
    f=pd.read_csv(path)
    soc_error=[]
    for i,energy in [(1,1500.),(2,1000.)]:
        value=(f[f'bess{i}_soc_end']-f[f'bess{i}_soc_start'])*energy-.95*f[f'bess{i}_charge_kw']*.25+f[f'bess{i}_discharge_kw']*.25/.95
        soc_error.append(value.abs().max())
    power=(f.branch_r1_kw+f.branch_r2_kw-f.pcc_actual_kw).abs().max()
    pcc_identity=(f.pcc_actual_kw-f.pcc_scheduled_kw-f.balancing_signed_kw).abs().max()
    ex=max((f.branch_r1_kw.abs()-900).max(),(f.branch_r2_kw.abs()-1100).max(),0)
    m=max(soc_error);maximum_soc=max(maximum_soc,m)
    rows.append({'file':path.name,'records':len(f),'max_exported_soc_residual_kwh':float(m),'max_power_residual_kw':float(power),'max_pcc_identity_residual_kw':float(pcc_identity),'max_branch_excess_kw':float(ex),'max_pcc_absolute_kw':float(f.pcc_actual_kw.abs().max())})
    assert m<1e-10
    assert power<1e-8 and pcc_identity<1e-8
    assert ex<1e-8 and f.pcc_actual_kw.abs().max()<1200+1e-8
    for i in [1,2]:
        assert f[f'bess{i}_soc_start'].min()>=.15-1e-9
        assert f[f'bess{i}_soc_end'].max()<=.9+1e-9
print(json.dumps(rows,indent=2))
(R/'independent_audit.json').write_text(json.dumps({'checks':rows,'maximum_exported_soc_residual_kwh':maximum_soc},indent=2))
