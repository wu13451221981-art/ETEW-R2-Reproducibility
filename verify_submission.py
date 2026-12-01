"""Verify the final Word tables, embedded figures and paired-test output against the archived records."""
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from docx import Document
from report_metrics import paired_statistics
ROOT=Path(__file__).resolve().parent
R=ROOT/'run'
D=Document(ROOT/'ETEW_Revised_Manuscript.docx')
counts={}

def rows(n): return [[c.text.strip() for c in row.cells] for row in D.tables[n].rows[1:]]
def check(n, actual, expected, decimals):
    assert abs(float(actual)-float(expected)) <= .5*10**(-decimals)+1e-8,(n,actual,expected,decimals)
    counts[n]=counts.get(n,0)+1

def check_fields(n, values, source, fields, digits):
    for a,f,d in zip(values,fields,digits): check(n,a,source[f],d)

f=pd.read_csv(R/'forecast_metrics.csv').set_index(['model','target'])
for row in rows(28): check_fields(3,row[2:],f.loc[tuple(row[:2])],['MAE_kw','RMSE_kw','Robust_MAPE_pct','nMAE_pct'],[2]*4)
main=pd.read_csv(R/'main_runs.csv')
methods=['Rule-based','Central deterministic','Central robust','Periodic','Raw 240B','Semantic']
a=main.groupby('method').mean(numeric_only=True)
for row,method in zip(rows(29),methods):
    v=a.loc[method]; check_fields(4,row[1:6],v,['cost_usd','peak_kw','curtail_kwh','efc','dr_energy_kwh'],[2,2,2,3,2])
    kb,msg=row[6].split('/');check(4,kb,v.bytes/1000,4);check(4,msg,v.messages,2);check_fields(4,row[7:],v,['balance_kwh','branch_excess_kwh'],[2,3])
a=pd.read_csv(R/'test_threshold_runs.csv').groupby('threshold').mean(numeric_only=True)
assert len(rows(32))==len(a)==6
for row,threshold in zip(rows(32),a.index):
    check_fields(5,row[1:],a.loc[threshold],['cost_usd','bytes','messages','balance_kwh','max_aoi_steps'],[2,1,3,2,3])
    check(5,row[0],threshold,3)
a=pd.read_csv(R/'ablation_runs.csv').groupby('variant').mean(numeric_only=True)
for row,method in zip(rows(33),['Complete','Raw 240B','Seasonal forecast','Periodic','Without reserve','Raw 72B','ZOH']): check_fields(6,row[1:],a.loc[method],['cost_usd','bytes','balance_kwh','curtail_kwh','branch_excess_kwh','efc'],[2,1,2,2,3,3])
p=pd.read_csv(R/'penetration_runs.csv')
for row in rows(34):
    share=float(row[0])/100; method={'Central robust MPC':'Central robust','Periodic DMPC':'Periodic','Semantic DMPC':'Semantic'}[row[1]]
    a=p[(p.share==share)&(p.method==method)]; v=a.mean(numeric_only=True)
    check_fields(7,[row[2],row[3],row[5],row[6]],v,['cost_usd','curtail_kwh','bytes','balance_kwh'],[2,2,1,2]); check(7,row[4],100*(1-a.curtail_kwh.sum()/a.pv_available_kwh.sum()),3)
a=pd.read_csv(R/'robustness_semantic_summary.csv')
for row in rows(35):
    level=float(row[1].rstrip('*%')); key='loss' if row[0]=='Packet loss' else 'latency'; level=level/100 if key=='loss' else level
    v=a[(a.sweep==key)&np.isclose(a[key],level)].iloc[0]
    check_fields(8,row[2:],v,['cost_usd','bytes','balance_kwh','max_aoi_steps'],[2,1,2,3])
assert len(rows(35))==9
s=pd.read_csv(R/'scalability_runs.csv')
for row in rows(36):
    a=s[s.agents==int(row[0])]; vals=[a.central_ms.mean(),a.central_ms.std(ddof=1),a.dual_ms.mean(),a.dual_ms.std(ddof=1),a.iterations.mean()]
    for actual,expected,d in zip(row[1:],vals,[3,3,3,3,2]):check(9,actual,expected,d)
for row,method in zip(rows(37),methods):
    v=main[(main.day=='2018-11-23')&(main.method==method)].iloc[0];check_fields(10,row[1:],v,['cost_usd','balance_kwh','curtail_kwh','branch_excess_kwh','peak_kw'],[2,2,2,3,2])
stat=json.loads((R/'statistics.json').read_text());assert stat==paired_statistics(main)
for entry in stat: assert np.isclose(entry['p_value_holm'],3.725290298461914e-09,rtol=1e-10,atol=0)
figmap={'image4.png':3,'image5.png':4,'image6.png':5,'image7.png':6,'image8.png':7,'image10.png':8}
with ZipFile(ROOT/'ETEW_Revised_Manuscript.docx') as z:
    for image,n in figmap.items():assert z.read('word/media/'+image)==(ROOT/f'figures/Fig{n}.png').read_bytes(),n
orig=Document(ROOT/'legacy/Manuscript_before_consistency_corrections.docx')
old_math=orig._element.xpath('.//m:oMath');new_math=D._element.xpath('.//m:oMath')
assert len(old_math)==194 and len(new_math)==195
# Compare existing mathematical element text and structure, excluding the new p-value object.
from lxml import etree
# The same original elements remain in the same document order; strip unused namespace declarations via canonicalization.
old_math=[etree.tostring(e,method='c14n',exclusive=True) for e in orig._element.xpath('.//m:oMath')]
new_math=[etree.tostring(e,method='c14n',exclusive=True) for e in D._element.xpath('.//m:oMath')]
assert [m for m in new_math if m in old_math]==old_math
assert len(D.sections)==len(orig.sections)==22 and len(D.tables)==len(orig.tables)==38
report={'status':'PASS','numeric_checks_by_table':{str(k):v for k,v in counts.items()},'total_numeric_checks':sum(counts.values()),'exact_embedded_figures':6,'preserved_existing_native_math_objects':194,'new_native_math_objects':1,'original_section_count':22,'final_section_count':22,'robustness_table_rows':9,'holm_adjusted_p_values':[r['p_value_holm'] for r in stat],'scope':'Archived predictions/run records and final submission consistency; not a complete new model-training or simulation execution.'}
(R/'submission_consistency_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
