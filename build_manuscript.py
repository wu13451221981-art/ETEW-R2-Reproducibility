"""Apply the consistency corrections to the archived submission template.
Run report_metrics.py first; the PNGs in figures/ must be current.
This script preserves the Word structure and existing native equation objects.
"""
from pathlib import Path
from copy import deepcopy
import json
import pandas as pd
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.table import _Row
from PIL import Image

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'run'
PAPER='ETEW_Revised_Manuscript.docx'
REPLY='ETEW_Response_to_Reviewers.docx'
YELLOW=WD_COLOR_INDEX.YELLOW

def replace_in_run(p, old, new):
    for r in p.runs:
        if old in r.text:
            r.text=r.text.replace(old,new,1)
            r.font.highlight_color=YELLOW
            return
    raise ValueError(f'Missing text: {old}')

def rewrite(p, text):
    # This helper is used only for text-only paragraphs. Keep the existing paragraph
    # format and first run's style; never remove existing OfficeMath or drawings.
    assert not p._p.xpath('.//m:oMath | .//w:drawing | .//w:object')
    assert p.runs
    first=p.runs[0]
    first.text=text
    first.font.highlight_color=YELLOW
    for r in p.runs[1:]:
        r._element.getparent().remove(r._element)

def append_text(p,text):
    r=p.add_run(text)
    if len(p.runs)>1 and p.runs[-2]._r.rPr is not None:
        r._r.insert(0,deepcopy(p.runs[-2]._r.rPr))
    r.font.highlight_color=YELLOW
    return r

def math_run(text):
    r=OxmlElement('m:r'); t=OxmlElement('m:t'); t.text=text; r.append(t)
    # Highlight newly inserted editable equations as well.
    props=OxmlElement('w:rPr'); hl=OxmlElement('w:highlight'); hl.set(qn('w:val'),'yellow'); props.append(hl);r.insert(0,props)
    return r

def append_pvalue(p, coefficient, exponent):
    math=OxmlElement('m:oMath'); math.append(math_run('p = ')); math.append(math_run(coefficient+' × '))
    sup=OxmlElement('m:sSup'); e=OxmlElement('m:e');e.append(math_run('10')); sup.append(e)
    power=OxmlElement('m:sup'); power.append(math_run(exponent.replace('-','−')));sup.append(power);math.append(sup);p._p.append(math)

def main():
    d=Document(ROOT/'legacy/Manuscript_before_consistency_corrections.docx')
    p=d.paragraphs
    replace_in_run(p[50],'architectural and hyperparameter selection, horizon-dependent gate weighting, early stopping, and semantic-threshold selection','checkpoint selection, horizon-dependent gate weighting, early stopping, and semantic-threshold selection')
    replace_in_run(p[62],'Architecture, hyperparameter, horizon-dependent gating-weight, early-stopping, and semantic-threshold selection are completed on the September validation set.','The network architecture and training hyperparameters are fixed; checkpoint selection, horizon-dependent gate weighting and semantic-threshold selection use the September validation set.')
    replace_in_run(p[112],"10% of the target series' 90th percentile","10% of the 90th percentile of absolute target values in the test set")
    replace_in_run(p[114],'the semantic-versus-periodic and semantic-versus-raw-event DMPC contrasts','the semantic-versus-periodic and semantic-versus-72-B-raw-event DMPC contrasts')
    stats=json.loads((RUN/'statistics.json').read_text())
    assert stats[0]['p_value_holm']==stats[1]['p_value_holm']
    mantissa,exponent=f"{stats[0]['p_value_holm']:.2e}".split('e')
    rewrite(p[134],p[134].text.split('The paired two-sided cost tests')[0]+'The Holm-adjusted two-sided cost tests give ')
    append_pvalue(p[134],mantissa,str(int(exponent)))
    append_text(p[134],' for both the periodic and 72-B raw-event DMPC contrasts.')
    replace_in_run(p[136],'PCC net exchange','realized PCC exchange')
    rewrite(p[140],'At each 15-min step, the sum of the regional branch flows equals the realized PCC exchange in Figure 5(a). Realized exchange is the scheduled exchange plus the signed balancing correction. Equations (2) and (23) define the corresponding power balance.')
    replace_in_run(p[147],'Table 6 reports cost, traffic, balancing energy, validation score, and the selection outcome','Figure 6 and the supplementary validation records report the validation cost and traffic; the archived validation_thresholds.csv also reports balancing energy, selection scores and the selected threshold')
    rewrite(p[162],'The robustness sweeps contain 810 day-method records for 720 distinct seeded configurations. Three methods share network realizations. Five loss levels use 0.08-s mean latency; four latency levels (0.08, 0.50, 1.00 and 2.00 s) use 10% loss. Each condition averages three days and ten repetitions (Table 8 and Figure 7).')
    rewrite(p[165],'*Both sweeps include the same 90 seeded day-method cases at 10% loss and 0.08-s latency.')
    rewrite(p[168],'Figure 7 uses the latency rows of Table 8 at 10% loss. Longer delays increase the probability of exceeding the 2-s deadline. Event records distinguish attempted and received updates and regional AoI.')
    rewrite(p[173],'The largest PV ramp among the 30 test days occurs at 10:00–10:15 on 23 November: 192.232 kW unscaled and 956.656 kW at 80% penetration. Table 10, Figure 8 and Supplementary Table S1 use this day. Balancing energy sums absolute 15-min corrections.')
    replace_in_run(p[187],'ETEW_R2_Reproducibility.zip','ETEW_R2_Reproducibility_Final.zip')
    replace_in_run(p[187],'Its manifest maps each figure and table to the corresponding input file; computation dates and observation timestamps are documented separately.','The article_result_map.json links figures and tables to their input files; SHA256SUMS.txt verifies the archived files and submission documents. Computation dates and observation timestamps are recorded separately.')
    # Insert the omitted loss level using exactly the preceding table row formatting.
    tab=d.tables[35]
    r=pd.read_csv(RUN/'robustness_semantic_summary.csv').query("sweep == 'loss' and loss == 0.05").iloc[0]
    values=['Packet loss','5%',f'{r.cost_usd:.2f}',f'{r.bytes:.1f}',f'{r.balance_kwh:.2f}',f'{r.max_aoi_steps:.3f}']
    tr=deepcopy(tab.rows[1]._tr);tab.rows[1]._tr.addnext(tr)
    row=_Row(tr,tab)
    for c,v in zip(row.cells,values):
        rewrite(c.paragraphs[0],v)
    # Embed the same PNG bytes as the archived figures. Preserve all display sizes
    # and all page/section/table formatting in the uploaded document.
    fig_ids={'image4.png':3,'image5.png':4,'image6.png':5,'image7.png':6,'image8.png':7,'image10.png':8}
    for shape in d.inline_shapes:
        rid=shape._inline.xpath('.//a:blip')[0].get(qn('r:embed'))
        part=d.part.related_parts[rid]
        n=fig_ids.get(str(part.partname).rsplit('/',1)[-1])
        if n is None: continue
        fig=ROOT/f'figures/Fig{n}.png';part._blob=fig.read_bytes()
        with Image.open(fig) as im:
            shape.height=round(shape.width*im.height/im.width)
    # Prevent automatic image downsampling when Word subsequently saves the document.
    settings=d.settings.element
    if settings.find(qn('w:doNotAutoCompressPictures')) is None:
        settings.append(OxmlElement('w:doNotAutoCompressPictures'))
    d.save(ROOT/PAPER)
    reply=Document(ROOT/'legacy/Response_before_consistency_corrections.docx')
    p=reply.paragraphs
    # Retain reviewer comments verbatim; update only the relevant response text.
    append_text(p[3], ' Figures 3–8 are embedded as the same PNG files supplied in the archive. Figure 5(a) explicitly labels realized PCC exchange. Table 8 now includes the 5% packet-loss condition (2,101.45 USD/day, 11,025.6 B/day, 165.92 kWh/day of balancing energy and 2.600 mean maximum AoI steps). All 15 protected MAPE values are exported in forecast_metrics.csv. The two paired cost contrasts are reported with Holm-adjusted p-values of 3.73 × 10⁻⁹; statistics.json retains the unadjusted and adjusted values.')
    replace_in_run(p[5],'The fixed architecture and hyperparameters, selected checkpoints and complete epoch history are recorded.','The architecture and training hyperparameters are fixed in the implementation. September supports checkpoint and horizon-weight selection; the selected checkpoints and epoch history are archived.')
    rewrite(p[6],p[6].text.replace('The supplementary Validation runs sheet and archived validation_thresholds.csv provide the costs, bytes, balancing energies and scores. Table 5 separately reports the eight-day test sensitivity.These fresh executions','The supplementary Validation runs sheet provides the individual validation records, and validation_thresholds.csv provides the aggregated costs, bytes, balancing energies and selection scores. Figure 6 presents the September results, whereas Table 5 reports the eight-day test sensitivity. The archived executions'))
    append_text(p[8],' The 810 robustness sweep records represent 720 distinct day-method-seed configurations because the common 10% loss and 0.08-s latency condition appears in both sweeps. The final archive contains the submission documents and updated file-level SHA-256 checksums. The consistency corrections recompute reporting statistics and update the figures and manuscript without changing the archived simulation trajectories or model checkpoints.')
    reply.save(ROOT/REPLY)
    print(ROOT/PAPER, ROOT/REPLY, sep='\n')

if __name__=='__main__': main()
