"""Research-only frozen endometrial cancer methylation classifier.

Input: CSV with sample_id and CpG columns. Run full assay QC separately;
this scorer enforces only the original frozen-panel missingness criterion.
No model fitting, recalibration or batch adjustment occurs.
"""
import argparse,csv,json,pathlib
import numpy as np

HERE=pathlib.Path(__file__).resolve().parent
META=json.loads((HERE/'model_metadata.json').read_text())
CL=META['class_order']
with (HERE/'frozen_model_parameters.csv').open(newline='',encoding='utf-8') as f:
    ROWS=list(csv.DictReader(f))
PROBES=[r['probe_id'] for r in ROWS]
IMPUTE=np.array([r['training_imputation_mean_float32'] for r in ROWS],dtype=np.float32)
CENTER=np.array([r['scaler_mean'] for r in ROWS],dtype=np.float64)
SCALE=np.array([r['scaler_scale'] for r in ROWS],dtype=np.float64)
COEF=np.array([[r['coef_'+c] for r in ROWS] for c in CL],dtype=np.float64)
INTERCEPT=np.array(META['intercepts'],dtype=np.float64)
assert len(PROBES)==len(set(PROBES))==1000 and COEF.shape==(4,1000)

def score_beta(beta):
    """Return probabilities and missing fraction. beta must be in frozen-panel order."""
    x=np.asarray(beta,dtype=np.float32)
    if x.shape!=(len(PROBES),): raise ValueError('Expected vector of 1,000 CpGs')
    valid=np.isfinite(x); miss=float(np.mean(~valid))
    if np.any((x[valid]<0)|(x[valid]>1)): raise ValueError('Beta values must be within [0,1]')
    if miss>0.1: return None,miss
    x=np.where(valid,x,IMPUTE)
    # Match StandardScaler.transform on float32 input (in-place operations).
    x-=CENTER; x/=SCALE
    logits=COEF@x.astype(np.float64)+INTERCEPT
    v=np.exp(logits-np.max(logits)); return v/v.sum(),miss

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input_csv',type=pathlib.Path)
    ap.add_argument('output_csv',type=pathlib.Path)
    args=ap.parse_args()
    with args.input_csv.open(newline='',encoding='utf-8-sig') as fi,args.output_csv.open('w',newline='',encoding='utf-8') as fo:
        r=csv.DictReader(fi)
        if not r.fieldnames or 'sample_id' not in r.fieldnames or len(r.fieldnames)!=len(set(r.fieldnames)):
            raise ValueError('Input requires sample_id and unique CpG headers')
        w=csv.writer(fo);w.writerow(['sample_id','frozen_panel_missing_fraction','status','prediction',*['prob_'+c for c in CL]])
        for row in r:
            x=[np.nan if str(row.get(k,'')).strip().lower() in ('','na','nan','none') else float(row[k]) for k in PROBES]
            prob,miss=score_beta(x)
            if prob is None:w.writerow([row['sample_id'],miss,'REJECT_PANEL_QC','',*['']*4])
            else:w.writerow([row['sample_id'],miss,'PANEL_QC_PASS_ONLY',CL[int(prob.argmax())],*prob.tolist()])

if __name__=='__main__':main()
