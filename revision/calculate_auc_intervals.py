"""Recompute the revision's stratified bootstrap AUC intervals from local CPTAC scores."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

CLASSES = ['UCEC_CN_HIGH','UCEC_CN_LOW','UCEC_MSI','UCEC_POLE']
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    p=pd.read_csv(args.predictions)
    y=np.array([CLASSES.index(x) for x in p.subtype])
    probs=p[['prob_'+x for x in CLASSES]].to_numpy()
    assert len(y)==86 and np.isfinite(probs).all()
    idx=[np.flatnonzero(y==c) for c in range(4)]
    assert [len(g) for g in idx]==[15,42,22,7]
    rng=np.random.default_rng(20261002)
    counts=np.zeros((1000,len(y)),int)
    for i in range(1000):
        counts[i]=np.bincount(np.concatenate([rng.choice(g,len(g),replace=True) for g in idx]),minlength=len(y))
    auc=[]; points=[]
    for c,g in enumerate(idx):
        h=np.flatnonzero(y!=c)
        left=probs[g,c,None];right=probs[h,c][None,:]
        comp=(left>right).astype(float)+.5*(left==right)
        points.append(float(comp.mean()))
        auc.append(np.sum((counts[:,g]@comp)*counts[:,h],axis=1)/(len(g)*len(h)))
    a=np.array(auc).T
    ci=np.percentile(a,[2.5,97.5],axis=0)
    out={
        'bootstrap_resamples':1000,'seed':20261002,'scheme':'class-stratified patient-level percentile bootstrap, fixed model',
        'n':len(y),'class_auc':{c:{'auc':points[i],'ci95':ci[:,i].tolist()} for i,c in enumerate(CLASSES)},
        'macro_auc':float(np.mean(points)),
        'macro_auc_ci95':np.percentile(a.mean(axis=1),[2.5,97.5]).tolist(),
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
