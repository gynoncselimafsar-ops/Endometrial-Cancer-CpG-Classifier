"""Revision audit: recover exact historical CPTAC measurements and re-score frozen model.

No fitting, model selection, or external normalization parameter updates are performed.
The archive and every GDC source file must match the historical fingerprints.
Patient-level outputs remain local; only aggregate outputs are intended for release review.
"""
import argparse
import hashlib
import io
import json
import pathlib
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

HERE = pathlib.Path(__file__).resolve().parent
ADV_SHA = '75458d8c78d841afd44765711d34aefb525e805b4dace22b3920274abff39379'
MODEL_SHA = '1a4e5d3ceb141cc89254e969c0dedb709999e297d9fc10fa61cffa2a81c534f2'
PACKAGE = HERE.parent / 'frozen_model'
PARAM_HASHES = {
    'frozen_model_parameters.csv':'2733bc1d1257bf4c11ecd0e08ce40ee2477996ff7b6098f239ba92014b9c8e96',
    'model_metadata.json':'dbed2459a9201412ca7a1a19c1bb21aa50f7e8f73467852574e9cb66389f51d4',
    'score_frozen.py':'f3842df1efd4295569f59cd13e2c85e9c13191c7ae1be56af825fff44a7037c3',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def main():
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=pathlib.Path, default=pathlib.Path.home()/'Downloads'/'Endometrial_CpG_Advanced_External_Validation.zip')
    parser.add_argument('--out', type=pathlib.Path, default=HERE/'cptac_verification')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if sha(args.archive) != ADV_SHA:
        raise RuntimeError('Historical advanced archive SHA-256 mismatch')
    for filename, expected_sha in PARAM_HASHES.items():
        if sha(PACKAGE/filename) != expected_sha:
            raise RuntimeError(f'Frozen parameter/scorer integrity mismatch: {filename}')
    sys.path.insert(0, str(PACKAGE))
    import score_frozen as scorer
    assert scorer.META['model_sha256'] == MODEL_SHA
    classes = scorer.CL
    prob_cols = ['prob_'+c for c in classes]
    with zipfile.ZipFile(args.archive) as z:
        prefix = 'Endometrial_CpG_Advanced/'
        def read(name): return z.read(prefix+name)
        def table(name): return pd.read_csv(io.BytesIO(read(name)))
        if hashlib.sha256(read('advanced_results/20261002/frozen_tcga_model.joblib')).hexdigest()!=MODEL_SHA:
            raise RuntimeError('Archived original model digest mismatch')
        probes = np.load(io.BytesIO(read('probe_ids.npy')), allow_pickle=False)
        presence = np.load(io.BytesIO(read('external_probe_presence.npy')), allow_pickle=False)
        eligible = table('cptac_eligible.csv')
        tcga = table('model_patients.csv')
        expected = table('external_results/external_download_integrity.csv').set_index('file_id')
        original_qc = table('external_results/external_sample_qc.csv').set_index('patient_id')
        original_pred = table('external_results/external_predictions.csv').set_index('patient_id')
        original_metrics = json.loads(read('external_results/external_metrics.json'))
        sample_metadata = json.loads(read('cptac_cbio_samples.json'))
    quality = {x['patientId']:x['value'] for x in sample_metadata if x['clinicalAttributeId']=='METHYLATION_QUALITY'}
    ids = sorted(eligible.file_id.unique())
    assert len(probes)==431531 and len(set(probes))==len(probes)
    assert presence.dtype==np.bool_ and presence.shape==probes.shape and int((~presence).sum())==29128
    assert len(ids)==96 and expected.index.is_unique and set(ids)==set(expected.index)
    assert eligible.patient_id.nunique()==95 and original_qc.index.is_unique and len(original_qc)==95
    assert original_pred.index.is_unique and len(original_pred)==86
    assert set(eligible.patient_id).isdisjoint(set(tcga.patient_id))
    assert set(eligible.patient_id)==set(original_qc.index)
    probe_index = pd.Index(probes)
    panel_ix = probe_index.get_indexer(scorer.PROBES)
    assert (panel_ix>=0).all() and int((~presence[panel_ix]).sum())==70
    print(f'Historical archive and model verified. {len(ids)} files / 95 distinct CPTAC cases; {expected.bytes.sum()/1e9:.2f} GB transfer.',flush=True)
    print('Exact static probe and frozen panel coverage verified. No patient data overlap with TCGA.',flush=True)
    if args.metadata_only:
        return

    cache = out/'verified_panel_cache'
    cache.mkdir(exist_ok=True)

    def download(fid):
        e = expected.loc[fid]
        target = cache/(fid+'.npy')
        seal = cache/(fid+'.json')
        if target.exists() and seal.exists():
            try:
                rec = json.loads(seal.read_text())
                assert rec['source_md5']==e.md5 and rec['panel_sha256']==sha(target)
                assert rec['source_bytes']==int(e.bytes) and rec['source_probe_count']==int(e.original_probe_count)
                vec = np.load(target,allow_pickle=False)
                assert vec.shape==(1000,) and vec.dtype==np.float32
                assert np.isclose(np.mean(~np.isfinite(vec)),rec['panel_missing'],atol=1e-12,rtol=0)
                assert np.isclose(rec['static_missing'],float(e.common_probe_missing_fraction),atol=1e-12,rtol=0)
                return fid,rec,vec,'cached'
            except Exception:
                pass
        for attempt in range(5):
            try:
                with urllib.request.urlopen('https://api.gdc.cancer.gov/data/'+fid,timeout=180) as f:
                    b = f.read()
                if len(b)!=int(e.bytes) or hashlib.md5(b).hexdigest()!=e.md5:
                    raise ValueError('Historical source length/MD5 mismatch')
                frame = pd.read_csv(io.BytesIO(b),sep='\t',header=None,names=['probe','beta'],na_values=['NA'])
                if not frame.probe.is_unique or len(frame)!=int(e.original_probe_count):
                    raise ValueError('Historical probe count/uniqueness mismatch')
                if not np.array_equal(probe_index.isin(frame.probe),presence):
                    raise ValueError('Actual structural probe presence differs from frozen EPIC mask')
                v = frame.set_index('probe').beta.reindex(probe_index).to_numpy(dtype=np.float32)
                if np.any((v[np.isfinite(v)]<0)|(v[np.isfinite(v)]>1)):
                    raise ValueError('Invalid beta outside [0,1]')
                m = float(np.mean(~np.isfinite(v)))
                if not np.isclose(m,float(e.common_probe_missing_fraction),atol=1e-12,rtol=0):
                    raise ValueError('Historical missingness mismatch')
                panel = v[panel_ix]
                tmp = target.with_suffix('.tmp')
                with tmp.open('wb') as f: np.save(f,panel,allow_pickle=False)
                tmp.replace(target)
                rec = dict(source_md5=e.md5,source_bytes=len(b),source_probe_count=len(frame),
                           static_missing=m,measured_missing=float(np.mean(~np.isfinite(v[presence]))),
                           panel_missing=float(np.mean(~np.isfinite(panel))),panel_sha256=sha(target))
                atomic_json(seal,rec)
                return fid,rec,panel,'downloaded'
            except Exception as exc:
                print(f'{fid}, attempt {attempt+1}/5: {type(exc).__name__}: {exc}',flush=True)
                if attempt==4: raise RuntimeError(f'{fid}: {exc}') from exc
                time.sleep(min(30,2**attempt))

    data = {}
    errors=[]
    with ThreadPoolExecutor(max_workers=max(1,min(args.workers,8))) as pool:
        jobs={pool.submit(download,fid):fid for fid in ids}
        for done,j in enumerate(as_completed(jobs),1):
            try:
                fid,rec,panel,state=j.result()
                data[fid]=(rec,panel)
            except Exception as exc:
                errors.append(str(exc))
            if done%5==0 or done==len(ids):
                print(f'{len(data)}/{len(ids)} exact historical files verified; {done} checked',flush=True)
    if errors:
        raise RuntimeError(f'{len(errors)} source files failed verification, successful files retained. '+ '; '.join(errors))

    qc=[]; predictions=[]
    for pat,g in eligible.groupby('patient_id',sort=True):
        assert g.subtype.nunique()==1
        fid=min(g.file_id.unique(),key=lambda x:(data[x][0]['measured_missing'],x))
        rec,panel=data[fid]
        study_quality=quality.get(pat,'unavailable')
        included=study_quality=='PASS' and rec['measured_missing']<=.10 and rec['panel_missing']<=.10
        subtype=g.subtype.iloc[0]
        qc.append(dict(patient_id=pat,file_id=fid,study_quality=study_quality,
                       measured_probe_missing_fraction=rec['measured_missing'],structural_absence_fraction=float(np.mean(~presence)),
                       frozen_panel_missing_fraction=rec['panel_missing'],included=included,source_subtype=subtype))
        if included:
            probability,miss=scorer.score_beta(panel)
            assert probability is not None and np.isclose(probability.sum(),1)
            predictions.append(dict(patient_id=pat,subtype=subtype,file_id=fid,prediction=classes[int(probability.argmax())],
                                    **dict(zip(prob_cols,probability.tolist()))))
    new_qc=pd.DataFrame(qc).set_index('patient_id').reindex(original_qc.index)
    new_pred=pd.DataFrame(predictions).set_index('patient_id')
    new_qc.to_csv(out/'reproduced_qc_local.csv')
    new_pred.to_csv(out/'reproduced_predictions_local.csv')
    for col in ['file_id','study_quality','included','source_subtype']:
        assert new_qc[col].equals(original_qc[col]), f'QC mismatch: {col}'
    for col in ['measured_probe_missing_fraction','structural_absence_fraction','frozen_panel_missing_fraction']:
        assert np.allclose(new_qc[col],original_qc[col],atol=1e-12,rtol=0),f'QC mismatch: {col}'
    assert set(new_pred.index)==set(original_pred.index) and len(new_pred)==86
    new_pred=new_pred.reindex(original_pred.index)
    for col in ['subtype','file_id','prediction']:
        assert new_pred[col].equals(original_pred[col]),f'Prediction mismatch: {col}'
    portable_probs=new_pred[prob_cols].to_numpy()
    old_probs=original_pred[prob_cols].to_numpy()
    portable_delta=float(np.max(np.abs(portable_probs-old_probs)))
    # The NumPy single-sample implementation agrees on all classes but may differ
    # slightly in float32 arithmetic. Reconstruct the original batch sklearn
    # scoring procedure from the recovered numerical parameters, without unpickling
    # or fitting an estimator. Keep the portable scorer's deviation separately.
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    X=np.stack([data[fid][1] for fid in new_pred.file_id])
    X=np.where(np.isfinite(X),X,scorer.IMPUTE)
    scaler=StandardScaler()
    scaler.mean_=scorer.CENTER;scaler.scale_=scorer.SCALE
    scaler.var_=scorer.SCALE**2;scaler.n_features_in_=len(scorer.PROBES)
    model=LogisticRegression(C=.1,class_weight='balanced',solver='lbfgs',max_iter=1500)
    model.coef_=scorer.COEF;model.intercept_=scorer.INTERCEPT;model.classes_=np.arange(len(classes))
    model.n_features_in_=len(scorer.PROBES)
    probs=model.predict_proba(scaler.transform(X))
    max_delta=float(np.max(np.abs(probs-old_probs)))
    assert np.allclose(probs,old_probs,atol=1e-12,rtol=0), f'Original batch probability mismatch: {max_delta}'
    assert np.array_equal(probs.argmax(axis=1),portable_probs.argmax(axis=1))
    new_pred.loc[:,prob_cols]=probs
    new_pred.to_csv(out/'reproduced_predictions_local.csv')
    y=np.array([classes.index(v) for v in new_pred.subtype])
    h=probs.argmax(axis=1)
    m=dict(macro_f1=float(f1_score(y,h,average='macro')),balanced_accuracy=float(balanced_accuracy_score(y,h)),
           macro_auc_ovr=float(roc_auc_score(y,probs,multi_class='ovr',average='macro')))
    for name,val in m.items():
        assert np.isclose(val,original_metrics[name],atol=1e-10,rtol=0),f'Historical metric mismatch: {name}'
    rng=np.random.default_rng(20261002)
    bs=[]
    for _ in range(1000):
        ix=np.concatenate([rng.choice(np.flatnonzero(y==c),sum(y==c),replace=True) for c in range(4)])
        bs.append([f1_score(y[ix],h[ix],average='macro'),balanced_accuracy_score(y[ix],h[ix])])
    ci=np.percentile(bs,[2.5,97.5],axis=0)
    m['macro_f1_ci']=ci[:,0].tolist();m['balanced_accuracy_ci']=ci[:,1].tolist()
    for k in ['macro_f1_ci','balanced_accuracy_ci']:
        assert np.allclose(m[k],original_metrics[k],atol=1e-12,rtol=0),f'Historical CI mismatch: {k}'
    cm=confusion_matrix(y,h,labels=list(range(4)))
    pd.DataFrame(cm,index=classes,columns=classes).to_csv(out/'reproduced_confusion.csv')
    class_rows=[]
    for i,c in enumerate(classes):
        tp=int(cm[i,i]);fn=int(cm[i,:].sum()-tp);fp=int(cm[:,i].sum()-tp);tn=int(cm.sum()-tp-fn-fp)
        class_rows.append(dict(subtype=c,n=tp+fn,sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),
                               ppv=tp/(tp+fp) if tp+fp else None,npv=tn/(tn+fn) if tn+fn else None))
    pd.DataFrame(class_rows).to_csv(out/'reproduced_class_metrics.csv',index=False)
    m.update(verified_files=len(data),matched_cases=len(qc),eligible_cases=len(y),
             classification_coverage=len(y)/len(qc),correct_among_all_matched=float(np.trace(cm)/len(qc)),
             correct_among_eligible=float(np.trace(cm)/len(y)),max_absolute_probability_difference=max_delta,
             scoring_implementation='Original batch scikit-learn scoring reconstructed from archive parameters; no fit',
             portable_single_sample_scorer_max_absolute_probability_difference=portable_delta,
             portable_scorer_original_tolerance_passed=bool(np.allclose(portable_probs,old_probs,atol=1e-8,rtol=1e-7)),
             archived_model_sha256=MODEL_SHA,archive_sha256=ADV_SHA,all_qc_and_predictions_matched=True,
             retraining=False,external_parameter_updates=False)
    atomic_json(out/'reproduced_metrics.json',m)
    print(json.dumps(m,indent=2),flush=True)
    print('SUCCESS: exact historical source measurements, QC, predicted classes, aggregate metrics and bootstrap intervals reproduced.',flush=True)


if __name__=='__main__': main()
