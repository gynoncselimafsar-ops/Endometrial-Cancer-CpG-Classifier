import pathlib,json,hashlib,time
import numpy as np,pandas as pd,joblib
from sklearn.metrics import f1_score,balanced_accuracy_score,roc_auc_score,classification_report,confusion_matrix
P=pathlib.Path(__file__).parent;O=P/'external_results';O.mkdir(exist_ok=True);modelpath=P/'advanced_results/20261002/frozen_tcga_model.joblib'
assert modelpath.exists();a=joblib.load(modelpath);modelhash=hashlib.sha256(modelpath.read_bytes()).hexdigest();pr=np.load(P/'probe_ids.npy');lookup={v:i for i,v in enumerate(pr)};j=np.array([lookup[v] for v in a['probes']]);m=pd.read_csv(P/'cptac_eligible.csv');samples=json.load(open(P/'cptac_cbio_samples.json'));quality={x['patientId']:x['value'] for x in samples if x['clinicalAttributeId']=='METHYLATION_QUALITY'}
assert not json.load(open(P/'cptac_download_status.json'))['failures']
presence=np.load(P/'external_probe_presence.npy');assert len(presence)==len(pr)
rows=[];X=[];qc=[]
for pat,d in m.groupby('patient_id'):
 assert d.subtype.nunique()==1
 opts=[]
 for fid in sorted(d.file_id.unique()):
  v=np.load(P/'cptac_cache'/(fid+'.npz'))['beta'];opts.append((float(np.mean(~np.isfinite(v[presence]))),fid,v))
 missing,fid,v=min(opts,key=lambda z:(z[0],z[1]));panelmiss=float(np.mean(~np.isfinite(v[j])));passpublished=quality.get(pat)=='PASS';included=passpublished and missing<=.10 and panelmiss<=.10
 qc.append({'patient_id':pat,'file_id':fid,'study_quality':quality.get(pat,'unavailable'),'measured_probe_missing_fraction':missing,'structural_absence_fraction':float(np.mean(~presence)),'frozen_panel_missing_fraction':panelmiss,'included':included,'source_subtype':d.subtype.iloc[0]})
 if included:rows.append({'patient_id':pat,'subtype':d.subtype.iloc[0],'file_id':fid});X.append(v[j])
pd.DataFrame(qc).to_csv(O/'external_sample_qc.csv',index=False);assert X,'No eligible external samples under fixed QC rules'
meta=pd.DataFrame(rows);X=np.stack(X);classes=a['classes'];y=np.array([classes.index(v) for v in meta.subtype]);assert len(set(meta.patient_id))==len(y)
assert not set(meta.patient_id)&set(pd.read_csv(P/'model_patients.csv').patient_id)
X=np.where(np.isfinite(X),X,a['means']);X=a['scaler'].transform(X);prob=a['model'].predict_proba(X);hat=prob.argmax(1);assert np.allclose(prob.sum(1),1)
for c,name in enumerate(classes):meta['prob_'+name]=prob[:,c]
meta['prediction']=[classes[c] for c in hat];meta.to_csv(O/'external_predictions.csv',index=False)
metrics={'macro_f1':f1_score(y,hat,average='macro'),'balanced_accuracy':balanced_accuracy_score(y,hat),'macro_auc_ovr':roc_auc_score(y,prob,multi_class='ovr',average='macro'),'n':len(y),'class_counts':meta.subtype.value_counts().to_dict(),'matched_patients':m.patient_id.nunique(),'published_quality_pass':sum(q['study_quality']=='PASS' for q in qc),'excluded_patients':len(qc)-len(y),'frozen_model_sha256':modelhash,'frozen_model_configuration':a['configuration'],'external_retraining':False,'external_batch_adjustment':False}
rng=np.random.default_rng(20261002);bs=[]
for b in range(1000):
 ix=np.concatenate([rng.choice(np.where(y==c)[0],sum(y==c),replace=True) for c in range(4)]);bs.append([f1_score(y[ix],hat[ix],average='macro'),balanced_accuracy_score(y[ix],hat[ix])])
ci=np.percentile(bs,[2.5,97.5],axis=0);metrics['macro_f1_ci']=ci[:,0].tolist();metrics['balanced_accuracy_ci']=ci[:,1].tolist()
(O/'external_metrics.json').write_text(json.dumps(metrics,indent=2));(O/'external_class_metrics.json').write_text(json.dumps(classification_report(y,hat,target_names=classes,output_dict=True),indent=2));pd.DataFrame(confusion_matrix(y,hat),index=classes,columns=classes).to_csv(O/'external_confusion.csv')
(O/'external_protocol.json').write_text(json.dumps({'cohort':'CPTAC discovery, cBioPortal ucec_cptac_2020 GENOMICS_SUBTYPE','mapping':{'CNV_high':'UCEC_CN_HIGH','CNV_low':'UCEC_CN_LOW','MSI-H':'UCEC_MSI','POLE':'UCEC_POLE'},'qc':'published methylation quality PASS; <=10% missing among static TCGA probes represented on EPIC (structural assay absence excluded from QC denominator); <=10% missing in frozen panel','duplicate_rule':'least missing; file ID tie-break; no outcome use','preprocessing':'TCGA fitted imputation and scaling only; no external parameter updates','confidence_intervals':'1000 stratified external patient bootstraps, conditional on frozen model','QC_revision':'Before any external predictions, structural assay absence was separated from technical missingness; frozen model unchanged', 'TCGA_model_mtime_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(modelpath.stat().st_mtime))},indent=2));print(json.dumps(metrics,indent=2));print('POLE',json.load(open(O/'external_class_metrics.json'))['UCEC_POLE'])
