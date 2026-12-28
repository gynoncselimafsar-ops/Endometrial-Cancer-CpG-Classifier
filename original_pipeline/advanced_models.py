import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import pathlib,json,warnings,time,itertools,joblib
import numpy as np,pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score,balanced_accuracy_score,roc_auc_score,classification_report,confusion_matrix
P=pathlib.Path(__file__).parent;SEED=int(os.environ.get('ADV_SEED','20261002'));O=P/'advanced_results'/str(SEED);O.mkdir(parents=True,exist_ok=True)
X=np.load(P/'beta_matrix.npy',mmap_mode='r');probes=np.load(P/'probe_ids.npy');meta=pd.read_csv(P/'model_patients.csv');classes=sorted(meta.subtype.unique());y=np.array([classes.index(v) for v in meta.subtype]);KS=[6,10,100,1000]
configs=[(sel,k,model,param) for sel in ['anova','class_balanced'] for k in KS for model,params in [('logistic',[.1,1.]),('svm_rbf',[1.,10.]),('random_forest',[2])] for param in params]
def features(tr):
 a=np.asarray(X[tr]);missing=np.mean(~np.isfinite(a),axis=0)
 with warnings.catch_warnings():warnings.simplefilter('ignore');mu=np.nanmean(a,axis=0)
 j=np.where((missing<=.05)&np.isfinite(mu))[0];b=a[:,j];b=np.where(np.isfinite(b),b,mu[j]);nz=np.var(b,axis=0)>1e-8;j=j[nz];b=b[:,nz]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');score,_=f_classif(b,y[tr]);raw=j[np.argsort(-np.nan_to_num(score,nan=-np.inf,posinf=1e30),kind='stable')];lists=[]
  for cl in range(4):
   sc,_=f_classif(b,(y[tr]==cl).astype(int));lists.append(j[np.argsort(-np.nan_to_num(sc,nan=-np.inf,posinf=1e30),kind='stable')][:5000])
 balanced=[];seen=set()
 for z in zip(*lists):
  for ix in z:
   if ix not in seen:balanced.append(ix);seen.add(ix)
  if len(balanced)>=5000:break
 out={}
 for name,ranking in [('anova',raw),('class_balanced',np.array(balanced))]:
  cand=ranking[:5000];v=a[:,cand];v=np.where(np.isfinite(v),v,mu[cand]);v=v-v.mean(0);v=v/np.maximum(np.sqrt((v*v).sum(0)),1e-12);avail=np.ones(len(cand),bool);chosen=[]
  for pos in range(len(cand)):
   if not avail[pos]:continue
   chosen.append(cand[pos]);avail[np.abs(v.T@v[:,pos])>=.90]=False
   if len(chosen)==100:break
  assert len(chosen)==100
  for k in KS:out[name,k]=np.array(chosen[:k]) if k<=100 else ranking[:k]
 return out,mu

def fit(tr,te,j,mu,model,param):
 a=np.asarray(X[np.ix_(tr,j)]);b=np.asarray(X[np.ix_(te,j)]);a=np.where(np.isfinite(a),a,mu[j]);b=np.where(np.isfinite(b),b,mu[j]);scaler=StandardScaler();a=scaler.fit_transform(a);b=scaler.transform(b)
 if model=='logistic':m=LogisticRegression(C=param,class_weight='balanced',max_iter=1500)
 elif model=='svm_rbf':m=SVC(C=param,kernel='rbf',gamma='scale',class_weight='balanced',probability=True,random_state=SEED)
 else:m=RandomForestClassifier(n_estimators=200,min_samples_leaf=int(param),max_features='sqrt',class_weight='balanced',n_jobs=2,random_state=SEED)
 with warnings.catch_warnings(record=True) as ww:m.fit(a,y[tr])
 assert np.array_equal(m.classes_,np.arange(4));return m.predict_proba(b),m,scaler,len(ww)

def tune(tr,seed):
 scores={c:[] for c in configs};inner=StratifiedKFold(3,shuffle=True,random_state=seed)
 for tt,vv in inner.split(np.zeros(len(tr)),y[tr]):
  ti,vi=tr[tt],tr[vv];f,mu=features(ti)
  for c in configs:
   sel,k,model,param=c;pr,_,_,_=fit(ti,vi,f[sel,k],mu,model,param);scores[c].append(f1_score(y[vi],pr.argmax(1),average='macro'))
 return scores

def measure(pr):
 hat=pr.argmax(1);return {'macro_f1':f1_score(y,hat,average='macro'),'balanced_accuracy':balanced_accuracy_score(y,hat),'macro_auc_ovr':roc_auc_score(y,pr,multi_class='ovr',average='macro')}
start=time.time();pred={c:np.zeros((len(y),4)) for c in configs};selectedpred=np.zeros((len(y),4));foldrows=[];selection=[];folds=[]
for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y),1):
 assert not set(meta.patient_id.iloc[tr])&set(meta.patient_id.iloc[te]);scores=tune(tr,SEED+fold);f,mu=features(tr)
 for c in configs:
  sel,k,model,param=c;pr,_,_,nw=fit(tr,te,f[sel,k],mu,model,param);pred[c][te]=pr
  foldrows.append({'fold':fold,'selector':sel,'panel_size':k,'model':model,'parameter':param,'inner_macro_f1':float(np.mean(scores[c])),'outer_macro_f1':f1_score(y[te],pr.argmax(1),average='macro'),'warnings':nw})
 best=max(configs,key=lambda c:np.mean(scores[c]));selectedpred[te]=pred[best][te];sel,k,model,param=best
 selection.append({'fold':fold,'selector':sel,'panel_size':k,'model':model,'parameter':param,'inner_macro_f1':float(np.mean(scores[best]))})
 for ix in te:folds.append({'patient_id':meta.patient_id.iloc[ix],'fold':fold})
 pd.DataFrame(foldrows).to_csv(O/'fold_metrics.csv',index=False);pd.DataFrame(selection).to_csv(O/'inner_selected_configurations.csv',index=False)
 print('seed',SEED,'outer fold',fold,'selected',best,'elapsed',round(time.time()-start),flush=True)
rows=[]
for c,pr in pred.items():
 assert np.allclose(pr.sum(1),1);sel,k,model,param=c;rows.append({'selector':sel,'panel_size':k,'model':model,'parameter':param,**measure(pr)})
 tag=f'{sel}_{k}_{model}_{param}';d=meta[['patient_id','subtype']].copy();d['prediction']=[classes[v] for v in pr.argmax(1)]
 for cl,name in enumerate(classes):d['prob_'+name]=pr[:,cl]
 d.to_csv(O/(tag+'_predictions.csv'),index=False)
 assert len(d)==370 and d.patient_id.nunique()==370
pd.DataFrame(rows).to_csv(O/'candidate_metrics.csv',index=False)
(O/'selected_procedure_metrics.json').write_text(json.dumps(measure(selectedpred),indent=2));(O/'selected_procedure_class_metrics.json').write_text(json.dumps(classification_report(y,selectedpred.argmax(1),target_names=classes,output_dict=True),indent=2))
pd.DataFrame(confusion_matrix(y,selectedpred.argmax(1)),index=classes,columns=classes).to_csv(O/'selected_procedure_confusion.csv')
d=meta[['patient_id','subtype']].copy();d['prediction']=[classes[v] for v in selectedpred.argmax(1)]
for cl,name in enumerate(classes):d['prob_'+name]=selectedpred[:,cl]
d.to_csv(O/'selected_procedure_predictions.csv',index=False);pd.DataFrame(folds).to_csv(O/'outer_folds.csv',index=False)
(O/'protocol.json').write_text(json.dumps({'seed':SEED,'outer_folds':5,'inner_folds':3,'configs':configs,'selection':'inner macro F1 over selector, panel size, algorithm and parameter','correlation_limit':.90,'class_balanced_selector':'round-robin top CpGs from each one-versus-rest ANOVA list; compact panels correlation-pruned; 1000 reference unpruned','models':'scaled class-weighted multinomial logistic, RBF SVM with training-only probability estimation, random forest 200 trees min leaf 2','classes':classes},indent=2))
print('SELECTED PROCEDURE',measure(selectedpred),flush=True)
# A development model is frozen using TCGA only, before external evaluation.
if os.environ.get('ADV_FREEZE')=='1':
 tr=np.arange(len(y));scores=tune(tr,SEED+100);best=max(configs,key=lambda c:np.mean(scores[c]));f,mu=features(tr);sel,k,model,param=best;j=f[sel,k];_,m,sc,_=fit(tr,tr,j,mu,model,param)
 artifact={'model':m,'scaler':sc,'probes':probes[j],'means':mu[j],'classes':classes,'configuration':best,'seed':SEED,'intended_use':'research genomic subtype prediction; external evaluation pending'}
 joblib.dump(artifact,O/'frozen_tcga_model.joblib');pd.DataFrame({'probe':probes[j],'training_mean':mu[j]}).to_csv(O/'frozen_panel.csv',index=False)
 (O/'frozen_configuration.json').write_text(json.dumps({'selector':sel,'panel_size':k,'model':model,'parameter':param,'inner_macro_f1':float(np.mean(scores[best]))},indent=2));print('FROZEN',best,flush=True)
