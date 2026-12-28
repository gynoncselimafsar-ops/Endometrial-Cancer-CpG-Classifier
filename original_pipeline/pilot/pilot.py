import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import pathlib,json,warnings,time
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,f1_score,roc_auc_score,confusion_matrix,classification_report
SEED=int(os.environ.get('PILOT_SEED','20261002'))
P=pathlib.Path(__file__).parent;O=P/'pilot_results'/('pruned_'+str(SEED));O.mkdir(exist_ok=True)
X=np.load(P/'beta_matrix.npy',mmap_mode='r');probes=np.load(P/'probe_ids.npy');meta=pd.read_csv(P/'model_patients.csv');classes=sorted(meta.subtype.unique());y=np.array([classes.index(v) for v in meta.subtype]);assert len(set(meta.patient_id))==len(y)
KS=[6,10,20,50,100,1000];CS=[.01,.1,1.];pred={k:np.zeros((len(y),4)) for k in KS};foldrows=[];selected=[];foldassign=[]
def rank(idx):
 a=np.asarray(X[idx]);missing=np.mean(~np.isfinite(a),axis=0);good=(missing<=.05)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');mu=np.nanmean(a,axis=0)
 good&=np.isfinite(mu);j=np.where(good)[0];b=np.asarray(a[:,j]);b=np.where(np.isfinite(b),b,mu[j]);var=np.var(b,axis=0);nz=var>1e-8;j=j[nz];b=b[:,nz]
 with warnings.catch_warnings():warnings.simplefilter('ignore');score,_=f_classif(b,y[idx])
 score=np.nan_to_num(score,nan=-np.inf,posinf=1e30);order=np.argsort(-score,kind='stable');raw=j[order]
 # Compact panels: greedy training-only pruning at absolute Pearson r >= 0.90.
 cand=raw[:5000];v=np.asarray(a[:,cand]);v=np.where(np.isfinite(v),v,mu[cand]);v=v-v.mean(0);norm=np.sqrt(np.sum(v*v,axis=0));v=v/np.maximum(norm,1e-12)
 available=np.ones(len(cand),dtype=bool);chosen=[]
 for pos in range(len(cand)):
  if not available[pos]:continue
  chosen.append(cand[pos]);corr=v.T@v[:,pos];available[np.abs(corr)>=.90]=False
  if len(chosen)==100:break
 assert len(chosen)==100
 return {k:(np.array(chosen[:k]) if k<=100 else raw[:k]) for k in KS},mu

def fit_predict(tr,te,j,C,mu):
 a=np.asarray(X[np.ix_(tr,j)]);b=np.asarray(X[np.ix_(te,j)]);a=np.where(np.isfinite(a),a,mu[j]);b=np.where(np.isfinite(b),b,mu[j]);s=StandardScaler();a=s.fit_transform(a);b=s.transform(b)
 model=LogisticRegression(C=C,class_weight='balanced',solver='lbfgs',max_iter=1500)
 with warnings.catch_warnings(record=True) as ww:model.fit(a,y[tr])
 assert np.array_equal(model.classes_,np.arange(4))
 return model.predict_proba(b),model,s,len(ww)
outer=StratifiedKFold(5,shuffle=True,random_state=SEED);start=time.time()
for fold,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y),1):
 assert not set(meta.patient_id.iloc[tr]) & set(meta.patient_id.iloc[te])
 scores={(k,c):[] for k in KS for c in CS};inner=StratifiedKFold(3,shuffle=True,random_state=SEED+fold)
 for it,iv in inner.split(np.zeros(len(tr)),y[tr]):
  ti,vi=tr[it],tr[iv];ranking,mu=rank(ti)
  for k in KS:
   for c in CS:
    pr,_,_,nw=fit_predict(ti,vi,ranking[k],c,mu);scores[k,c].append(f1_score(y[vi],pr.argmax(1),average='macro'))
 ranking,mu=rank(tr)
 for k in KS:
  c=max(CS,key=lambda c:(np.mean(scores[k,c]),-c));j=ranking[k];pr,model,sc,nw=fit_predict(tr,te,j,c,mu);pred[k][te]=pr
  foldrows.append({'fold':fold,'panel_size':k,'C':c,'inner_macro_f1':float(np.mean(scores[k,c])),'test_macro_f1':f1_score(y[te],pr.argmax(1),average='macro'),'test_balanced_accuracy':balanced_accuracy_score(y[te],pr.argmax(1)),'warnings':nw})
  for pos,ix in enumerate(j):selected.append({'fold':fold,'panel_size':k,'rank':pos+1,'probe':probes[ix]})
 for ix in te:foldassign.append({'patient_id':meta.patient_id.iloc[ix],'outer_fold':fold,'true_class':classes[y[ix]]})
 pd.DataFrame(foldrows).to_csv(O/'fold_metrics.csv',index=False);pd.DataFrame(selected).to_csv(O/'fold_selected_probes.csv',index=False)
 print('Completed outer fold',fold,'elapsed',round(time.time()-start),flush=True)
metrics=[];rng=np.random.default_rng(20261002)
for k in KS:
 pr=pred[k];assert np.allclose(pr.sum(axis=1),1);hat=pr.argmax(1)
 # Stratified patient resampling; conditional intervals do not refit the model.
 bs=[]
 for b in range(1000):
  ix=np.concatenate([rng.choice(np.where(y==c)[0],sum(y==c),replace=True) for c in range(4)]);bs.append([f1_score(y[ix],hat[ix],average='macro'),balanced_accuracy_score(y[ix],hat[ix])])
 ci=np.percentile(bs,[2.5,97.5],axis=0)
 metrics.append({'panel_size':k,'macro_f1':f1_score(y,hat,average='macro'),'balanced_accuracy':balanced_accuracy_score(y,hat),'macro_auc_ovr':roc_auc_score(y,pr,multi_class='ovr',average='macro'),'macro_f1_ci_low':ci[0,0],'macro_f1_ci_high':ci[1,0],'balanced_accuracy_ci_low':ci[0,1],'balanced_accuracy_ci_high':ci[1,1]})
 out=meta[['patient_id','subtype']].copy();out['predicted_class']=[classes[c] for c in hat]
 for c,name in enumerate(classes):out['prob_'+name]=pr[:,c]
 out.to_csv(O/f'oof_predictions_{k}.csv',index=False)
 pd.DataFrame(confusion_matrix(y,hat),index=classes,columns=classes).to_csv(O/f'confusion_{k}.csv')
 (O/f'class_metrics_{k}.json').write_text(json.dumps(classification_report(y,hat,target_names=classes,output_dict=True),indent=2))
 sub=pd.DataFrame(selected);sub=sub[sub.panel_size==k];stab=sub.groupby('probe').agg(folds_selected=('fold','nunique'),mean_rank=('rank','mean')).sort_values(['folds_selected','mean_rank'],ascending=[False,True]);stab.to_csv(O/f'feature_stability_{k}.csv')
pd.DataFrame(metrics).to_csv(O/'overall_metrics.csv',index=False);pd.DataFrame(foldassign).to_csv(O/'outer_folds.csv',index=False)
(O/'protocol.json').write_text(json.dumps({'classes':classes,'panel_sizes':KS,'C_grid':CS,'outer_folds':5,'inner_folds':3,'repeats':1,'seed':SEED,'feature_selection':'training-only missingness <=5%, nonzero variance, ANOVA F ranking; compact panels pruned at abs(r)>=0.90 among top 5000; 1000-probe reference unpruned','primary_metric':'macro F1','classifier':'class-weighted scaled multinomial logistic regression','interval_method':'1000 stratified patient bootstrap of pooled OOF predictions; no model refitting; conditional uncertainty only','external_validation':False,'clinical_classifier':False},indent=2))
print(pd.DataFrame(metrics).to_string(index=False),flush=True)
