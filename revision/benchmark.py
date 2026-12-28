"""Revision-only TCGA algorithm-restricted comparisons. Original frozen CPTAC model is untouched."""
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
import argparse,hashlib,json,pathlib,time,warnings
from importlib.metadata import version
import numpy as np
import pandas as pd

SEEDS=(20261002,20261003,20261004)
CLASSES=["UCEC_CN_HIGH","UCEC_CN_LOW","UCEC_MSI","UCEC_POLE"]
MODELS=("xgboost","lightgbm","catboost")
KS=(6,10,100,1000)
SELECTORS=("anova","class_balanced")
# Two complexity levels per learner, fixed in advance of revision runs.
GRID={"xgboost":(3,5),"lightgbm":(7,31),"catboost":(3,5)}
CONFIGS=[(sel,k,model,param) for sel in SELECTORS for k in KS for model in MODELS for param in GRID[model]]

def verify_baselines(data):
    b=pd.read_csv(data/"advanced_results/nested_comparison_by_repeat.csv")
    b=b[b.comparison=="model"].copy()
    assert len(b)==9 and set(b.value)=={"logistic","svm_rbf","random_forest"} and set(b.seed)==set(SEEDS)
    m=pd.read_csv(data/"model_patients.csv")
    assert len(m)==370 and m.patient_id.is_unique
    for seed in SEEDS:
        folds=pd.read_csv(data/f"advanced_results/{seed}/outer_folds.csv")
        assert len(folds)==370 and folds.patient_id.is_unique and set(folds.patient_id)==set(m.patient_id)
        assert set(folds.fold)==set(range(1,6))
    return b,m

def features(X,y,tr):
    """Exact original training-only feature selector, computed once per split."""
    from sklearn.feature_selection import f_classif
    a=np.asarray(X[tr]); missing=np.mean(~np.isfinite(a),axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore");mu=np.nanmean(a,axis=0)
    j=np.where((missing<=.05)&np.isfinite(mu))[0];b=a[:,j]
    b=np.where(np.isfinite(b),b,mu[j]);nz=np.var(b,axis=0)>1e-8;j=j[nz];b=b[:,nz]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score,_=f_classif(b,y[tr])
        raw=j[np.argsort(-np.nan_to_num(score,nan=-np.inf,posinf=1e30),kind="stable")]
        lists=[]
        for cl in range(4):
            sc,_=f_classif(b,(y[tr]==cl).astype(int))
            lists.append(j[np.argsort(-np.nan_to_num(sc,nan=-np.inf,posinf=1e30),kind="stable")][:5000])
    balanced=[];seen=set()
    for zz in zip(*lists):
        for ix in zz:
            if ix not in seen:balanced.append(ix);seen.add(ix)
        if len(balanced)>=5000:break
    out={}
    for name,ranking in (("anova",raw),("class_balanced",np.array(balanced))):
        cand=ranking[:5000];v=a[:,cand];v=np.where(np.isfinite(v),v,mu[cand])
        v=v-v.mean(0);v=v/np.maximum(np.sqrt((v*v).sum(0)),1e-12)
        avail=np.ones(len(cand),bool);chosen=[]
        for pos in range(len(cand)):
            if not avail[pos]:continue
            chosen.append(cand[pos]);avail[np.abs(v.T@v[:,pos])>=.90]=False
            if len(chosen)==100:break
        assert len(chosen)==100 and len(ranking)>=1000
        for k in KS:out[name,k]=np.array(chosen[:k]) if k<=100 else ranking[:k]
    return out,mu

def scaled(X,tr,te,j,mu):
    from sklearn.preprocessing import StandardScaler
    a=np.asarray(X[np.ix_(tr,j)]);b=np.asarray(X[np.ix_(te,j)])
    a=np.where(np.isfinite(a),a,mu[j]);b=np.where(np.isfinite(b),b,mu[j])
    scaler=StandardScaler();return scaler.fit_transform(a),scaler.transform(b)

def fit_predict(name,param,a,b,y,seed):
    from sklearn.utils.class_weight import compute_sample_weight
    if name=="xgboost":
        from xgboost import XGBClassifier
        model=XGBClassifier(objective="multi:softprob",num_class=4,n_estimators=200,learning_rate=.05,max_depth=param,subsample=1.0,colsample_bytree=1.0,random_state=seed,n_jobs=2,tree_method="hist",verbosity=0)
    elif name=="lightgbm":
        from lightgbm import LGBMClassifier
        model=LGBMClassifier(objective="multiclass",num_class=4,n_estimators=200,learning_rate=.05,num_leaves=param,random_state=seed,n_jobs=2,verbosity=-1,deterministic=True,force_col_wise=True)
    elif name=="catboost":
        from catboost import CatBoostClassifier
        model=CatBoostClassifier(loss_function="MultiClass",iterations=200,learning_rate=.05,depth=param,random_seed=seed,thread_count=2,verbose=False,allow_writing_files=False)
    else:raise ValueError(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",category=UserWarning)
        model.fit(a,y,sample_weight=compute_sample_weight("balanced",y))
        prob=np.asarray(model.predict_proba(b),dtype=float)
    assert np.array_equal(np.asarray(model.classes_,dtype=int),np.arange(4))
    assert prob.shape==(len(b),4) and np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
    return prob

def measure(y,prob):
    from sklearn.metrics import balanced_accuracy_score,f1_score,roc_auc_score,classification_report
    hat=prob.argmax(1);c=classification_report(y,hat,labels=np.arange(4),target_names=CLASSES,output_dict=True,zero_division=0)
    d={"macro_f1":f1_score(y,hat,average="macro"),"balanced_accuracy":balanced_accuracy_score(y,hat),"macro_auc_ovr":roc_auc_score(y,prob,multi_class="ovr",average="macro"),"pole_sensitivity":c[CLASSES[3]]["recall"],"pole_ppv":c[CLASSES[3]]["precision"]}
    for cl in CLASSES:d["sensitivity_"+cl]=c[cl]["recall"]
    return d

def atomic_csv(frame,path):
    tmp=path.with_suffix(".tmp"); frame.to_csv(tmp,index=False);tmp.replace(path)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent/"tcga_data")
    ap.add_argument("--output",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent/"benchmark_results")
    ap.add_argument("--metadata-only",action="store_true")
    args=ap.parse_args();data=args.data.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    baseline,meta=verify_baselines(data)
    if args.metadata_only:
        print("Archived comparator rows and all 3 outer-fold assignments validated. New configs:",len(CONFIGS));return
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import f1_score
    from prepare_tcga import sha
    versions={p:version(p) for p in ("numpy","pandas","scikit-learn","scipy","xgboost","lightgbm","catboost")}
    if versions["scikit-learn"]!="1.8.0":raise RuntimeError("Use the archived scikit-learn version 1.8.0")
    path=data/"beta_matrix.npy";provenance=json.loads((data/"matrix_provenance.json").read_text())
    if sha(path)!=provenance["matrix_sha256"]:raise RuntimeError("Unverified matrix hash")
    # Mark checkpoints with exact matrix, grid, software versions and script hash.
    protocol={"matrix_sha256":provenance["matrix_sha256"],"script_sha256":sha(pathlib.Path(__file__)),"versions":versions,"seeds":list(SEEDS),"outer_folds":5,"inner_folds":3,"grid":CONFIGS,"class_weights":"balanced computed within training partitions","selection":"inner macro F1 within each learner; fixed grid; tie: first in CONFIGS","CPTAC":"not used"}
    proto=out/"revision_benchmark_protocol.json"
    protocol=json.loads(json.dumps(protocol))
    if proto.exists() and json.loads(proto.read_text())!=protocol:raise RuntimeError("Checkpoint protocol differs; choose a new output directory")
    proto.write_text(json.dumps(protocol,indent=2))
    X=np.load(path,mmap_mode="r",allow_pickle=False);y=np.array([CLASSES.index(v) for v in meta.subtype])
    assert X.shape==(370,431531) and X.dtype==np.float32
    all_rows=[];start=time.time()
    for seed in SEEDS:
        folder=out/str(seed);folder.mkdir(exist_ok=True)
        folds=pd.read_csv(data/f"advanced_results/{seed}/outer_folds.csv").set_index("patient_id").reindex(meta.patient_id).fold.to_numpy()
        # Independently confirm archived fold assignment against original splitting code.
        for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.zeros(len(y)),y),1):
            assert np.array_equal(np.where(folds==fold)[0],te)
        for fold in range(1,6):
            tr=np.where(folds!=fold)[0];te=np.where(folds==fold)[0]
            checkpoint=folder/f"fold_{fold}.csv";details=folder/f"fold_{fold}_inner_scores.csv"
            if checkpoint.exists() and details.exists():
                chk=pd.read_csv(checkpoint)
                assert len(chk)==len(te)*3 and set(chk.patient_id)==set(meta.patient_id.iloc[te]) and chk.groupby("model").patient_id.nunique().eq(len(te)).all()
                print(f"{seed} fold {fold}: verified checkpoint",flush=True);continue
            print(f"{seed} fold {fold}: nested training started",flush=True)
            scores={c:[] for c in CONFIGS}
            for inner,(tt,vv) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed+fold).split(np.zeros(len(tr)),y[tr]),1):
                ti,vi=tr[tt],tr[vv];f,mu=features(X,y,ti)
                for sel in SELECTORS:
                    for k in KS:
                        a,b=scaled(X,ti,vi,f[sel,k],mu)
                        for model in MODELS:
                            for param in GRID[model]:
                                c=(sel,k,model,param);prob=fit_predict(model,param,a,b,y[ti],seed)
                                scores[c].append(f1_score(y[vi],prob.argmax(1),average="macro"))
                print(f"{seed} fold {fold}, inner {inner}/3 complete; elapsed {round(time.time()-start)/60:.1f} min",flush=True)
            f,mu=features(X,y,tr); rows=[]; ds=[]
            for c in CONFIGS:ds.append(dict(zip(("selector","panel_size","model","parameter"),c),inner_macro_f1=float(np.mean(scores[c]))))
            for model in MODELS:
                best=max((c for c in CONFIGS if c[2]==model),key=lambda c:np.mean(scores[c]))
                sel,k,_,param=best;a,b=scaled(X,tr,te,f[sel,k],mu)
                prob=fit_predict(model,param,a,b,y[tr],seed)
                for ix,pred in zip(te,prob):
                    rows.append({"seed":seed,"fold":fold,"model":model,"selector":sel,"panel_size":k,"parameter":param,"inner_macro_f1":float(np.mean(scores[best])),"patient_id":meta.patient_id.iloc[ix],"subtype":CLASSES[y[ix]],"prediction":CLASSES[pred.argmax()],**dict(zip(["prob_"+c for c in CLASSES],pred))})
            atomic_csv(pd.DataFrame(ds),details);atomic_csv(pd.DataFrame(rows),checkpoint)
            print(f"{seed} fold {fold}: checkpoint saved",flush=True)
        rep=pd.concat([pd.read_csv(folder/f"fold_{fold}.csv") for fold in range(1,6)],ignore_index=True)
        for model in MODELS:
            pp=rep[rep.model==model].set_index("patient_id").reindex(meta.patient_id)
            assert len(pp)==370 and pp.index.is_unique and pp.subtype.tolist()==meta.subtype.tolist()
            prob=pp[["prob_"+c for c in CLASSES]].to_numpy()
            all_rows.append({"seed":seed,"comparison":"model","value":model,**measure(y,prob)})
        atomic_csv(rep,folder/"out_of_fold_predictions.csv")
    fresh=pd.DataFrame(all_rows);comb=pd.concat([baseline,fresh],ignore_index=True,sort=False)
    comb["provenance"]=np.where(comb.value.isin(MODELS),"revision TCGA nested evaluation","original archived TCGA nested evaluation")
    atomic_csv(comb,out/"six_algorithm_by_repeat.csv")
    summary=comb.groupby("value",sort=False).agg(macro_f1_mean=("macro_f1","mean"),balanced_accuracy_mean=("balanced_accuracy","mean"),balanced_accuracy_min=("balanced_accuracy","min"),balanced_accuracy_max=("balanced_accuracy","max"),pole_sensitivity_mean=("pole_sensitivity","mean"),pole_ppv_mean=("pole_ppv","mean")).reset_index()
    atomic_csv(summary,out/"six_algorithm_summary.csv")
    print(summary.to_string(index=False),flush=True)
    print("Complete. CPTAC validation and original frozen model unchanged.",flush=True)

if __name__=="__main__":main()
