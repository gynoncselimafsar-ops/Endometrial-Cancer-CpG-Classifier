"""Recover exactly the archived QC-eligible TCGA matrix from public GDC files.
No CPTAC data are fetched or used. Run with ordinary internet access.
"""
import argparse, csv, hashlib, io, json, pathlib, shutil, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

PILOT_SHA="1cc44acdd9453ccab5cefddd8c3b99059c930082f1c38ae8442b757102eb12bf"
ADV_SHA="75458d8c78d841afd44765711d34aefb525e805b4dace22b3920274abff39379"
SEEDS=(20261002,20261003,20261004)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot",type=pathlib.Path,default=pathlib.Path.home()/"Downloads"/"Endometrial_CpG_Pilot_Results.zip")
    ap.add_argument("--advanced",type=pathlib.Path,default=pathlib.Path.home()/"Downloads"/"Endometrial_CpG_Advanced_External_Validation.zip")
    ap.add_argument("--data",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent/"tcga_data")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--metadata-only",action="store_true")
    args=ap.parse_args(); out=args.data.resolve();out.mkdir(parents=True,exist_ok=True)
    if sha(args.pilot)!=PILOT_SHA or sha(args.advanced)!=ADV_SHA:
        raise RuntimeError("Archive hashes differ from the verified originals; do not combine unverified inputs.")
    with zipfile.ZipFile(args.pilot) as p,zipfile.ZipFile(args.advanced) as a:
        ar="Endometrial_CpG_Advanced/"
        for name in ["model_patients.csv","sample_qc.csv","qc_summary.json","probe_ids.npy","advanced_results/nested_comparison_by_repeat.csv","advanced_results/nested_comparison_summary.csv","advanced_results/selected_procedure_by_repeat.csv",*[f"advanced_results/{s}/outer_folds.csv" for s in SEEDS]]:
            dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(a.read(ar+name))
        (out/"download_integrity.csv").write_bytes(p.read("Endometrial_CpG_Pilot/download_integrity.csv"))
    meta=pd.read_csv(out/"model_patients.csv");q=pd.read_csv(out/"sample_qc.csv").set_index("patient_id")
    expected=pd.read_csv(out/"download_integrity.csv").set_index("file_id")
    probes=np.load(out/"probe_ids.npy",allow_pickle=False)
    assert len(meta)==370 and meta.patient_id.is_unique and meta.file_id.is_unique
    assert len(probes)==431531 and len(set(probes))==len(probes)
    assert set(meta.file_id).issubset(expected.index)
    assert meta.file_id.tolist()==q.loc[meta.patient_id,"chosen_file_id"].tolist()
    assert q.loc[meta.patient_id,"included"].all()
    nbytes=int(expected.loc[meta.file_id,"bytes"].sum())
    print(f"Verified archived inputs: {len(meta)} patients, {len(probes)} probes, {nbytes/1e9:.2f} GB original transfer.",flush=True)
    if args.metadata_only:return
    if shutil.disk_usage(out).free<8*1024**3:raise RuntimeError("Need at least 8 GiB available for resumable cache and matrix.")
    cache=out/"row_cache";cache.mkdir(exist_ok=True)
    # Reuse only locally saved rows whose sidecars match the original checksums and arrays.
    probe_index=pd.Index(probes)
    def row_for(i):
        fid=meta.file_id.iloc[i]; pat=meta.patient_id.iloc[i]; exp=expected.loc[fid]
        dst=cache/(fid+".npy");seal=cache/(fid+".json")
        def checked(v):
            if v.shape!=(len(probes),) or v.dtype!=np.float32:raise ValueError("Unexpected row shape/dtype")
            missing=float(np.mean(~np.isfinite(v)))
            if not np.isclose(missing,float(q.loc[pat,"missing_fraction"]),atol=1e-12,rtol=0):raise ValueError("QC missingness differs from archive")
            if np.any((v[np.isfinite(v)]<0)|(v[np.isfinite(v)]>1)):raise ValueError("Beta outside [0,1]")
        if dst.exists() and seal.exists():
            try:
                s=json.loads(seal.read_text())
                if s["source_md5"]==exp.md5 and s["row_sha256"]==sha(dst):
                    v=np.load(dst,allow_pickle=False); checked(v);return i,dst,"cached"
            except Exception:pass
        for attempt in range(5):
            try:
                with urllib.request.urlopen("https://api.gdc.cancer.gov/data/"+fid,timeout=120) as f:b=f.read()
                if len(b)!=int(exp.bytes) or hashlib.md5(b).hexdigest()!=exp.md5:
                    raise ValueError("GDC content differs from historical source bytes")
                frame=pd.read_csv(io.BytesIO(b),sep="\t",header=None,names=["probe","beta"],na_values=["NA"])
                if not frame.probe.is_unique or len(frame)!=int(exp.rows):raise ValueError("Probe count or uniqueness differs")
                v=frame.set_index("probe").beta.reindex(probe_index).to_numpy(dtype=np.float32)
                checked(v)
                tmp=dst.with_suffix(".tmp")
                with tmp.open("wb") as f:np.save(f,v,allow_pickle=False)
                tmp.replace(dst)
                seal.write_text(json.dumps({"source_md5":exp.md5,"source_bytes":int(exp.bytes),"row_sha256":sha(dst)}))
                return i,dst,"downloaded"
            except Exception as e:
                print(f"Retrieval attempt {attempt+1}/5 for {fid}: {type(e).__name__}: {e}",flush=True)
                if attempt==4:raise RuntimeError(f"{fid}: {e}") from e
                time.sleep(min(30,2**attempt))
    final=out/"beta_matrix.npy";tmp=out/"beta_matrix.incomplete.npy"
    if final.exists():
        provenance=out/"matrix_provenance.json"
        if provenance.exists():
            rec=json.loads(provenance.read_text())
            if rec.get("matrix_sha256")==sha(final) and rec.get("advanced_sha256")==ADV_SHA and rec.get("pilot_sha256")==PILOT_SHA:
                print("Verified existing final matrix, skipping downloads.",flush=True);return
        raise RuntimeError("An unverified matrix already exists. Preserve it and use a new --data directory.")
    matrix=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float32,shape=(len(meta),len(probes)))
    failures=[]
    verified=0
    with ThreadPoolExecutor(max_workers=max(1,min(args.workers,8))) as ex:
        jobs=[ex.submit(row_for,i) for i in range(len(meta))]
        for done,j in enumerate(as_completed(jobs),1):
            try:
                i,path,status=j.result();matrix[i]=np.load(path,allow_pickle=False)
                verified+=1
            except Exception as e:
                failures.append(str(e))
                print(f"Row not verified: {e}",flush=True)
            if done%10==0 or done==len(meta):print(f"{verified}/{len(meta)} exact-source rows verified; {done} checked",flush=True)
    if failures:
        matrix.flush();del matrix
        raise RuntimeError(f"{len(failures)} rows could not be verified; {verified} verified rows retained. Details: {'; '.join(failures)}")
    matrix.flush();del matrix;tmp.replace(final)
    (out/"matrix_provenance.json").write_text(json.dumps({"matrix_sha256":sha(final),"pilot_sha256":PILOT_SHA,"advanced_sha256":ADV_SHA,"patients":370,"probes":431531,"source_bytes":nbytes,"source_integrity":"all 370 file MD5/length and missingness verified"},indent=2))
    print("Rebuilt TCGA matrix; metadata, source integrity and QC agree with original archive.",flush=True)

if __name__=="__main__":main()
