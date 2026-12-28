import pathlib,json,urllib.request,hashlib,concurrent.futures,time,io,zipfile
import numpy as np,pandas as pd
P=pathlib.Path(__file__).parent;C=P/'cptac_cache';C.mkdir(exist_ok=True);probes=np.load(P/'probe_ids.npy');ids=sorted(pd.read_csv(P/'cptac_eligible.csv').file_id.unique())
def fetch(fid):
 dest=C/(fid+'.npz')
 if dest.exists():
  try:
   with zipfile.ZipFile(dest) as z:assert z.testzip() is None
   return fid,'cached'
  except Exception:pass
 for at in range(3):
  try:
   with urllib.request.urlopen('https://api.gdc.cancer.gov/data/'+fid,timeout=90) as r:b=r.read();expected=r.headers.get('Content-MD5');size=r.headers.get('Content-Length')
   md5=hashlib.md5(b).hexdigest();assert not expected or md5==expected;assert not size or len(b)==int(size)
   d=pd.read_csv(io.BytesIO(b),sep='\t',header=None,names=['probe','beta'],na_values=['NA']);assert d.probe.is_unique
   vec=d.set_index('probe').beta.reindex(probes).to_numpy(dtype=np.float32);buf=io.BytesIO();np.savez_compressed(buf,beta=vec);payload=buf.getvalue()
   with zipfile.ZipFile(io.BytesIO(payload)) as z:assert z.testzip() is None
   tmp=dest.with_suffix('.tmp');tmp.write_bytes(payload);tmp.replace(dest)
   (C/(fid+'.json')).write_text(json.dumps({'file_id':fid,'bytes':len(b),'md5':md5,'original_probe_count':len(d),'common_probe_missing_fraction':float(np.mean(~np.isfinite(vec))),'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}));return fid,'ok'
  except Exception as e:
   if at==2:return fid,repr(e)
start=time.time();fail=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
 for n,(fid,state) in enumerate(ex.map(fetch,ids),1):
  if state not in ['ok','cached']:fail.append([fid,state])
  if n%10==0 or n==len(ids):print('CPTAC',n,'/',len(ids),'failures',len(fail),'elapsed',round(time.time()-start),flush=True)
(P/'cptac_download_status.json').write_text(json.dumps({'files':len(ids),'failures':fail},indent=2))
