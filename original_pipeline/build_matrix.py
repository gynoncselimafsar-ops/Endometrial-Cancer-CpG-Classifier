import pathlib,json,csv,numpy as np,pandas as pd
P=pathlib.Path(__file__).parent;C=P/'beta_cache'
rows=[r for r in csv.DictReader(open(P/'patient_intersection.csv')) if r['label_status']=='assigned']
treatment={x['patientId']:x['value'] for x in json.load(open(P/'cbio_patients.json')) if x['clinicalAttributeId']=='HISTORY_NEOADJUVANT_TRTYN'}
status=json.loads((P/'download_status.json').read_text());assert not status['failures']
anno=pd.read_csv(P/'HM450.hg38.manifest.gencode.v41.tsv.gz',sep='\t',usecols=['probeID','CpG_chrm','CpG_beg','genesUniq']).drop_duplicates('probeID').set_index('probeID')
mask=pd.read_csv(P/'HM450.hg38.mask.tsv.gz',sep='\t')
bad=set(mask.loc[mask.M_general.astype(str).str.lower().eq('true') | mask.maskUniq.fillna('').str.contains('SNPcommon_1pt'), 'Probe_ID'])
first=np.load(C/(rows[0]['file_ids'].split(';')[0]+'.npz'));probes=first['probes'];keep=np.array([s.startswith('cg') and s in anno.index and anno.loc[s,'CpG_chrm'] in ['chr'+str(i) for i in range(1,23)] and s not in bad for s in probes]);probes=probes[keep]
print('Static retained autosomal CpGs',len(probes),flush=True)
X=[];meta=[];qc=[]
for r in rows:
 opts=[]
 for fid in r['file_ids'].split(';'):
  d=np.load(C/(fid+'.npz'));assert np.array_equal(d['probes'],first['probes']);v=d['beta'][keep]
  assert np.all((v[np.isfinite(v)]>=0)&(v[np.isfinite(v)]<=1))
  opts.append((float(np.mean(~np.isfinite(v))),fid,v))
 miss,fid,v=min(opts,key=lambda a:(a[0],a[1]));qc.append({'patient_id':r['patient_id'],'chosen_file_id':fid,'missing_fraction':miss,'alternative_files':len(opts),'neoadjuvant':treatment.get(r['patient_id'],'Unknown'),'included':miss<=.10 and treatment.get(r['patient_id'])!='Yes'})
 if miss<=.10 and treatment.get(r['patient_id'])!='Yes':X.append(v);meta.append({'patient_id':r['patient_id'],'subtype':r['subtype'],'file_id':fid})
X=np.stack(X);np.save(P/'beta_matrix.npy',X);np.save(P/'probe_ids.npy',probes)
pd.DataFrame(meta).to_csv(P/'model_patients.csv',index=False);pd.DataFrame(qc).to_csv(P/'sample_qc.csv',index=False)
anno.loc[probes].to_csv(P/'probe_annotation.csv')
summary={'static_cpgs':len(probes),'retained_samples':len(X),'excluded_samples':len(rows)-len(X),'sample_missing_min':min(q['missing_fraction'] for q in qc),'sample_missing_max':max(q['missing_fraction'] for q in qc),'class_counts':pd.DataFrame(meta).subtype.value_counts().to_dict(),'static_mask':'M_general OR common SNP at 1% mask; autosomal cg probes only; annotation required','sample_missing_limit':.10}
(P/'qc_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
