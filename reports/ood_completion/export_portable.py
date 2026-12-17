"""Convert known trusted local estimators into explicit numeric JSON, not a resaved pickle."""
from pathlib import Path
import ast,json,hashlib,time,sys,resource,warnings
import numpy as np,pandas as pd,joblib
from ood_portable import PortableOOD
from ood_policy_v2 import clean_text
P=Path(__file__).resolve().parent;ROOT=P.parent
src=ast.parse((P/'compare_ood.py').read_text()); keep=[]
for node in src.body:
 if isinstance(node,(ast.Import,ast.ImportFrom,ast.ClassDef,ast.FunctionDef)):keep.append(node)
 elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('SHA','allowed') for t in node.targets):keep.append(node)
ns={'__file__':str(P/'compare_ood.py')};exec(compile(ast.Module(body=keep,type_ignores=[]),'restricted_loader','exec'),ns)
assert ns['sha'](ROOT/'ood_detector.pkl')==ns['SHA']
with open(ROOT/'ood_detector.pkl','rb') as f:a=ns['Restricted'](f).load()
def features(v):
 p=v.get_params();assert p['analyzer'] in ['word','char'] and p['tokenizer'] is None and p['preprocessor'] is None and p['strip_accents'] is None and p['stop_words'] is None and p['use_idf'] and not p['binary'];return {'vocabulary':{k:int(i) for k,i in v.vocabulary_.items()},'idf':v.idf_.tolist(),'params':{k:p[k] for k in ['analyzer','ngram_range','token_pattern','lowercase','sublinear_tf','norm']}}
def export(name,vs,clf,thr,policy,vocab,source):
 assert list(clf.classes_)==[0,1];d=dict(format='speechsense-ood-logreg-v1',classes=[0,1],threshold=thr,policy=policy,rule_vocabulary=sorted(vocab),features=[features(v) for v in vs],coef=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),source_sha=source,production_eligible=False);p=P/name;p.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False));digest=ns['sha'](p);t=time.perf_counter();rt=PortableOOD.load(p,digest);return p,digest,rt,time.perf_counter()-t
b,bs,rt,load=export('ood_v2_portable_private.json',[a['vec_ood']],a['ood_clf'],a['threshold'],'candidate_v2',a['itos_set'],ns['SHA'])
# Verify on all 33,599 exact same rows and probabilities from prior run, not Test.
archive=ROOT/'merged_sentiment_dataset.csv.gz';manifest=ROOT/'speechsense_v2/results/split_manifest.csv';assert ns['sha'](archive)=='a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae' and ns['sha'](manifest)=='6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61'
v=pd.read_csv(P/'validation_predictions_numeric.csv');raw=pd.read_csv(archive,usecols=['text']).loc[v.row_id];texts=raw.text.map(clean_text).tolist();t=time.perf_counter();ps=[]
for i in range(0,len(texts),512):ps.extend(rt.predict_proba(texts[i:i+512])[:,1]);
ps=np.array(ps);elapsed=time.perf_counter()-t;err=float(np.max(np.abs(ps-v.p_ood.to_numpy())));assert err<1e-10 and np.array_equal(ps>.85,v.p_ood>.85)
# Compare actual decisions on prior authored regression cases, no retuning.
reg=pd.concat([pd.read_csv(P/'development_cases.csv'),pd.read_csv(P/'challenge_results.csv')]);ts=reg.text.map(clean_text).tolist();got=np.array([int(not t or rt.reason(t) is not None) for t in ts]);assert np.array_equal(got,reg.candidate.to_numpy())
# Load speed, single message latency, concurrency using exact same model. CountVectorizer fixed vocabulary init performed above.
from concurrent.futures import ThreadPoolExecutor
lat=[];sample=ts[:80];t=time.perf_counter()
for text in sample:
 s=time.perf_counter();rt.reason(text);lat.append((time.perf_counter()-s)*1000)
sequential=time.perf_counter()-t;t=time.perf_counter()
with ThreadPoolExecutor(max_workers=8) as pool:parallel=list(pool.map(rt.reason,sample))
concurrent=time.perf_counter()-t;assert parallel==[rt.reason(x) for x in sample]
assert PortableOOD.load(b,bs).reason('Мне нравится этот товар')==rt.reason('Мне нравится этот товар')
try:PortableOOD.load(b,'0'*64);raise AssertionError('checksum bypass')
except ValueError:pass
# Export exploratory combined LR model from exact frozen artifact; verify Validation (holdout lock not reopened).
e=P/'expanded';freeze=json.loads((e/'exploratory_freeze.json').read_text());mp=e/'exploratory_model_private.joblib';assert ns['sha'](mp)==freeze['artifact_sha'];m=joblib.load(mp);q,qs,rr,ql=export('ood_combined_lr_portable_private.json',[v for _,v in m.named_steps['vec'].transformer_list],m.named_steps['clf'],freeze['threshold'],'model_only',[],freeze['artifact_sha']);f=pd.read_csv(e/'research_dataset_private.csv',keep_default_na=False);f=f[f.split=='validation'];orig=m.predict_proba(f.clean)[:,1];new=rr.predict_proba(f.clean.tolist())[:,1];err2=float(np.max(np.abs(orig-new)));assert err2<1e-10 and np.array_equal(orig>.5,new>.5)
result={'baseline_portable':{'sha256':bs,'bytes':b.stat().st_size,'validation_rows':len(texts),'max_abs_probability_difference':err,'decisions_equal_on_validation':True,'regression_rows':len(reg),'regression_decisions_equal':True,'load_seconds':load,'batch_seconds':elapsed,'single_latency_ms':dict(zip(['p50','p95','p99'],map(float,np.percentile(lat,[50,95,99])))),'sequential_seconds_80':sequential,'parallel_seconds_80':concurrent,'checksum_negative_test':'PASS','restart_test':'PASS'},'combined_portable':{'sha256':qs,'bytes':q.stat().st_size,'validation_rows':len(f),'max_abs_probability_difference':err2,'decisions_equal':True},'runtime':'local Python 3.13 sklearn 1.8; target Docker not executed','peak_process_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'production_eligible':False};(P/'portable_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
