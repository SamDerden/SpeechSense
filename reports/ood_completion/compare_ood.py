"""Reproducible diagnostic evaluation, no training or Test access."""
from pathlib import Path
import argparse, hashlib, json, pickle, warnings, re, math, sys, collections
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer,TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from ood_policy_v2 import candidate_reason, clean_text
P=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--baseline",type=Path,default=P/"ood_detector_baseline.pkl")
parser.add_argument("--validation",action="store_true",help="Optional full V2 validation; never evaluates Test")
parser.add_argument("--data-dir",type=Path,default=P.parent)
args=parser.parse_args()
DATA=args.data_dir
SHA='76af3756f60038ccbac0f77ccaa68264293c195d9c5a40baf6df0b52ef727579'
allowed={('sklearn.feature_extraction.text','TfidfVectorizer'):TfidfVectorizer,('sklearn.feature_extraction.text','TfidfTransformer'):TfidfTransformer,('sklearn.linear_model._logistic','LogisticRegression'):LogisticRegression,('numpy','float64'):np.float64,('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,('numpy._core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,('numpy._core.multiarray','scalar'):np._core.multiarray.scalar}
class Restricted(pickle.Unpickler):
 def find_class(self,module,name):
  if (module,name) not in allowed: raise pickle.UnpicklingError(f'Blocked global: {module}.{name}')
  return allowed[module,name]
def sha(path):
 with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(args.baseline)==SHA
with warnings.catch_warnings(record=True) as caught:
 warnings.simplefilter('always')
 with (args.baseline).open('rb') as f: a=Restricted(f).load()
vec,clf=a['vec_ood'],a['ood_clf']; rules=a['rules']; vocabulary=frozenset(w.lower() for w in a['itos_set']); thr=float(a['threshold'])
assert list(clf.classes_)==[0,1] and thr==.85

def baseline_reason(text):
 raw=text.split(); tokens=re.findall(r'[a-zA-Zа-яёА-ЯЁ]+',text.lower())
 if len(raw)<rules['min_tokens']: return 'too_short'
 if len(tokens)<rules['min_tokens']: return 'too_few_word_tokens'
 if sum(map(len,tokens))/len(tokens)<rules['min_avg_token_len']: return 'too_short_tokens'
 if len(tokens)/len(raw)<rules['min_word_ratio']: return 'mostly_non_words'
 cyr=sum(any('\u0400'<=c<='\u04ff' for c in t) for t in tokens)/len(tokens)
 lat=sum(any('a'<=c<='z' for c in t) for t in tokens)/len(tokens)
 if lat>rules['max_latin_ratio'] and cyr<rules['max_cyr_min']: return 'mostly_latin'
 letters=[c for c in text if c.isalpha()]
 if letters and sum(c.isupper() for c in letters)/len(letters)>rules['max_caps_ratio']: return 'spam_caps'
 if text and sum(not c.isalnum() and not c.isspace() for c in text)/len(text)>rules['max_punct_ratio']: return 'spam_punctuation'
 if sum(t in vocabulary for t in tokens)/len(tokens)<rules['min_coverage']: return 'low_vocab_coverage'
 return None

def evaluate(df):
 texts=df.text.map(clean_text).tolist(); probs=clf.predict_proba(vec.transform(texts)); assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
 p=probs[:,1]; old=[baseline_reason(t) or ('model' if s>thr else 'ok') if t else 'invalid_input' for t,s in zip(texts,p)]
 new=[candidate_reason(t,s,vocabulary,thr) or 'ok' if t else 'invalid_input' for t,s in zip(texts,p)]
 df=df.copy(); df['p_ood']=p; df['baseline_reason']=old; df['candidate_reason']=new
 df['baseline']=(df.baseline_reason!='ok').astype(int); df['model_only']=np.array([not t or s>thr for t,s in zip(texts,p)],int); df['candidate']=(df.candidate_reason!='ok').astype(int)
 return df

def metrics(df,label):
 y=df[label]; result={}
 for k in ['baseline','model_only','candidate']:
  pred=df[k]; cm=confusion_matrix(y,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel(); result[k]={'n':len(df),'cm':cm.tolist(),'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro',zero_division=0),'ood_precision':precision_score(y,pred,zero_division=0),'ood_recall':recall_score(y,pred,zero_division=0),'false_reject_rate':float(fp/max(1,fp+tn))}
 return result
old=pd.read_csv(P/'development_input.csv')[['group','text','label']].rename(columns={'label':'review_domain_label'})
old['product_label']=old.review_domain_label.where(~old.group.isin(['news','science','dialog_neutral','dialog_emotional']),0)
new=pd.DataFrame([(g,y,t) for g,(y,ts) in json.loads((P/'ood_challenge.json').read_text()).items() for t in ts],columns=['group','product_label','text'])
assert len(new)==100 and new.text.is_unique and not set(new.text)&set(old.text)
old=evaluate(old); new=evaluate(new)
old.to_csv(P/'development_cases.csv',index=False); new.to_csv(P/'challenge_results.csv',index=False)
res={'artifact_sha256':SHA,'runtime':{'python':sys.version.split()[0],'sklearn':sklearn.__version__,'numpy':np.__version__,'warnings':[str(w.message) for w in caught]},'threshold':thr,'development_review_domain':metrics(old,'review_domain_label'),'development_product':metrics(old,'product_label'),'challenge_product':metrics(new,'product_label'),'challenge_by_group':{g:{'n':len(d),**{k:int((d[k]==d.product_label).sum()) for k in ['baseline','model_only','candidate']}} for g,d in new.groupby('group',sort=False)}}
res['v2_validation']={'status':'NOT_RUN'}
(P/'comparison_reproduced.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
if args.validation:
 archive=DATA/'merged_sentiment_dataset.csv.gz'; manifest=DATA/'speechsense_v2/results/split_manifest.csv'
 assert sha(archive)=='a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae' and sha(manifest)=='6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61'
 v=pd.read_csv(manifest); v=v[v.split=='validation'].sort_values('row_id'); raw=pd.read_csv(archive,usecols=['text','sentiment','split','source_dataset']); raw=raw.loc[v.row_id].copy(); assert len(raw)==33599 and raw.sentiment.tolist()==v.sentiment.tolist(); raw['row_id']=raw.index
 import time
 start=time.perf_counter(); parts=[]; partsdir=P/'validation_parts';partsdir.mkdir(exist_ok=True)
 cfg={'archive_sha':sha(archive),'manifest_sha':sha(manifest),'baseline_sha':SHA,'policy_sha':sha(P/'ood_policy_v2.py'),'runner_sha':sha(Path(__file__)),'batch':512}
 cf=partsdir/'config.json'
 if cf.exists(): assert json.loads(cf.read_text())==cfg
 else: cf.write_text(json.dumps(cfg))
 for i in range(0,len(raw),512):
  part=partsdir/f'{i:06d}.csv'; chunk=raw.iloc[i:i+512]
  if part.exists() and part.with_suffix('.sha256').exists():
   assert sha(part)==part.with_suffix('.sha256').read_text(); d=pd.read_csv(part); assert d.row_id.tolist()==chunk.row_id.tolist()
  else:
   d=evaluate(chunk); d['length']=d.text.map(clean_text).str.len(); d=d.drop(columns=['text']); tmp=part.with_suffix('.tmp');d.to_csv(tmp,index=False);tmp.replace(part);part.with_suffix('.sha256').write_text(sha(part))
  parts.append(d); print('Validation',min(i+512,len(raw)),len(raw),flush=True)
 raw=pd.concat(parts,ignore_index=True); assert raw.row_id.tolist()==v.row_id.tolist()
 raw['length_bin']=pd.cut(raw.length,[-1,10,30,100,300,1000,10000]).astype(str)
 def rates(g): return {k:{'rejected':int(g[k].sum()),'rate':float(g[k].mean())} for k in ['baseline','model_only','candidate']}
 res['v2_validation']={'status':'COMPLETE','n':len(raw),'overall':rates(raw),'by_sentiment':{str(k):{'n':len(g),**rates(g)} for k,g in raw.groupby('sentiment')},'by_source':{str(k):{'n':len(g),**rates(g)} for k,g in raw.groupby('source_dataset')},'by_length':{str(k):{'n':len(g),**rates(g)} for k,g in raw.groupby('length_bin')},'reasons':{k:dict(collections.Counter(raw[k+'_reason'])) for k in ['baseline','candidate']},'quantiles':dict(zip(['p50','p90','p95','p99'],map(float,np.percentile(raw.p_ood,[50,90,95,99])))),'seconds_this_invocation':time.perf_counter()-start,'config':cfg}
 raw.to_csv(P/'validation_predictions_numeric.csv',index=False)
res['limitations']=['New challenge authored by same evaluator before execution, deliberately balanced; not independent natural OOD or audio test.','Product label convention accepts meaningful Russian news, science and dialogue; foreign speech, code, noise and promotional spam rejected. Emoji-only treated as invalid.','Blank after cleaning counts as reject for metrics; API status invalid_input, not OOD.','Original OOD model training IDs unavailable; V2 Validation may overlap original fit. No Test V2 evaluated.','No retraining, thresholds unchanged, candidate not deployed; full Railway image compatibility not proven.']
(P/'comparison_reproduced.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)); print(json.dumps({k:v for k,v in res.items() if k not in ['runtime','limitations']},ensure_ascii=False,indent=2)); print(new.loc[new.candidate!=new.product_label,['group','text','p_ood','candidate_reason']].to_string(index=False))
