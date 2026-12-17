"""CPU research only. Prior diagnostic cases are reused as development, never called independent Test."""
import collections, hashlib, json, os, re, sys, time, warnings
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.linear_model import LogisticRegression,SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix,accuracy_score,f1_score,precision_score,recall_score,roc_auc_score,average_precision_score,brier_score_loss,log_loss
from ood_policy_v2 import *
P=Path(__file__).resolve().parent; ROOT=P.parent; SEED=42

def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def stats(y,pred,p=None):
 y=np.asarray(y);pred=np.asarray(pred);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel();r=dict(n=len(y),cm=[[int(tn),int(fp)],[int(fn),int(tp)]],accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),ood_f1=float(f1_score(y,pred,zero_division=0)),false_reject=float(fp/max(tn+fp,1)),false_accept=float(fn/max(tp+fn,1)))
 if p is not None:
  p=np.asarray(p); bins=np.minimum((p*10).astype(int),9);curve=[dict(n=int((bins==i).sum()),mean_score=float(p[bins==i].mean()),observed=float(y[bins==i].mean())) for i in range(10) if (bins==i).any()];r.update(roc_auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])),ece=sum(a['n']*abs(a['mean_score']-a['observed']) for a in curve)/len(y),reliability=curve)
 return r
# Ablation: use frozen original probabilities; only remove explicitly identified predicates. No retuning.
# Full function equality is checked on every supplied development/challenge case.
def reason(text,p,vocab,thr=.85,skip=''):
 tokens=TOKEN.findall(text.lower());
 if not tokens:return 'no_words'
 if skip!='code' and CODE.search(text):return 'code_pattern'
 cyr=[t for t in tokens if CYR.search(t)];lat=[t for t in tokens if LAT.search(t)]
 if not cyr:return 'foreign_or_translit' if skip!='language' else None
 if skip!='language' and len(lat)/len(tokens)>.5 and len(cyr)/len(tokens)<.3:return 'foreign_or_translit'
 if skip!='length' and sum(map(len,tokens))/len(tokens)<2:return 'fragmented_letters'
 letters=[c for c in text if c.isalpha()];caps=sum(c.isupper() for c in letters)/max(1,len(letters));punct=sum(not c.isalnum() and not c.isspace() for c in text)/max(1,len(text));coverage=sum(t in vocab for t in cyr)/len(cyr)
 high=p>thr and skip!='probability'; cap=caps>.6 and skip!='caps'; punctuation=punct>.15 and skip!='punctuation'
 if skip!='spam' and CALL.search(text) and SPAM.search(text) and (cap or punctuation or high):return 'promotional_spam'
 if skip!='vocabulary' and coverage==0 and (len(cyr)<=2 or high or (punct>.25 and skip!='punctuation')):return 'unknown_fragment'
 if skip!='vocabulary' and coverage<.25 and high:return 'model_and_low_coverage'
 if len(tokens)/max(1,len(text.split()))<.3 and high:return 'model_and_nonwords'
 return None
# Load via exact existing restricted unpickler definitions; do not execute its evaluation main.
import ast
src=ast.parse((P/'compare_ood.py').read_text()); keep=[]
for node in src.body:
 if isinstance(node,(ast.Import,ast.ImportFrom,ast.ClassDef,ast.FunctionDef)):keep.append(node)
 elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('SHA','allowed') for t in node.targets):keep.append(node)
ns={'__file__':str(P/'compare_ood.py')};exec(compile(ast.Module(body=keep,type_ignores=[]),'restricted_loader','exec'),ns)
assert ns['sha'](ROOT/'ood_detector.pkl')==ns['SHA']
with open(ROOT/'ood_detector.pkl','rb') as f:a=ns['Restricted'](f).load()
vocab=frozenset(w.lower() for w in a['itos_set']); vec=a['vec_ood'];clf=a['ood_clf'];thr=a['threshold']
old=pd.read_csv(P/'development_cases.csv');ch=pd.read_csv(P/'challenge_results.csv'); d=pd.concat([old,ch],ignore_index=True);texts=d.text.map(clean_text).tolist();p=clf.predict_proba(vec.transform(texts))[:,1]; y=d.product_label.to_numpy();assert np.allclose(p,d.p_ood)
assert [reason(t,s,vocab) for t,s in zip(texts,p)]==[candidate_reason(t,s,vocab,thr) for t,s in zip(texts,p)]
abl={k:stats(y,d[k],p if k=='model_only' else None) for k in ['baseline','model_only','candidate']};abl['baseline_rules']=stats(y,[int(x not in ('ok','model')) for x in d.baseline_reason]);
for skip in ['length','caps','punctuation','vocabulary','language','code','spam','probability']:
 abl['without_'+skip]=stats(y,[int(not t or reason(t,s,vocab,skip=skip) is not None) for t,s in zip(texts,p)])
save(P/'ablation.json',abl)
# Dataset: source review groups wholly assigned to a single OOD research split; no sentiment V2 Validation/Test used for fitting.
# Authored synthetic families are distinct across splits, only 6 variants per family (not independent observations).
families={
 'dialog_id':(0,['Мне обидно что разговор так закончился','Я горжусь твоими успехами сегодня','Не переживай мы вместе справимся','Давай перенесём встречу на другой день','Я так устал после этой поездки','Ты меня очень удивил своим ответом']),
 'short_id':(0,['Чудесно','Мерзко','Согласна','Понятно','Неприятно','Восхитительно']),
 'technical_id':(0,['Мне нравится как работает новый интерфейс Python','Сборка приложения прошла без ошибок','Обновление драйвера вызвало неприятную проблему','Пожалуйста проверь запрос SELECT перед релизом','Настройка Docker оказалась удобной','Результаты расчёта подтвердили гипотезу']),
 'news_id':(0,['В лаборатории завершили серию измерений','Завтра ожидается открытие новой станции','В университете состоялась научная конференция','Комиссия рассмотрела предложение по бюджету','На побережье прогнозируют усиление ветра','Экспедиция исследовала состав горных пород']),
 'mixed_id':(0,['Обожаю новый дизайн iPhone','Этот update меня разочаровал','Спасибо за feedback и поддержку','Не устраивает качество WiFi сегодня','Очень рада покупке MacBook','Мне нравится новая версия Android']),
 'foreign_ood':(1,['I am writing to confirm the appointment','Please send the updated file by Friday','The museum is closed on Mondays','Wir treffen uns morgen am Bahnhof','Je voudrais réserver une table pour ce soir','Me gusta caminar por el parque']),
 'noise_ood':(1,['щщщ эээ фвфв ыыы','1234 999 098 777','@@@ ### %%% &&&','аб вг дж зш щч','qaz wsx edc rfv','фыфы шшш ъъъ жжж']),
 'code_ood':(1,['def area(x): return x*x','SELECT city FROM address WHERE id=2','import math as m; m.sqrt(9)','for item in items: print(item)','git log --oneline','console.log("debug")']),
 'spam_ood':(1,['КУПИ ПРЯМО СЕЙЧАС СКИДКА 80%','ПОДПИШИСЬ И ПОЛУЧИ БОНУС!!!','ЗАРАБОТАЙ МИЛЛИОН БЕЗ ВЛОЖЕНИЙ','Регистрируйся и забирай бесплатный приз','Выиграй деньги сегодня переходи по ссылке','Акция до полуночи покупай скорее']),
 'machine_ood':(1,['101010 00011 11100','<html><body></body></html>','0xdeadbeef 0xcafe 0xff','//// \\\\ ~~~~ ^^^^','error_code_00042 null null NaN','a1b2c3 d4e5f6 g7h8i9'])}
rng=np.random.default_rng(SEED);rows=[]
for cat,(label,ss) in families.items():
 order=rng.permutation(len(ss)); splits={int(i):('train' if j<3 else 'validation' if j<5 else 'holdout') for j,i in enumerate(order)}
 for i,t in enumerate(ss):
  # Variants grouped, intentionally not counted as independent families.
  for j,tt in enumerate([t,t+'!',t+'...',t.lower(),t.upper(),t.replace(' ','  ')]): rows.append(dict(row_id=f'syn:{cat}:{i}:{j}',source='authored',category=cat,label=label,split=splits[i],group_id=f'syn:{cat}:{i}',synthetic=True,asr_corruption=False,text=tt))
archive=ROOT/'merged_sentiment_dataset.csv.gz';manifest=ROOT/'speechsense_v2/results/split_manifest.csv';assert digest(archive)=='a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae' and digest(manifest)=='6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61'
m=pd.read_csv(manifest);m=m[m.split=='train']; raw=pd.read_csv(archive,usecols=['text','sentiment','source_dataset']).loc[m.row_id].copy();raw['row_id']=raw.index;raw=raw.merge(m[['row_id','group_id','sentiment']],on=['row_id','sentiment'],validate='one_to_one');
# At most one review per group; stratify by sentiment with deterministic shuffling.
raw=raw.sample(frac=1,random_state=SEED).drop_duplicates('group_id');
for label,sub in raw.groupby('sentiment'):
 for j,r in enumerate(sub.head(240).itertuples()):rows.append(dict(row_id=f'review:{r.row_id}',source=r.source_dataset,category=f'review_{label}',label=0,split='train' if j<140 else 'validation' if j<200 else 'holdout',group_id=f'review:{r.group_id}',synthetic=False,asr_corruption=False,text=r.text))
f=pd.DataFrame(rows);f['clean']=f.text.map(clean_text);f['key']=f.clean.str.casefold().str.replace(r'[^\w\s]','',regex=True).str.replace(r'\s+',' ',regex=True).str.strip().str.replace('ё','е');f=f[f.key!=''];conf=f.groupby('key').label.transform('nunique')>1;f=f[~conf];cross=f.groupby('key').split.transform('nunique')>1;f=f[~cross].drop_duplicates('key').copy();assert f.groupby('group_id').split.nunique().max()==1 and f.key.is_unique
# keep texts private; artifact public only numeric IDs and metadata (synthetic text separately shareable).
f.to_csv(P/'research_dataset_private.csv',index=False);f.drop(columns=['text','clean','key']).to_csv(P/'research_split_manifest.csv',index=False)
tr=f[f.split=='train'];val=f[f.split=='validation'];hold=f[f.split=='holdout'];assert all(len(set(g.label))==2 for g in [tr,val,hold]);counts=f.groupby(['split','synthetic','label']).size().reset_index(name='n').to_dict('records');
word=lambda:TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=30000,sublinear_tf=True)
char=lambda:TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=1,max_features=30000,sublinear_tf=True)
both=lambda:FeatureUnion([('word',word()),('char',char())])
lr=lambda:LogisticRegression(max_iter=1000,random_state=SEED,class_weight='balanced')
cv=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(tr.clean,tr.label,tr.group_id));
models={'word_lr':Pipeline([('vec',word()),('clf',lr())]),'char_lr':Pipeline([('vec',char()),('clf',lr())]),'combined_lr':Pipeline([('vec',both()),('clf',lr())]),'calibrated_svm':CalibratedClassifierCV(Pipeline([('vec',both()),('clf',LinearSVC(class_weight='balanced',random_state=SEED))]),method='sigmoid',cv=cv),'complement_nb':Pipeline([('vec',word()),('clf',ComplementNB())]),'sgd':Pipeline([('vec',both()),('clf',SGDClassifier(loss='log_loss',class_weight='balanced',random_state=SEED))]),'svd_embedding_lr':Pipeline([('vec',word()),('svd',TruncatedSVD(n_components=32,random_state=SEED)),('clf',lr())]),'calibrated_lr_isotonic':CalibratedClassifierCV(Pipeline([('vec',both()),('clf',lr())]),method='isotonic',cv=cv)}
results={};probs={};preds={};start=time.perf_counter()
for name,mod in models.items():
 t=time.perf_counter();mod.fit(tr.clean,tr.label);fit=time.perf_counter()-t;t=time.perf_counter();q=mod.predict_proba(val.clean)[:,1];runtime=time.perf_counter()-t;pred=(q>.5).astype(int);results[name]=stats(val.label,pred,q);results[name].update(fit_seconds=fit,inference_seconds=runtime);probs[name]=q;preds[name]=pred;print(name,results[name]['macro_f1'],flush=True)
q=clf.predict_proba(vec.transform(val.clean))[:,1];probs['baseline_logreg']=q;preds['baseline_logreg']=(q>.85).astype(int);results['baseline_logreg']=stats(val.label,preds['baseline_logreg'],q)
# Frozen candidate has hard decision, not a calibrated probability. Use underlying logreg scores only for ROC/AP, separately.
ns['rules']=a['rules'];ns['vocabulary']=vocab
preds['baseline_cascade']=np.array([int(not t or ns['baseline_reason'](t) is not None or z>.85) for t,z in zip(val.clean,q)]);preds['candidate_v2']=np.array([int(not t or candidate_reason(t,z,vocab,.85) is not None) for t,z in zip(val.clean,q)]);
for k in ['baseline_cascade','candidate_v2']:results[k]=stats(val.label,preds[k])
# Predefined threshold selection: prioritize FRR <= .005, then highest macro-F1, then higher threshold; never use holdout.
sweeps=[]; tuned={}
for name,pr in probs.items():
 sweep=[{'threshold':float(t),**stats(val.label,(pr>t).astype(int))} for t in np.round(np.r_[np.arange(.05,.99,.01),.99],2)];sweeps.extend({'model':name,**x} for x in sweep);eligible=[x for x in sweep if x['false_reject']<=.005];chosen=max(eligible or sweep,key=lambda x:(x['macro_f1'],x['threshold']));tuned[name]=chosen
pd.DataFrame(sweeps).drop(columns=['cm']).to_csv(P/'threshold_sweep.csv',index=False);save(P/'validation_model_comparison.json',{'counts':counts,'split_manifest_sha':digest(P/'research_split_manifest.csv'),'default_metrics':results,'threshold_selection':tuned,'rule_ablation_on_seen_diagnostic':abl,'limitations':['synthetic group holdout is not natural OOD or real audio','historical model fit IDs unknown','review examples sourced only from sentiment V2 Train','SVD is learned low-dimensional text representation, not pretrained embedding','no transformer trained']})
# Do not choose final production winner on synthetic data. Freeze exploratory ranking before any holdout predictions.
rank=sorted(tuned,key=lambda k:(tuned[k]['false_reject']<=.005,tuned[k]['macro_f1'],k),reverse=True); winner=rank[0];freeze={'exploratory_winner':winner,'threshold':tuned[winner]['threshold'],'selection_split':'validation','manifest_sha':digest(P/'research_split_manifest.csv'),'criterion':'FRR<=.005 then macro-F1, deterministic tie break','production_eligible':False};save(P/'exploratory_freeze.json',freeze)
# Keep holdout sealed: no natural independent test and no production selection.
# Synthetic ASR perturbations on old known diagnostics, not on held-out data.
corrupted=[]
for t,label in zip(texts,y):
 if label==0 and t:
  tok=t.split(); variants={'no_punctuation':re.sub(r'[^\w\s]','',t),'repetition':t+' '+tok[-1],'filler':'ну '+t,'omission':' '.join(tok[:-1]) if len(tok)>2 else t,'typo':t.replace('о','а',1)}
  for k,s in variants.items():corrupted.append((k,s))
asr=pd.DataFrame(corrupted,columns=['corruption','text']);pp=clf.predict_proba(vec.transform(asr.text.map(clean_text)))[:,1];asr['reject']=[int(candidate_reason(clean_text(t),z,vocab,.85) is not None) for t,z in zip(asr.text,pp)];save(P/'synthetic_asr.json',{k:{'n':len(g),'rejected':int(g.reject.sum()),'rate':float(g.reject.mean())} for k,g in asr.groupby('corruption')})
print('COUNTS',counts,'WINNER',freeze,'SECONDS',time.perf_counter()-start)
