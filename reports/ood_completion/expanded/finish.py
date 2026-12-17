import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,f1_score,precision_score,recall_score,roc_auc_score,average_precision_score,brier_score_loss,log_loss
P=Path(__file__).resolve().parent
r=json.loads((P/'model_progress.json').read_text()); f=pd.read_csv(P/'research_dataset_private.csv',keep_default_na=False);tr=f[f.split=='train'];v=f[f.split=='validation'];h=f[f.split=='holdout'];assert f.groupby('group_id').split.nunique().max()==1 and f.key.is_unique
word=TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=12000,sublinear_tf=True);char=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=1,max_features=12000,sublinear_tf=True);model=Pipeline([('vec',FeatureUnion([('word',word),('char',char)])),('clf',LogisticRegression(solver='liblinear',max_iter=200,random_state=42,class_weight='balanced'))]);model.fit(tr.clean,tr.label)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metrics(y,p,t):
 z=p>t;tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel();return dict(cm=[[int(tn),int(fp)],[int(fn),int(tp)]],n=len(y),macro_f1=float(f1_score(y,z,average='macro',zero_division=0)),accuracy=float(accuracy_score(y,z)),precision=float(precision_score(y,z,zero_division=0)),recall=float(recall_score(y,z,zero_division=0)),false_reject=float(fp/(tn+fp)),false_accept=float(fn/(fn+tp)),roc_auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])))
p=model.predict_proba(v.clean)[:,1];sweep=[dict(threshold=float(t),**metrics(v.label,p,t)) for t in np.round(np.arange(.05,1,.01),2)];pd.DataFrame(sweep).to_csv(P/'combined_thresholds.csv',index=False);chosen=max([x for x in sweep if x['false_reject']<=.005] or sweep,key=lambda x:(x['macro_f1'],-abs(x['threshold']-.5),x['threshold']));assert np.isclose(metrics(v.label,p,.5)['macro_f1'],r['combined_lr']['macro_f1'])
a=P/'exploratory_model_private.joblib';joblib.dump(model,a);freeze={'model':'combined_lr','selection_split':'validation','threshold':chosen['threshold'],'criterion':'among tied perfect validation variants, prefer interpretable logistic model; threshold: FRR <=.005, max macro-F1, closest to .5; exploratory only','artifact_sha':sha(a),'split_manifest_sha':sha(P/'research_split_manifest.csv'),'validation':chosen,'production_eligible':False};(P/'exploratory_freeze.json').write_text(json.dumps(freeze,indent=2));lock=P/'holdout_lock.json';assert not lock.exists();lock.write_text(json.dumps({'freeze_sha':sha(P/'exploratory_freeze.json'),'status':'STARTED'}));q=model.predict_proba(h.clean)[:,1];result=metrics(h.label,q,chosen['threshold']);(P/'synthetic_holdout_result.json').write_text(json.dumps(result,indent=2));lock.write_text(json.dumps({'freeze_sha':sha(P/'exploratory_freeze.json'),'status':'COMPLETE','result_sha':sha(P/'synthetic_holdout_result.json')}));print('FREEZE',freeze);print('HOLDOUT',result)
