"""Private offline experiment; inputs remain local, outputs aggregate and model private.
Train/validation from development only; write immutable freeze before opening OOD test."""
import argparse,hashlib,json,re,time,unicodedata
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion,Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,accuracy_score,precision_score,recall_score,roc_auc_score,average_precision_score
from src.ood_portable import PortableOOD
from src.ood_policy_v2 import candidate_reason,clean_text
def h(s):return hashlib.sha256(str(s).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s):return re.sub(r'[^\w]+','',unicodedata.normalize('NFKC',str(s)).casefold().replace('ё','е'))
def metrics(y,d,p=None):
    y=np.asarray(y,dtype=int);d=np.asarray(d,dtype=int);n0=int((y==0).sum());n1=int((y==1).sum())
    r=dict(n=len(y),id_n=n0,ood_n=n1,fp=int(((y==0)&(d==1)).sum()),fn=int(((y==1)&(d==0)).sum()),
        accuracy=float(accuracy_score(y,d)),macro_f1=float(f1_score(y,d,average='macro',zero_division=0)),precision=float(precision_score(y,d,zero_division=0)),recall=float(recall_score(y,d,zero_division=0)))
    r.update(frr=r['fp']/max(1,n0),far=r['fn']/max(1,n1))
    if p is not None and n0*n1:r.update(roc_auc=float(roc_auc_score(y,p)),pr_auc=float(average_precision_score(y,p)))
    return r
def stats(df,d,p):
    d=np.asarray(d);p=np.asarray(p);r=metrics(df.label,d,p)
    r['category']={str(c):metrics(df.label[m],d[m],p[m]) for c in sorted(df.category.unique()) if (m:=df.category==c).any()}
    m=(df.label==0)&(df.clean.str.len()<=30);r['short']={'n':int(m.sum()),'rejected':int(d[m].sum()),'pass_rate':float(1-d[m].mean()) if m.any() else None}
    if 'sentiment' in df:
        r['sentiment']={str(int(c)):{'n':int(m.sum()),'rejected':int(d[m].sum()),'frr':float(d[m].mean())} for c in sorted(df.sentiment.dropna().unique()) if (m:=df.sentiment==c).any()}
    return r
def predict(model,df):
    ts=df.clean.tolist();p=np.concatenate([model.predict_proba(ts[i:i+512])[:,1] for i in range(0,len(ts),512)])
    return p,np.array([int(not t or candidate_reason(t,float(s),model.vocabulary,model.threshold) is not None) for t,s in zip(ts,p)]) if model.policy=='candidate_v2' else (p>model.threshold).astype(int)
def vector(v):
    p=v.get_params();return dict(vocabulary={k:int(i) for k,i in v.vocabulary_.items()},idf=v.idf_.tolist(),params={k:p[k] for k in ['analyzer','ngram_range','token_pattern','lowercase','sublinear_tf','norm']})
def export(model,p,threshold):
    clf=model.named_steps['clf'];assert list(clf.classes_)==[0,1]
    d=dict(format='speechsense-ood-logreg-v1',classes=[0,1],threshold=float(threshold),policy='model_only',rule_vocabulary=[],features=[vector(v) for _,v in model.named_steps['vec'].transformer_list],coef=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),production_eligible=False)
    p.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False));return sha(p)
def prep(df):
    df=df.copy();df['clean']=df.text.map(clean_text);df['key']=df.clean.map(norm);return df[(df.key!='')&df.clean.ne('')].drop_duplicates('key')
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def main():
    a=argparse.ArgumentParser()
    for x in ('public','prior','sentiment','manifest','v2','combined','out'):a.add_argument('--'+x,type=Path,required=True)
    a=a.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert not (a.out/'freeze.json').exists(),'new cycle required; do not reopen test'
    # Parse development only (test rows are not loaded into a data frame before freeze).
    development=[]
    for l in a.public.open():
        r=json.loads(l)
        if r['split']=='development':development.append(r)
    dev=prep(pd.DataFrame(development));prior=prep(pd.read_csv(a.prior,keep_default_na=False));dev=dev[~dev.key.isin(prior.key)]
    dev['phase']=dev.group_id.map(lambda g:'valid' if int(h('dev-v1:'+g)[:8],16)%4==0 else 'train')
    # Prior holdout remains closed; historical synthetic training supports noise/spam,
    # never used as independent natural OOD evaluation.
    old=prior[prior.split=='train'].copy()
    old['phase']='train'
    m=pd.read_csv(a.manifest);m=m[m.split=='train'].copy()
    raw=pd.read_csv(a.sentiment,usecols=['text','sentiment','source_dataset']).loc[m.row_id].copy()
    raw['group_id']=m.group_id.to_numpy();raw['row_id']=m.row_id.to_numpy();raw['source']='sentiment-train-v2';raw['category']='review';raw['label']=0
    raw=prep(raw);raw=raw[~raw.key.isin(set(prior.key)|set(dev.key))]
    raw['phase']=raw.group_id.map(lambda g:'valid' if int(h('reviews-v1:'+str(g))[:8],16)%5==0 else 'train')
    raw['short']=raw.clean.str.len()<=30
    sampled=[]
    for (phase,sent,short),g in raw.groupby(['phase','sentiment','short']):
        sampled.append(g.sample(min(len(g),600 if phase=='train' else 400),random_state=20261217))
    reviews=pd.concat(sampled)
    t=pd.concat([old,dev[dev.phase=='train'],reviews[reviews.phase=='train']],ignore_index=True).drop_duplicates('key')
    v=pd.concat([dev[dev.phase=='valid'],reviews[reviews.phase=='valid']],ignore_index=True).drop_duplicates('key')
    assert set(t.key).isdisjoint(v.key)
    assert set(t.group_id.astype(str)).isdisjoint(v.group_id.astype(str))
    # Criterion established before Test: gate product metrics, then minimum worst class FRR,
    # then macro-F1. If impossible, rank by product-weighted error and keep nonproduction.
    def rank(r):
        worst=max((z['frr'] for z in r['sentiment'].values()),default=1)
        short=1-r['short']['pass_rate']
        passed=r['frr']<=.005 and short<=.01+1e-12 and r['macro_f1']>=.95 and r['precision']>=.95 and r['recall']>=.95 and worst<=.005
        return (int(passed), -(5*r['frr']+3*short+2*worst+r['far']),r['macro_f1'])
    results=[];candidates={}
    for name,pth in [('prior_v2',a.v2),('prior_combined',a.combined)]:
        model=PortableOOD.load(pth,sha(pth));p,d=predict(model,v);r=stats(v,d,p);results.append(dict(name=name,threshold=model.threshold,**r));candidates[name]=(None,pth)
    for name,channels in [('word',[('word',(1,2),45000)]),('char',[('char',(2,5),70000)]),('combined',[('word',(1,2),45000),('char',(2,5),70000)])]:
      for C in (2.,8.,32.):
        vectors=FeatureUnion([(f'{an}',TfidfVectorizer(analyzer=an,ngram_range=ng,max_features=n,min_df=1,sublinear_tf=True,token_pattern=r'(?u)\b\w\w+\b')) for an,ng,n in channels])
        model=Pipeline([('vec',vectors),('clf',LogisticRegression(C=C,max_iter=500,random_state=20261217,class_weight='balanced',solver='liblinear'))])
        name2=f'{name}_C{C:g}';start=time.monotonic();model.fit(t.clean,t.label);p=model.predict_proba(v.clean)[:,1]
        best=None
        for threshold in np.r_[np.arange(.05,.96,.025),.975,.99]:
            d=(p>threshold).astype(int);r=stats(v,d,p)
            if best is None or rank(r)>rank(best):best=dict(name=name2,threshold=float(threshold),**r)
        best['training_seconds']=time.monotonic()-start;results.append(best);candidates[name2]=(model,None);print(name2,best['threshold'],best['frr'],best['recall'],best['short'],flush=True)
    winner=max(results,key=rank);model,old_path=candidates[winner['name']];artifact=a.out/'candidate_private.json'
    if model is not None:digest=export(model,artifact,winner['threshold'])
    else:artifact.write_bytes(old_path.read_bytes());digest=sha(artifact)
    config={'criterion':'max feasible (FRR <= .005, short >= .99, macro-F1/precision/recall >= .95, each sentiment FRR <= .005); otherwise minimize 5*FRR+3*short_error+2*worst_sentiment_FRR+FAR; tie macro-F1','validation':winner,'selected':winner['name'],'artifact_sha256':digest,'production_eligible':False,'public_source_sha256':sha(a.public),'train_n':len(t),'validation_n':len(v),'train_group_sha':h('|'.join(sorted(set(t.group_id.astype(str))))),'validation_group_sha':h('|'.join(sorted(set(v.group_id.astype(str))))),'prior_source_sha256':sha(a.prior),'sentiment_manifest_sha256':sha(a.manifest),'sentiment_data_sha256':sha(a.sentiment),'seed':20261217}
    dump(a.out/'development_results.json',results);dump(a.out/'freeze.json',config)
    print('FROZEN',winner['name'],digest,flush=True)
    # One single evaluation after freeze. Exclude exact normalized matches to ANY prior
    # research rows or current development, independent source groups only.
    test=prep(pd.DataFrame([r for l in a.public.open() if (r:=json.loads(l))['split']=='test']))
    before=len(test);test=test[~test.key.isin(set(prior.key)|set(t.key)|set(v.key))]
    assert set(test.group_id).isdisjoint(dev.group_id)
    rt=PortableOOD.load(artifact,digest);p,d=predict(rt,test)
    r=stats(test,d,p);r.update(removed_overlap=before-len(test),test_id_sha256=h('|'.join(sorted(test.row_id))),artifact_sha256=digest,freeze_sha256=sha(a.out/'freeze.json'),note='natural external text, code and human-localized voice commands; not spontaneous Telegram; lacks independent natural spam/noise and real ASR')
    dump(a.out/'test_result.json',r)
    # Fixed post-freeze quality diagnostics on all sentiment Validation V2; not OOD Test.
    m=pd.read_csv(a.manifest);m=m[m.split=='validation'];raw=pd.read_csv(a.sentiment,usecols=['text','sentiment','source_dataset']).loc[m.row_id].copy();raw['label']=0;raw['category']=raw.source_dataset;raw['clean']=raw.text.map(clean_text)
    p,d=predict(rt,raw);dump(a.out/'sentiment_validation_diagnostic.json',stats(raw,d,p))
    print('TEST',json.dumps(r,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
