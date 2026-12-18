"""Read-only OOD scope research for SpeechSense, not a release loader.

Run from the repo root via python -m reports.ood_completion.scope.run_scope_cycle.
Do not publish private model archives or corpus rows.
"""
import json,zipfile,hashlib,unicodedata,re,io,os,gzip,math
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score,precision_score,recall_score
import argparse
from src.ood_portable import PortableOOD,_strict_object,_reject_constant
from src.ood_policy_v2 import clean_text
pa=argparse.ArgumentParser(description="Research only: never load or evaluate the OOD/sentiment Test.")
for key in ('candidate-zip','prior-zip','split-manifest','sentiment-gzip'):
 pa.add_argument('--'+key,type=Path,required=True)
args=pa.parse_args()
pp={'clean_text':clean_text}
sha=lambda x:hashlib.sha256(x).hexdigest()
h=lambda s:sha(str(s).encode())
norm=lambda s:re.sub(r'[^\w]+','',unicodedata.normalize('NFKC',str(s)).casefold().replace('ё','е'))
def prep(df):
 df=df.copy();df['clean']=df.text.map(pp['clean_text']);df['key']=df.clean.map(norm)
 return df[(df.key!='')&df.clean.ne('')].drop_duplicates('key')
mfp=args.split_manifest; mb=mfp.read_bytes();assert sha(mb)=='6b77c12be084d73049717be709bfd10f60c002f55945a46cce53842a9ac74f61'
m=pd.read_csv(io.BytesIO(mb),usecols=['split','row_id','group_id']); m=m[m.split.isin(['train','validation'])]
ids=m.row_id.to_list(); wanted=set(ids)
dataset=args.sentiment_gzip
with dataset.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae'
frame=pd.read_csv(dataset,usecols=['text','sentiment','source_dataset'],skiprows=lambda row: row!=0 and (row-1) not in wanted)
assert len(frame)==len(ids); frame.index=ids
p=args.candidate_zip
assert sha(p.read_bytes())=='9ff6923aaff081d7cc649e44806c4de382230c371b857f2ad7d196f0d5964dc6'
with zipfile.ZipFile(p) as z:
 raw=z.read('experiment/candidate_private.json'); assert sha(raw)=='cba4fdb07f7402fcc2d57c1b1bf9e8d82b7dc110ea192a914d451888cc4dd3cf'
 model=PortableOOD(json.loads(raw,object_pairs_hook=_strict_object,parse_constant=_reject_constant))
 fr=json.loads(z.read('experiment/freeze.json')); dref=json.loads(z.read('experiment/sentiment_validation_diagnostic.json'))
 with np.load(io.BytesIO(z.read('experiment/validation_reference_numeric.npz')),allow_pickle=False) as x: svp=x['p']; svd=x['d']
 dev=[]
 with z.open('public/external_sample.jsonl') as f:
  for line in f:
   if not re.search(rb'"split"\s*:\s*"development"',line):continue
   r=json.loads(line); assert r['split']=='development'; dev.append(r)
priorp=args.prior_zip
with zipfile.ZipFile(priorp) as z:
 pm=[n for n in z.namelist() if n.endswith('/research_dataset_private.csv') and sha(z.read(n))==fr['prior_source_sha256']]
 assert len(pm)==1, pm
 prior=prep(pd.read_csv(io.BytesIO(z.read(pm[0])),keep_default_na=False)); print('PRIOR_SOURCE_EXACT',pm[0],flush=True)
dev=prep(pd.DataFrame(dev));dev=dev[~dev.key.isin(prior.key)]
dev['phase']=dev.group_id.map(lambda g:'valid' if int(h('dev-v1:'+g)[:8],16)%4==0 else 'train')
mt=m[m.split=='train']; r=frame.loc[mt.row_id].copy()
r['group_id']=mt.group_id.to_numpy();r['row_id']=mt.row_id.to_numpy();r['source']='sentiment-train-v2';r['category']='review';r['label']=0
r=prep(r);r=r[~r.key.isin(set(prior.key)|set(dev.key))]
r['phase']=r.group_id.map(lambda g:'valid' if int(h('reviews-v1:'+str(g))[:8],16)%5==0 else 'train')
r['short']=r.clean.str.len()<=30
reviews=pd.concat([g.sample(min(len(g),600 if phase=='train' else 400),random_state=20261217) for (phase,sent,short),g in r.groupby(['phase','sentiment','short'])])
v=pd.concat([dev[dev.phase=='valid'],reviews[reviews.phase=='valid']],ignore_index=True).drop_duplicates('key')
assert len(v)==fr['validation_n'] and h('|'.join(sorted(set(v.group_id.astype(str)))))==fr['validation_group_sha']
vtx=v.clean.tolist(); dp=np.concatenate([model.predict_proba(vtx[i:i+512])[:,1] for i in range(0,len(vtx),512)]); dy=v.label.to_numpy()==1; ds=(v.clean.str.len()<=30).to_numpy(); base=model.threshold; dd=dp>base
assert int((dd&~dy).sum())==fr['validation']['fp'] and int((~dd&dy).sum())==fr['validation']['fn']
sv=frame.loc[m[m.split=='validation'].row_id].copy(); sv['clean']=sv.text.map(pp['clean_text']); ss=(sv.clean.str.len()<=30).to_numpy(); sy=sv.sentiment.to_numpy()
assert len(sv)==33599 and int(ss.sum())==252 and int((svd[ss]).sum())==5 and int(svd.sum())==36
assert np.array_equal(svd,(svp>base).astype(int))
svps=model.predict_proba(sv.clean.to_numpy()[ss].tolist())[:,1]
assert np.max(np.abs(svps-svp[ss]))<1e-12


# No access to either external OOD Test or sentiment Test. Compare on hashed group split of frozen external Development validation.
# The independently authored challenge is model-blind at specification; output is not natural acceptance.
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
import time,resource
started=time.monotonic()
synt_train_id=[
('retail_train','сумка удобная, кошелёк помещается'),('retail_train','шнур норм, заряжает быстро'),('retail_train','ботинки приехали в коробке'),('retail_train','пылесос слабоват, но ковёр тянет'),('retail_train','ткань колется'),('retail_train','лампа пришла целая'),('retail_train','автокресло без крепления'),('retail_train','подарочный набор неплох'),
('catering_train','пиццу доставили тёплой'),('catering_train','в кафе мало столиков'),('catering_train','официант помог разобраться'),('catering_train','чай приторный'),('catering_train','порция маленькая'),('catering_train','ресторан тихий и чистый'),('catering_train','ожидали суп четверть часа'),('catering_train','салат был свежим')
]
synt_train_ood=[
('logistics_train','давай согласуем созвон на завтра'),('logistics_train','перенеси планёрку на утро'),('logistics_train','поставь совещание после обеда'),('logistics_train','запланируй встречу на среду'),('logistics_train','уточни кто придёт на звонок'),('logistics_train','внеси отчёт в календарь'),('logistics_train','мы с тобой созваниваемся завтра утром'),('logistics_train','перешли всем приглашение к пятнице'),
('home_train','выброси старые газеты'),('home_train','покорми кота до обеда'),('home_train','не забудь закрыть окно'),('home_train','поставь стирку на ночь'),
('math_train','реши уравнение с двумя неизвестными'),('math_train','вычисли интеграл методом подстановки'),('math_train','докажи теорему про медиану'),('math_train','вычислить среднее арифметическое'),
('question_train','куда улетают журавли зимой'),('question_train','какая сегодня погода за окном'),('question_train','подскажи, где север'),('question_train','объясни строение атома'),
]
# Fresh authored QA groups are disjoint from authored training topic groups and held out from threshold selection.
challenge=[
('hotel_id','Отель чистый',0,'short'),('hotel_id','В номере две кровати',0,'neutral'),('hotel_id','В гостинице слышно улицу и сервис подвёл',0,'conversational'),('hotel_id','ну эта гостиница душ норм но ресепшен спал',0,'asr'),
('repair_id','Ремонт затянулся',0,'short'),('repair_id','Мастер заменил кабель',0,'neutral'),('repair_id','Мне вчера мастер всё-таки починил дверь, спасибо ребятам',0,'conversational'),('repair_id','да вобщем мотор починили шум пропал',0,'asr'),
('library_id','Книгу выдали',0,'short'),('library_id','Библиотека открывается в восемь',0,'neutral'),('library_id','В библиотеке тихая переговорка, мне понравилось',0,'conversational'),('library_id','читалка удобная ток обложка потерта',0,'slang'),
('transport_id','Метро чистое',0,'short'),('transport_id','Поезд прибыл на второй путь',0,'neutral'),('transport_id','Мне водитель помог спустить чемодан, хорошие впечатления',0,'conversational'),('transport_id','маршрутка врод норм но ехали стоя',0,'asr'),
('calendar_eval','Встречаемся завтра в половине седьмого',1,'conversational'),('calendar_eval','Брифинг перенесли на пятницу после обеда',1,'neutral'),('calendar_eval','Планёрка утром',1,'short'),('calendar_eval','ну мы встретимся сегодня после лекции да',1,'asr'),('calendar_eval','В понедельник соберёмся у входа к восьми',1,'conversational'),('calendar_eval','Обсуждение бюджета перенесено на десять утра',1,'neutral'),
('chores_eval','Полей цветы',1,'short'),('chores_eval','Убери велосипед в кладовку',1,'conversational'),('chores_eval','пожалуйста вымой пол на кухне',1,'asr'),('chores_eval','Проверь, включён ли утюг',1,'conversational'),
('math_eval','Найди производную логарифма',1,'short'),('math_eval','Сколько корней у многочлена третьей степени',1,'conversational'),('math_eval','5x + 2 = 17',1,'short'),
('code_eval','SELECT brand FROM items;',1,'short'),('code_eval','while n > 0: n -= 1',1,'short'),('code_eval','Напиши скрипт для сортировки массива на Python',1,'command'),
('noise_eval','щщщшттт ъъь дждж',1,'short'),('noise_eval','ыыууа ааа ммм эээ',1,'asr'),('noise_eval','?????? ===== ****',1,'short'),
('question_eval','Кто изобрёл телеграф?',1,'short'),('question_eval','В каком году открыли Антарктиду?',1,'conversational'),('question_eval','Расскажи анекдот про лису',1,'command'),
('bare_eval','Хорошо',2,'ambiguous'),('bare_eval','Нормально',2,'ambiguous'),('bare_eval','Спасибо',2,'ambiguous'),('bare_eval','Ужасно',2,'ambiguous'),
('bare_eval','Всё супер',2,'ambiguous'),('bare_eval','Ну такое',2,'ambiguous'),('bare_eval','Не знаю',2,'ambiguous'),('bare_eval','Привет',2,'ambiguous'),
]
assert set(z[0] for z in synt_train_id+synt_train_ood).isdisjoint(z[0] for z in challenge)
tr_keys=set(r.key)|(set(dev[dev.phase=='train'].key))|set(prior.key)|{norm(z[1]) for z in synt_train_id+synt_train_ood}
assert not ({norm(z[1]) for z in challenge}&tr_keys)
bare={'хорошо','нормально','спасибо','ужасно','всё супер','все супер','ну такое','не знаю','привет'}
def bn(s):
 return re.sub(r'[^а-яё ]','',s.casefold()).strip()
object_pat=re.compile(r'\b(?:товар\w*|доставк\w*|заказ\w*|магазин\w*|покупк\w*|сервис\w*|шнур\w*|отел\w*|номер\w*|гостиниц\w*|ремонт\w*|мастер\w*|библиотек\w*|поезд\w*|метро|маршрутк\w*|водител\w*|порци\w*|оборудован\w*|приложени\w*|наушник\w*|телефон\w*|кафе|ресторан\w*|вещ\w*|материал\w*|упаков\w*|цвет\w*|размер\w*|ткан\w*|кофт\w*|книг\w*|матрас\w*|качеств\w*)\b',re.I)
eval_pat=re.compile(r'\b(?:нрав\w*|люб\w*|удоб\w*|хорош\w*|плох\w*|порад\w*|разочаров\w*|довол\w*|отлич\w*|неплох\w*|тян\w*|слом\w*|затян\w*|почин\w*|приш\w*|приеха\w*|замен\w*|получ\w*|доставил\w*|выда\w*|прибыл\w*|качеств\w*|коробк\w*|слуш\w*|чист\w*|гряз\w*|шум\w*|цвет\w*|размер\w*|маловат\w*|работа\w*)\b',re.I)
meeting_pat=re.compile(r'\b(?:встреч\w*|созвон\w*|совещани\w*|брифинг\w*|план[её]рк\w*|колл\w*|календар\w*|приглашени\w*|собер[её]мся|обсуждени\w*)\b',re.I)
temporal_pat=re.compile(r'\b(?:сегодня|завтра|послезавтра|утром|вечером|утра|вечера|понедельник\w*|вторник\w*|сред[ауые]|четверг\w*|пятниц\w*|суббот\w*|воскресень\w*|полдень|час\w*|половин\w*|перенес\w*|после обеда|после лекции|к восьми)\b|\d+(?::\d+)?',re.I)
imper_pat=re.compile(r'^\s*(?:ну\s+|пожалуйста\s+|а\s+)*(?:согласуй|перенеси|поставь|запланируй|уточни|внеси|перешли|выброси|покорми|полей|убери|вымой|проверь|реши|вычисли|вычислить|докажи|найди|напиши|подскажи|объясни|расскажи|не забудь)\b',re.I)
house_pat=re.compile(r'\b(?:цветы|велосипед|кладовк\w*|пол|кухн\w*|утюг|окно|кот\w*|стирк\w*|газет\w*)\b',re.I)
math_pat=re.compile(r'\b(?:уравнени\w*|математик\w*|многочлен\w*|производн\w*|логарифм\w*|интеграл\w*|теорем\w*|арифметич\w*)\b|\d\s*[xх]\s*[+−-]',re.I)
code_pat=re.compile(r'\b(?:SELECT\s+.+\s+FROM|while\s+\w+\s*[<>]|def\s+\w+\s*\(|скрипт\w*|python)\b',re.I)
def rule(t):
 o=bool(object_pat.search(t)); v=bool(eval_pat.search(t)); imp=bool(imper_pat.search(t))
 # Explicit experiential evidence dominates administrative words in a mixed review.
 if o and v and not imp:return 'review'
 if (meeting_pat.search(t) and (temporal_pat.search(t) or imp)) or (imp and house_pat.search(t)) or math_pat.search(t) or code_pat.search(t):return 'outside'
 if bn(t) in bare:return 'ambiguous'
 return 'unknown'
def cap(t,c):
 tag=rule(t)
 return .999999 if tag=='outside' else min(c,.26) if tag=='review' and len(t)<=30 else c
def npl(f,tx):return np.array([f(t) for t in tx])
def stat(y,p,d):
 y=np.asarray(y,dtype=int); d=np.asarray(d,dtype=int)
 P,R,F,S=precision_recall_fscore_support(y,d,labels=[0,1],zero_division=0)
 return dict(n=int(len(y)),c=confusion_matrix(y,d,labels=[0,1]).tolist(),precision_id=float(P[0]),recall_id=float(R[0]),precision_ood=float(P[1]),recall_ood=float(R[1]),macro_f1=float(F.mean()),balanced_accuracy=float(balanced_accuracy_score(y,d)),auroc_ood=float(roc_auc_score(y,p)) if len(set(y))==2 else None,auprc_ood=float(average_precision_score(y,p)) if len(set(y))==2 else None)
sample_reviews=pd.concat([g.sample(min(len(g),1600),random_state=20261217) for _,g in r[r.phase=='train'].groupby(['sentiment','short'])])
tr_dev=dev[dev.phase=='train']; synth=synt_train_id+synt_train_ood
train_text=sample_reviews.clean.tolist()+tr_dev.clean.tolist()+[pp['clean_text'](x[1]) for x in synth]*6
train_y=[0]*len(sample_reviews)+tr_dev.label.tolist()+([0]*len(synt_train_id)+[1]*len(synt_train_ood))*6
assert set(v.key).isdisjoint({norm(t) for t in train_text})
model2=Pipeline([('v',FeatureUnion([('word',TfidfVectorizer(analyzer='word',ngram_range=(1,2),max_features=38000,sublinear_tf=True,min_df=2)),('char',TfidfVectorizer(analyzer='char',ngram_range=(2,5),max_features=70000,sublinear_tf=True,min_df=2))])),('lr',LogisticRegression(C=8,class_weight='balanced',solver='liblinear',max_iter=400,random_state=20261218))])
t0=time.monotonic(); model2.fit(train_text,train_y); fit_s=time.monotonic()-t0
def ml(ts):
 return np.concatenate([model2.predict_proba(ts[i:i+768])[:,1] for i in range(0,len(ts),768)])
def byrules(ts,ps):return np.array([cap(t,p) for t,p in zip(ts,ps)])
tune=np.asarray([int(h('ood-release-dev-tune-v1:'+str(g))[:8],16)%3!=0 for g in v.group_id]); test=~tune
assert set(v[tune].group_id).isdisjoint(v[test].group_id)
bs=stat(dy[tune],dp[tune],dp[tune]>base)
q=ml(vtx); rp=byrules(vtx,dp); combo=byrules(vtx, .48*dp+.52*q)
def choose(pp):
 out=[]
 for t in np.arange(.05,.926,.025):
  a=stat(dy[tune],pp[tune],pp[tune]>t)
  if a['recall_ood']>=bs['recall_ood'] and a['recall_id']>=bs['recall_id']-.008:
   out.append((a['recall_id'],a['recall_ood'],a['macro_f1'],-float(t),a))
 return max(out,key=lambda a:a[:4]) if out else None
opt={}
for k,s in [('c8',dp),('rules_c8',rp),('train_lr',q),('guarded_blend',combo)]:
 opt[k]=(base,s) if k in ['c8','rules_c8'] else ((-row[3],s) if (row:=choose(s)) else (None,s))
print('PREREG_SPLITS',json.dumps({'train_for_lr':len(train_text),'tune_groups':len(set(v[tune].group_id)),'holdout_groups':len(set(v[test].group_id)),'holdout_n':int(test.sum()),'matched_group_hash':h('|'.join(sorted(set(v[test].group_id.astype(str))))),'fit_s':round(fit_s,2)}),flush=True)
ch_t=[pp['clean_text'](x[1]) for x in challenge];ch_y=np.array([x[2] for x in challenge]); bm=ch_y!=2; ch_p=model.predict_proba(ch_t)[:,1]; ch_q=ml(ch_t)
ct={'c8':ch_p,'rules_c8':byrules(ch_t,ch_p),'train_lr':ch_q,'guarded_blend':byrules(ch_t,.48*ch_p+.52*ch_q)}
ss_all=ss.copy(); sy_all=sy.copy()
st_all=sv.clean.tolist(); st=[t for t,keep in zip(st_all,ss_all) if keep]
base_all=svp.copy(); svp=svp[ss_all]; sy=sy[ss_all]; ss=np.ones(len(st),dtype=bool)
st0=time.monotonic();sv_new=ml(st);score_sec=time.monotonic()-st0
srp=byrules(st,svp); sm={'c8':svp,'rules_c8':srp,'train_lr':sv_new,'guarded_blend':byrules(st,.48*svp+.52*sv_new)}
for k,(t,z) in opt.items():
 if t is None: print(k,'NO_TUNED_THRESHOLD_SATISFIED',flush=True);continue
 valpred=sm[k]>t; ccp=ct[k]>t
 cd={label:{'n':sum(x[0]==label for x in challenge),'correct':sum((ccp[i]==x[2]) if x[2]!=2 else (k in ('rules_c8','guarded_blend') and rule(ch_t[i])=='ambiguous') for i,x in enumerate(challenge) if x[0]==label)} for label in sorted({x[0] for x in challenge})}
 cs={label:{'n':sum(x[3]==label for x in challenge),'correct':sum((ccp[i]==x[2]) if x[2]!=2 else (k in ('rules_c8','guarded_blend') and rule(ch_t[i])=='ambiguous') for i,x in enumerate(challenge) if x[3]==label)} for label in sorted({x[3] for x in challenge})}
 meeting=pp['clean_text']('Встреча в три часа'); meetp=float(model.predict_proba([meeting])[0,1]); meetq=float(ml([meeting])[0])
 meet={'c8':meetp,'rules_c8':cap(meeting,meetp),'train_lr':meetq,'guarded_blend':cap(meeting,.48*meetp+.52*meetq)}[k]
 vout={'short_pass':int((~valpred&ss).sum()),'short_n':int(ss.sum()),'all_pass':int((~valpred).sum()),'n':len(valpred),'neutral_pass':int((~valpred&(sy==0)).sum()),'neutral_n':int((sy==0).sum()),'class_rej':{str(c):int((valpred&(sy==c)).sum()) for c in (0,1,2)}}
 print('METRIC',k,json.dumps({'t':t,'tune':stat(dy[tune],z[tune],z[tune]>t),'heldout_matched_dev':stat(dy[test],z[test],z[test]>t),'v2_val':vout,'scope_blind_fixture':stat(ch_y[bm],ct[k][bm],ccp[bm]),'scope_groups':cd,'scope_slices':cs,'meeting_regression_ood':bool(meet>t)},ensure_ascii=False,default=lambda a:a.item()),flush=True)
print('CPU_RESOURCE',json.dumps({'fit_seconds':fit_s,'predict_252_seconds':score_sec,'maxrss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'elapsed_s':time.monotonic()-started}),flush=True)

st=st_all; svp=base_all; sy=sy_all; ss=ss_all
st0=time.monotonic();sv_new=ml(st);score_sec=time.monotonic()-st0
sm={'c8':svp,'rules_c8':byrules(st,svp),'train_lr':sv_new,'guarded_blend':byrules(st,.48*svp+.52*sv_new)}
for k,(t,z) in opt.items():
 if t is None:continue
 valpred=sm[k]>t
 vout={'short_pass':int((~valpred&ss).sum()),'short_n':int(ss.sum()),'all_pass':int((~valpred).sum()),'n':len(valpred),'neutral_pass':int((~valpred&(sy==0)).sum()),'neutral_n':int((sy==0).sum()),'class_rej':{str(c):int((valpred&(sy==c)).sum()) for c in (0,1,2)}}
 print('FULL_V2_VAL',k,json.dumps(vout),flush=True)
print('FULL_CPU_RESOURCE',json.dumps({'fit_seconds':fit_s,'predict_33599_seconds':score_sec,'maxrss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'elapsed_s':time.monotonic()-started}),flush=True)
