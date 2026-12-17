from pathlib import Path
import hashlib,json,sys
import pandas as pd,numpy as np,joblib
from sklearn.metrics import roc_curve,precision_recall_curve
import nbformat as nb
from nbclient import NotebookClient
P=Path(__file__).resolve().parent
E=P/'expanded';f=pd.read_csv(E/'research_dataset_private.csv',keep_default_na=False);v=f[f.split=='validation'];m=joblib.load(E/'exploratory_model_private.joblib');p=m.predict_proba(v.clean)[:,1];y=v.label.to_numpy();fp,tp,thr=roc_curve(y,p);pr,rec,pt=precision_recall_curve(y,p);sel=json.loads((E/'exploratory_freeze.json').read_text());assert len(v)==420
curves={'roc':{'x':fp.tolist(),'y':tp.tolist()},'pr':{'x':rec.tolist(),'y':pr.tolist()},'calibration':json.loads((E/'model_progress.json').read_text())['combined_lr']['reliability'],'n':len(v)};(E/'validation_curves.json').write_text(json.dumps(curves,indent=2));
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
summary={'dataset_version':'ood_research_expanded_v2','counts':f.groupby(['split','synthetic','label']).size().reset_index(name='n').to_dict('records'),'groups_by_split':f.groupby('split').group_id.nunique().to_dict(),'unique_normalized_texts':int(f.key.nunique()),'cross_split_group_overlap':int((f.groupby('group_id').split.nunique()>1).sum()),'cross_split_normalized_overlap':int((f.groupby('key').split.nunique()>1).sum()),'manifest_sha256':sha(E/'research_split_manifest.csv'),'private_data_sha256':sha(E/'research_dataset_private.csv'),'selected_model_size_bytes':(E/'exploratory_model_private.joblib').stat().st_size,'selected_parameters':int(m.named_steps['clf'].coef_.size+1),'selected_feature_count':int(m.named_steps['clf'].coef_.size),'limitations':['All OOD and non-review ID are synthetic; no independent natural OOD or audio','Template families are disjoint, but related language patterns remain','Historical OOD training IDs unknown','No sentiment V2 Test used','Tie-break interpreted preference among three equal F1 candidates before synthetic holdout; not final production selection','Expanded isotonic run timed out; earlier small series completed','No pretrained embedding transformer used; SVD is a learned representation']};(E/'dataset_summary.json').write_text(json.dumps(summary,indent=2))
# Full reproducible report; each method can be rerun individually on frozen private dataset in REPLAY mode.
md=nb.v4.new_markdown_cell;code=nb.v4.new_code_cell
cells=[md('''# SpeechSense — исследование OOD (baseline, каскад V2 и альтернативные модели)

**17.12.2026 · исследовательская приёмка, не production-релиз.** Оригинальный исторический ноутбук сохранён отдельно. OOD — отдельное состояние, не класс Neutral. ID — осмысленная русскоязычная речь, включая короткие ответы, диалоги и техническую переписку; OOD — шум, неподдерживаемый язык, машинный код без сообщения и выраженный рекламный спам. Пустой ввод — `invalid_input`, ошибка распознавания — `asr_error`.

Режим `REPORT` воспроизводит графики из фактических сохранённых результатов; режим `REPLAY` заново обучает отдельные CPU-модели на замороженном приватном наборе и сверяет Validation. Никакого автоматического повторного открытия Holdout или sentiment Test.'''),code('''from pathlib import Path
import os,json,hashlib,html,time
import numpy as np,pandas as pd
from IPython.display import display,Markdown,SVG
MODE='REPORT'  # REPORT / REPLAY; Holdout never reopened here
root=Path.cwd()
candidates=[Path(os.environ['SPEECHSENSE_OOD_REPORTS'])] if 'SPEECHSENSE_OOD_REPORTS' in os.environ else []
candidates += [root, root/'reports/ood_completion', root.parent/'reports/ood_completion']
P=next(p for p in candidates if (p/'comparison_reproduced.json').is_file()); E=P/'expanded'
read=lambda p:json.loads(p.read_text())
report=read(P/'comparison_reproduced.json'); small=read(P/'validation_model_comparison.json'); extended=read(E/'model_progress.json'); summary=read(E/'dataset_summary.json'); freeze=read(E/'exploratory_freeze.json'); holdout=read(E/'synthetic_holdout_result.json'); portable=read(P/'portable_results.json')
assert MODE in ('REPORT','REPLAY')
print('Источники: фактически сохранённые результаты. Режим:',MODE)
print('Baseline SHA:',report['artifact_sha256'])
print('Manifest SHA:',summary['manifest_sha256'])
def fmt(m):return pd.DataFrame([{k:v for k,v in m.items() if isinstance(v,(float,int))}]).round(6)
def bars(items,title,xmax=1):
 h=44+29*len(items);w=690;parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="white"/><text x="8" y="18" font-size="13" font-weight="bold">{html.escape(title)}</text>']
 for i,(name,v) in enumerate(items):
  y=31+i*29;parts += [f'<text x="8" y="{y+14}" font-size="11">{html.escape(str(name))}</text>',f'<rect x="220" y="{y}" width="{max(0,min(1,float(v)/xmax))*370:.1f}" height="17" rx="2" fill="#287c83"/>',f'<text x="602" y="{y+13}" font-size="11">{float(v):.4f}</text>']
 parts.append('</svg>');display(SVG(data=''.join(parts)))
def cm(m):
 vals=m['cm'];total=max(1,max(max(v) for v in vals));p=['<svg xmlns="http://www.w3.org/2000/svg" width="300" height="180"><rect width="100%" height="100%" fill="white"/><text x="132" y="16" font-size="12">Предсказание</text><text x="140" y="35" font-size="11">ID</text><text x="218" y="35" font-size="11">OOD</text><text x="18" y="83" font-size="11">Истинный ID</text><text x="18" y="143" font-size="11">Истинный OOD</text>']
 for i,row in enumerate(vals):
  for j,v in enumerate(row):
   x=110+80*j;y=45+60*i;p.append(f'<rect x="{x}" y="{y}" width="76" height="56" fill="{"#287c83" if i==j else "#cf7650"}" opacity="{.18+.82*v/total:.3f}"/><text x="{x+38}" y="{y+32}" text-anchor="middle" font-size="16" font-weight="bold">{v}</text>')
 p.append('</svg>');display(SVG(data=''.join(p)))
def line(x,y,title,xlabel,ylabel):
 # Inputs are actual ROC/PR/calibration/threshold values, not illustrative curves.
 x=np.asarray(x);y=np.asarray(y);pts=' '.join(f'{50+500*a:.2f},{205-160*b:.2f}' for a,b in zip(x,y));display(SVG(data=f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="245"><rect width="100%" height="100%" fill="white"/><text x="8" y="18" font-size="13" font-weight="bold">{html.escape(title)}</text><path d="M50 45 V205 H550" fill="none" stroke="#aaa"/><path d="M50 205 L550 45" stroke="#ccc" stroke-dasharray="3 3"/><polyline points="{pts}" fill="none" stroke="#287c83" stroke-width="2"/><text x="50" y="220" font-size="10">0</text><text x="540" y="220" font-size="10">1</text><text x="22" y="48" font-size="10">1</text><text x="275" y="238" font-size="11">{html.escape(xlabel)}</text><text x="5" y="112" font-size="10">{html.escape(ylabel)}</text></svg>'))
def report_model(m,title):
 display(fmt(m));cm(m)
 if m.get('reliability'):
  r=m['reliability'];line([a['mean_score'] for a in r],[a['observed'] for a in r],title+' — reliability','Predicted probability','Observed')
def interpret(m,principle):
 tn,fp=m['cm'][0];fn,tp=m['cm'][1]
 display(Markdown(f"**Фактический результат:** Macro-F1 {m['macro_f1']:.4f}, ошибок ID {fp}/{tn+fp}, пропусков OOD {fn}/{fn+tp}. {principle} Синтетические OOD и шаблонные семьи не доказывают качество на реальной речи."))'''),md('''## 1. Данные и разделение
Реальные отзывы берутся только из sentiment Train V2; новые диалоги и OOD маркированы как синтетические. Группы шаблонов не пересекаются; нормализованные точные дубликаты удалены. Естественная независимая OOD-выборка отсутствует. Синтетический Holdout — отдельная исследовательская оценка, не production Test.'''),code('''display(pd.DataFrame(summary['counts']));print('Группы:',summary['groups_by_split']);print('Пересечения групп:',summary['cross_split_group_overlap'],'нормализованных текстов:',summary['cross_split_normalized_overlap'])'''),md('''## 2. Baseline: TF-IDF + Logistic Regression и исходные правила
Проверяем прежнюю модель без изменения веса, класса и порога. Ручные 180 примеров уже использовались для разработки и не считаются независимым Test.'''),code('''for name in ['baseline','baseline_rules','model_only','candidate']:
 print(name);report_model(small['rule_ablation_on_seen_diagnostic'][name],name)
bars([(k,small['rule_ablation_on_seen_diagnostic'][k]['macro_f1']) for k in ['baseline','baseline_rules','model_only','candidate']],'Macro-F1: известные диагностические случаи')'''),md('''### Интерпретация
Исправленный каскад снижает число ложных отклонений коротких осмысленных фраз. На ручном наборе возможна подгонка к типам примеров; независимые показатели не установлены.'''),code('''interpret(small['rule_ablation_on_seen_diagnostic']['candidate'],'В сравнении сохранены те же веса и порог 0.85; эффект относится к изменению правил.')'''),md('''## 3. Полная Validation V2 (33 599 отзывов)
Батчевая векторизация, контроль SHA и возможность возобновления. Воспроизведение полного прогона: `python compare_ood.py --baseline /path/ood_detector.pkl --data-dir /path/data --validation` (копия каталога отчётов в рабочей директории). Не используется sentiment Test.'''),code('''v2=report['v2_validation'];assert v2['status']=='COMPLETE' and v2['n']==33599
print('Выполнено:',v2['n']);display(pd.DataFrame(v2['overall']).T);bars([(k,d['rate']*100) for k,d in v2['overall'].items()],'Отклонение отзывов, %',.6)
for name in ['by_sentiment','by_source','by_length']:
 print(name);display(pd.DataFrame([{ 'group':k,'n':v['n'],**{x+'_reject':v[x]['rejected'] for x in ['baseline','model_only','candidate']}} for k,v in v2[name].items()]))
print('Причины',v2['reasons']);print('Квантили',v2['quantiles'])'''),md('''### Интерпретация
29 отклонений вместо 189. Негативные отзывы отклоняются реже в абсолютном выражении, но перекос остаётся. Все отзывы условно ID по происхождению; исторические train IDs OOD неизвестны.'''),md('''## 4. Ablation Study
Отключение отдельных предикатов при неизменных вероятностях модели и одинаковом наборе 180 известных примеров. V2 без ограничения длины отключает проверку средней длины токена; жёсткий минимум в три слова уже отсутствует. CAPS и пунктуация — не самостоятельные фильтры.'''),code('''ab=read(P/'ablation.json');display(pd.DataFrame([{'variant':k,**{x:v[x] for x in ['macro_f1','precision','recall','false_reject','false_accept']}} for k,v in ab.items()]));bars([(k,v['macro_f1']) for k,v in ab.items()],'Ablation Macro-F1')'''),md('''### Интерпретация
Языковой, словарный и рекламный фильтры существенно меняют результат именно на этой диагностике. Отсутствие эффекта одного правила может объясняться перекрытием с другими правилами; это не доказывает его бесполезность в эксплуатации.'''),md('''## 5. Общие функции повторного обучения альтернативных моделей
В `REPLAY` требуется точная приватная CSV из архива владельца. Проверяется хеш, модель обучается только на Train; сравнивается Validation. В `REPORT` используются фактические сохранённые метрики. Исходный полный скрипт исследовательской серии сохранён в `expanded/research.py`; первая итерация `research.py` и тайм-аут расширенной isotonic серии не скрыты.'''),code('''def replay_model(name):
 if MODE!='REPLAY':return extended[name]
 from sklearn.feature_extraction.text import TfidfVectorizer
 from sklearn.pipeline import Pipeline,FeatureUnion
 from sklearn.linear_model import LogisticRegression,SGDClassifier
 from sklearn.svm import LinearSVC
 from sklearn.naive_bayes import ComplementNB
 from sklearn.calibration import CalibratedClassifierCV
 from sklearn.decomposition import TruncatedSVD
 from sklearn.model_selection import StratifiedGroupKFold
 from sklearn.metrics import confusion_matrix,f1_score
 private=Path(os.environ['SPEECHSENSE_OOD_PRIVATE_CSV']);assert hashlib.file_digest(private.open('rb'),'sha256').hexdigest()==summary['private_data_sha256']
 d=pd.read_csv(private,keep_default_na=False);tr=d[d.split=='train'];v=d[d.split=='validation'];assert d.groupby('group_id').split.nunique().max()==1 and d.key.is_unique
 w=lambda:TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=12000,sublinear_tf=True)
 c=lambda:TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=1,max_features=12000,sublinear_tf=True)
 both=lambda:FeatureUnion([('word',w()),('char',c())]);lr=lambda:LogisticRegression(solver='liblinear',max_iter=200,random_state=42,class_weight='balanced')
 cv=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42).split(tr.clean,tr.label,tr.group_id))
 models={'word_lr':lambda:Pipeline([('vec',w()),('clf',lr())]),'char_lr':lambda:Pipeline([('vec',c()),('clf',lr())]),'combined_lr':lambda:Pipeline([('vec',both()),('clf',lr())]),'calibrated_svm':lambda:CalibratedClassifierCV(Pipeline([('vec',both()),('clf',LinearSVC(class_weight='balanced',random_state=42))]),method='sigmoid',cv=cv),'complement_nb':lambda:Pipeline([('vec',w()),('clf',ComplementNB())]),'sgd':lambda:Pipeline([('vec',both()),('clf',SGDClassifier(loss='log_loss',class_weight='balanced',random_state=42))]),'svd_embedding_lr':lambda:Pipeline([('vec',w()),('svd',TruncatedSVD(n_components=32,random_state=42)),('clf',lr())])}
 model=models[name]();model.fit(tr.clean,tr.label);q=model.predict_proba(v.clean)[:,1];cm2=confusion_matrix(v.label,q>.5,labels=[0,1]).tolist();f1=f1_score(v.label,q>.5,average='macro',zero_division=0);assert cm2==extended[name]['cm'] and abs(f1-extended[name]['macro_f1'])<1e-10;print('Replay matches saved validation:',name);return extended[name]''')]
models=[('word_lr','Словесный TF-IDF + Logistic Regression','Словесные униграммы и биграммы: базовая линейная модель на новых данных.'),('char_lr','Символьный TF-IDF + Logistic Regression','Символьные n-граммы 3–5 могут быть устойчивее к опечаткам и фрагментам.'),('combined_lr','Word + Char TF-IDF + Logistic Regression','Объединение двух векторизаторов; интерпретируемый линейный классификатор.'),('calibrated_svm','Linear SVM + Platt Scaling','Калибровка sigmoid на трёх групповых фолдах Train, включая fit векторизаторов внутри фолдов.'),('complement_nb','Complement Naive Bayes','Исследуем простой вероятностный классификатор на словесных признаках.'),('sgd','SGDClassifier','Линейный классификатор с log loss и балансировкой классов.'),('svd_embedding_lr','SVD + Logistic Regression','32-мерное обученное низкоразмерное представление TF-IDF; это не предобученный embedding.')]
for i,(k,title,desc) in enumerate(models,1):cells.extend([md(f'## 5.{i}. {title}\n\n**Гипотеза и метод.** {desc} Все параметры зафиксированы в replay-функции.'),code(f'm_{i}=replay_model({k!r})\nreport_model(m_{i},{title!r})'),md('### Интерпретация результата'),code(f'interpret(m_{i},{desc!r})')])
cells += [md('''## 6. Калибровка и подбор порога
На первой маленькой серии дополнительно обучен isotonic-калиброванный LR. На расширенной серии он не завершился в лимите времени. Все 95 порогов 0.05–0.99 проверены на Validation для модели combined LR. Holdout не участвовал в выборе.'''),code('''display(fmt(small['default_metrics']['calibrated_lr_isotonic']));print('Первая серия: всего',small['default_metrics']['calibrated_lr_isotonic']['n'],'объектов; 9 OOD')
t=pd.read_csv(E/'combined_thresholds.csv');line(t.threshold,t.macro_f1,'Macro-F1 vs threshold','Threshold','F1');line(t.threshold,t.false_reject,'False reject vs threshold','Threshold','FRR');line(t.threshold,t.false_accept,'False accept vs threshold','Threshold','FAR')
curves=read(E/'validation_curves.json');line(curves['roc']['x'],curves['roc']['y'],'ROC — combined LR','FPR','TPR');line(curves['pr']['x'],curves['pr']['y'],'PR — combined LR','Recall','Precision');print('Порог',freeze['threshold'])'''),md('''### Интерпретация
Три модели сравнялись на расширенной Validation. Для исследовательского holdout выбран интерпретируемый combined LR, порог 0.50. Это решение принято до открытия holdout. Вероятности проверены по Brier и ECE; оценка зависит от синтетической постановки.'''),md('''## 7. Синтетические искажения ASR
Проверка 110 известных ID-фраз в пяти вариантах: без пунктуации, повтор, пропуск, слово-паразит, опечатка. Это не реальные результаты Whisper.'''),code('''s=read(P/'synthetic_asr.json');display(pd.DataFrame(s).T);bars([(k,v['rate']) for k,v in s.items()],'Доля отклонений искажённых ID',.05)'''),md('''### Интерпретация
Три отклонения после искусственных опечаток; остальные проверенные варианты проходят. Отсутствует реальная размеченная аудиовыборка, поэтому качество после Whisper не подтверждено.'''),md('''## 8. Безопасный формат и скорость
Проверена численная идентичность явного JSON и исходного Logistic Regression. Загрузка не выполняет Pickle. Контрольная сумма обязательна; исследовательский артефакт не разрешён для production.'''),code('''for key in ('baseline_portable','combined_portable'):
 print(key);display(fmt(portable[key]))
print(portable['runtime']);print('p50/p95/p99 ms:',portable['baseline_portable']['single_latency_ms'])'''),md('''## 9. Итоговый научный рейтинг и замороженный исследовательский Holdout
Сравнение альтернатив на 420 Validation. После фиксации модели и порога один раз оценён набор из 414 объектов с непересекающимися семействами. Не повторяем этот тест из ноутбука.'''),code('''display(pd.DataFrame([{'model':k,**{x:v[x] for x in ['macro_f1','accuracy','precision','recall','false_reject','false_accept','brier','ece','inference_seconds']}} for k,v in extended.items()]).sort_values('macro_f1',ascending=False));bars([(k,v['macro_f1']) for k,v in sorted(extended.items(),key=lambda x:-x[1]['macro_f1'])],'Validation Macro-F1');print('Frozen',freeze['model'],freeze['threshold']);report_model(holdout,'Synthetic holdout')'''),md('''### Заключение и ограничения
Каскад V2 существенно снижает долю отклонений отзывов без переобучения. Комбинированная линейная модель — исследовательский кандидат, а не утверждённая production-модель. Все OOD и разговорные ID в новых наборах синтетические; нужна отдельная естественная размеченная выборка, реальный ASR-тест и целевая интеграционная проверка настоящего артефакта. Historical CV 0.9936 не подтверждён без исходных OOF и train IDs. Railway не переключается до выполнения условий приёмки.''')]
cells.append(md("## 10. Дополнительная техническая приёмка и доверительные интервалы (17.12.2026)\n\nGitHub Actions [50149570506](https://github.com/SamDerden/SpeechSense/actions/runs/50149570506) — 52/52 Python и 23/23 Docker tests. На реально обученном **синтетическом** fixture word/char LR вероятность после JSON-экспорта численно идентична (max difference 0); конкурентный инференс стабилен. Целевой образ: sklearn 1.8.0, NumPy 1.26.4. Это не проверка настоящих весов, полного ASR и Telegram E2E.\n\nПересчёт Wilson CI по ранее сохранённым счетчикам: V2 FRR 0.0863% (95% CI 0.0601–0.1239%); пропуск коротких отзывов ≤30 символов 245/252 = 97.22%, ниже 99%. Negative/positive FRR ratio 9.72. На synthetic holdout 0/330 ID отклонений, верхняя граница Wilson 1.15%; естественную FRR ≤0.5% это не подтверждает. Holdout повторно не открывался, параметры заморожены.\n\nПодробная фактическая приёмка: `reports/ood_completion/ACCEPTANCE_2026-12-17.md`, `technical_ci_evidence.json`, `qualification_confidence.json`. **Production gate NO-GO:** отсутствует независимый естественный Test, actual target-container artifact parity, реальный Whisper/Telegram E2E. Railway не изменялся."))
n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.13'}});path=P/'07_OOD_detection.ipynb';nb.write(n,path);NotebookClient(n,timeout=60,kernel_name='python3',resources={'metadata':{'path':str(P)}}).execute();nb.write(n,path);print('NOTEBOOK',len(cells),'cells',sum(c.cell_type=='code' for c in n.cells),'executed code cells',path.stat().st_size,sha(path))