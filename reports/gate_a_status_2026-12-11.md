# GATE A — промежуточная приёмка 11.12.2026
## Проверено локально на исходном датасете
SHA256: a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae. 224264 строки, 15 столбцов.
Train 172808 d5878da0ca70255573a1eb272a3814e292c03f7777cad327c33b52a6c7faed09
Validation 30496 a2bd187bf6bdf1db2ea770d7f95d7c567bc8b504787a1f88ddc6c7929c06b849
Test 20888 84b16378a848d3cfd8d6a1d04869f03318607332f511334f00367dcf2b35e3cf
Пересечения нормализованных текстов и row_id: 0. Пересечения непустых product_id Train/Test и Validation/Test: 0. Близкие дубликаты не исследованы. Исторический validation не является новым независимым test.
CPU Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, pandas 2.2.3, sklearn 1.8.0. DNS github.com/pypi.org/huggingface.co недоступен. HF, Navec и fastText не установлены.
## Команды
python src/classical_runner.py --data /mnt/data/merged_sentiment_dataset.csv.gz --out results --smoke
python src/neural_runner.py --data /mnt/data/merged_sentiment_dataset.csv.gz --out results/textcnn --smoke --stop-after 2
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python src/neural_runner.py --data /mnt/data/merged_sentiment_dataset.csv.gz --out results/textcnn --smoke --resume
python -m pytest -q tests/test_core.py
python src/transformer_ensemble.py --validation results/complement/validation_predictions.csv results/svc_word_char/validation_predictions.csv results/multinomial/validation_predictions.csv --out results/ensemble --thresholds --weighted
## Smoke (300/90, не научное сравнение)
multinomial 0.5738446566190588
bernoulli 0.510869248477431
complement 0.6064150943396226
logreg 0.48487886382623224
svc 0.5288817663817663
svc_word_char 0.5912877746623417
textcnn 0.22549019607843138
ensemble 0.6502329051934598 (argmax 0.6421551089129749)
Все семь моделей: validation row_id SHA256 c18aed8d58f33a2ac495216a7986655ac169d81fa73ce1a0640d8be5fc38e970.
6 joblib round-trip PASS; TextCNN остановка step 2, восстановление в новом процессе, 9 состояний AdamW, совпадение вероятностей, завершение step 10. У sklearn есть предупреждение об округлении float32 вероятностей, требуется устранение. Битовая идентичность непрерывному обучению не проверялась.
11 unit tests passed (0.90s).
Проверенные файлы интегрированы в main: 77b2509d33b10f6def51916c3cfedd706638175f и fa5676bb94b4fec6597b6148f30b5e18ecd8b478.
## Блокеры
BLOCKER-01: базовые размеры и SHA подтверждены; риск near duplicate остаётся.
BLOCKER-02/03/12/14: частично. Исторические ноутбуки, Optuna, FastText, Navec и все их варианты не прошли сквозной smoke.
BLOCKER-04: отсутствует сетевой доступ к пакетам/весам, нет GPU; совместимость Kaggle не доказана.
BLOCKER-05/06/07/08/09/10/11/13: изменения HF в отдельной ветке, НЕ VERIFIED. Алгоритмы ансамбля/порогов проверены на классических предсказаниях, не на HF. Требуется реальный HF smoke, продолжение checkpoint и reload всех моделей. 
BLOCKER-15/16: сервер и бот не реализованы в текущей итерации.
GATE A: NOT READY. GATE B/C: NOT READY. Полное обучение не запускалось.


## Обновление 16.12.2026

Предыдущий отчёт выше сохранён как исторический срез, а не текущий статус.

- CI 48871420021, SHA 7e225e8852c6f914dac0d8a093d065189ea62c21: 11/11 jobs PASS, 21 component tests. Все 5 baseline (300/90, 4 optimizer steps, reload). Исторические варианты multitask_length, active, curriculum_historical, differential; back_translation, contextual, augmented_weighted; distillation tiny→tiny. 14 нейросетевых вариантов с reload; 3 FastText supervised. OOD: 3064 уникальных synthetic, CV AP 0.9992784285401368, ROC AUC 0.9993089120520284; не оценка естественного OOD. 
- PR 6 merged 755c13716e22281cd14dfc1d3f1b66098797da3a; tree 02ce726b0c2e3723b19fd1ad21ee9c82bbebd457 идентичен проверенному SHA 7e225e8. PR 3 merged fd2364cee86086c03dc3f037c92b352fdf64ca74. Main/product changes не пересекались с research files. CI 49653037029 запущен после слияния PR 6; результат на момент записи не подтверждён.
- CI 48868146954: Docker builds, server, Prometheus, restart/stop PASS; живой Telegram polling и веса не проверены.
- Локально повторно подтверждены 116681042 bytes, 224264x15, SHA256 архива и CSV, все row_id SHA V1. NFKC, casefold, ё→е, удаление пунктуации: Train/Validation 29 ключей (30 validation rows, 9 несовпадающих множеств меток); Train/Test 19 (19 test rows, 5 несовпадающих множеств меток). 2653 общих source+product groups, 3754 validation rows. В 17174 ограниченных сравнениях токенных триграмм внутри общих групп — одна пара Jaccard ≥ .8, метки совпадают; нет пропущенных групп по cap 1000. Поиск между разными product_id не исчерпывающий. Не меняем V1; оценка влияния на F1 и V2 требует контролируемого исследования.
- В новой ветке подготовлена отдельная сквозная acceptance chain: все пять baseline, выбор Top-3 и teacher, weighted augmented members, два seed-набора, threshold policy, отдельный RuBERT №17 и preflight 10 notebooks. Это реализация, пока не доказательство прохождения. В CI временные checkpoints удаляются только после reload; реальные веса и аугментированные тексты не публикуются.
- GATE A NOT READY: full selection chain, все исторические варианты (в т.ч. три neural FastText embeddings, lemma, OOF stacking, Kim top-5 checkpoint average), GPU Kaggle, перенос сессий, guarded full implementation и проверка notebooks остаются открыты. GATE B/C BLOCKED. Полное обучение не запускалось.

Журналы: https://github.com/SamDerden/SpeechSense/actions/runs/48871420021 ; https://github.com/SamDerden/SpeechSense/actions/runs/48868146954 ; https://github.com/SamDerden/SpeechSense/actions/runs/49653037029 .

## Дополнительная приёмка 16.12.2026

- Все шесть исходных ipynb сохранены, blob SHA совпадают с первоначальными. PR 3, 6, 7, 8, 10, 11 интегрированы; история не переписана. Состояние кода до этого обновления отчёта: a48369137b3fe3b8d46091e239685c51d0d5acfb.
- Регрессия 49653037029 PASS (11/11). 5/5 baseline HF с настоящими pretrained весами, step 4, reload 90. RuBERT №17, lemma+aug и три дополнительные классические конфигурации PASS в job 152938143008. 18/18 нейросетевых и 14/14 классических конфигураций имеют smoke-доказательства. FastText cc.ru.300.bin SHA256 208df9419e13196de5b63008880999ebcf8383d083762c9bb0c210f84f280279; все 3 варианта reload PASS job 152972012314.
- Selection job 152938143088 отменён после 16 успешных этапов. Top-3 baseline equal/weighted, оба seed-ансамбля, threshold tuning, автоматический teacher и large→tiny KD PASS. Student baseline F1 .2878090856814261, distilled .2959900785448532 (Smoke). Аугментированный weighted Top-3: job 152972012268 ещё не завершён на момент записи; не считать PASS.
- V1 сохранён. Контролируемый LogReg на 12000 Train / 30496 Validation: исходная подвыборка F1 .6992502657731765, случайная замена 658 объектов .7004283741811094, исключение overlap .6993446483406888. На 3773 validation risk rows .5817983836592427 → .5569331111123278. Один эксперимент не доказывает отсутствие leakage во всех архитектурах. Test не использован для выбора.
- Whisper small/base: 6/6 технически успешных транскрипций синтетической русской речи; средний WER по записям 66.7%/105.6%, CER 43.4%/64.3%. Естественная речь, влияние ASR на sentiment и приемлемое качество NOT VERIFIED.
- 10/10 notebooks прошли активные ячейки PREFLIGHT в двух независимых запусках; 01/07 исправлены в PR8, CI 49664132393. 05 затем расширен проверенным 3-fold OOF stacking (5 участников, 300 Train/90 Val), CI 49665847332: LogReg .5304798153116616, LightGBM .5909415297650592 Macro-F1. Notebook перенесён с проверенным blob, workflow объединён с текущим main (отдельная проверка объединённого workflow не запускалась).
- PR10 CI 49665049621 PASS: настоящие checkpoint step2→4 в новой директории через проверяемый приватный архив; все 14 classic reuse без refit. SHA архива 2ed078834006cb6df46620ae6aba7f8dfa50285688413c147057a5a8930aeb50. Артефакты временные, не публикуются. CPU, не Kaggle GPU.
- CI 49665529092 PASS: 15 API тестов, Docker/Prometheus. Оригинальный OOD rule cascade включён перед ML, версия модели и duration метрики/логи; Content-Length обязательна для запросов с телом, chunked 411. Без финальных весов и реального Telegram polling. Токен не менялся, новый бот не создавался.
- Осталось: завершение augmented Top-3, GPU Kaggle/AMP/OOM и реальный полный сквозной smoke в этом окружении, полная историческая точность (например Kim top-5 checkpoint average), полный FULL/FINAL_EVALUATION pipeline (режимы пока заблокированы), научные полные результаты, естественная ASR/OOD и sentiment impact, production model/Telegram E2E, performance, rollback, security/history audit и deployment. GATE A NOT READY, GATE B/C BLOCKED. Дорогостоящее полное обучение не запускалось. Дополнительная распределённая инфраструктура не добавлялась: потребность не доказана.

Журналы: https://github.com/SamDerden/SpeechSense/actions/runs/49664374364 ; https://github.com/SamDerden/SpeechSense/actions/runs/49654867072 ; https://github.com/SamDerden/SpeechSense/actions/runs/49664132393 ; https://github.com/SamDerden/SpeechSense/actions/runs/49665049621 ; https://github.com/SamDerden/SpeechSense/actions/runs/49665529092 ; https://github.com/SamDerden/SpeechSense/actions/runs/49665847332 .

## Остаточная приёмка — завершение CI 49664374364

- Run 49664374364 на ревизии PR 9 `904892ddddebc90151dfb0501b395ec2a94af086`: 5 jobs success, 4 skipped. `remaining-augmented-top3` (152972012268) SUCCESS: large/tiny/xlmr, общий эффективный Train 322, Validation 90, reload global step 4, контроль одинакового effective_train_ids SHA-256 `88b67d47cbd35926ea2701e4e156e87d66bdc25e29d72cb9eab9a524c12208a7`. Equal Macro-F1 0.12121212121212122, weighted 0.23904937069494028 (weights [0,1,0]). Frozen ranking взят из предыдущего selection job с пятью baseline, а не переобучен в этом run. Это smoke, не научное сравнение.
- Все четыре остаточных jobs сохранены в актуальном workflow без удаления session-resume и OOF. Повтор доступен через workflow_dispatch residual_replay; объединённый workflow требует отдельной проверки. Ранее выполненные тяжёлые smoke не запускаются повторно только ради изменения бота.
- Исправления бота: OOD показывает распознанный текст без фиктивных вероятностей; лимит UTF-16 для ответа, ограничение загрузки до 20 MiB непосредственно при записи, лимит 600 секунд и ограничение параллельной загрузки/запросов общим semaphore. Точный blob исправленного bot.py `16d3ef852cb1d791990d654ad4b66d580a02becb` проверен локально: 4/4 компонентных теста. Polling, реальный ASR и полный API CI на новом commit не подтверждены на момент записи.
- GATE A NOT READY: Kaggle GPU/AMP/OOM, полный smoke управляющего ноутбука, точность всех исторических вариантов и FULL/FINAL_EVALUATION остаются открыты. GATE B/C BLOCKED. Полное обучение не запускалось.

Журнал: https://github.com/SamDerden/SpeechSense/actions/runs/49664374364/job/152972012268 .
