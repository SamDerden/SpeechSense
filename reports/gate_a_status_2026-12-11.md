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
