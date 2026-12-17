# Реестр OOD-01 — OOD-24: 17.12.2026

Статусы ограничены фактическими доказательствами. Ссылки относительны этому каталогу.

| ID | Результат | Доказательство | Статус |
|---|---|---|---|
| OOD-01 | Исходный baseline неизменён, owner-only archive, воспроизведены результаты | comparison_reproduced.json, README.md, SHA256 | выполнено |
| OOD-02 | Определение ID/OOD продукта, отдельные invalid_input/asr_error | MODEL_DATA_CARD.md, docs/API_CONTRACT.md | выполнено |
| OOD-03 | Аудит векторизатора, каскада, исторической CV; OOF и train IDs отсутствуют | reports/OOD_ARTIFACT_VERIFICATION.md, comparison_reproduced.json | частично |
| OOD-04 | Два раздельных research dataset; реальные отзывы, синтетические диалоги/OOD | expanded/dataset_summary.json | частично: реальные ID диалоги/OOD отсутствуют |
| OOD-05 | Проверены пересечения групп и нормализованных точных ключей | expanded/research_split_manifest.csv, dataset_summary.json | выполнено для research dataset; не исчерпывающий semantic duplicate audit |
| OOD-06 | Все 33599, batch/resume, группы/причины/квантили | comparison_reproduced.json, compare_ood.py | выполнено |
| OOD-07 | V2 уменьшил отклонения; 29, отрицательные/позитивные FRR 9.72×, короткие ≤30 символов 97.22%, рекламный false accept | comparison_reproduced.json, src/ood_policy_v2.py | частично |
| OOD-08 | 12 вариантов ablation на известных 180 | ablation.json | выполнено как диагностика; независимость ограничена |
| OOD-09 | Sweep 0.05–0.99 и freeze .50 на exploratory Validation | expanded/combined_thresholds.csv, exploratory_freeze.json | выполнено для исследовательского кандидата |
| OOD-10 | 8 CPU вариантов малой серии, 7 расширенной; SVD вместо pretrained embedding | validation_model_comparison.json, expanded/model_progress.json | частично: expanded isotonic timeout, pretrained OOD не обучался |
| OOD-11 | Brier/ECE/logloss/reliability, grouped sigmoid/isotonic в малой серии | validation_model_comparison.json, expanded/model_progress.json | выполнено для доступных вариантов |
| OOD-12 | 550 синтетических ID-искажений; 3 отказа | synthetic_asr.json | частично: нет естественного Whisper test |
| OOD-13 | Ошибки по source/length/sentiment/reason и diagnostic | comparison_reproduced.json, ablation.json | частично: нет независимой реальной выборки |
| OOD-14 | 56 ячеек (55 исходных + appendix CI), 25 выполненных code cells, 78 сохранённых outputs; original preserved | notebooks/07_OOD_detection.ipynb | выполнено в REPORT; полный REPLAY отдельно не подтверждён |
| OOD-15 | Рейтинг и замороженный exploratory combined LR; 414 synthetic holdout | expanded/model_progress.json, holdout_lock.json | частично: final natural Test и production winner не утверждены |
| OOD-16 | Explicit JSON parity; на целевом Docker обученные word/word+char fixtures численно идентичны; 23/23 PASS | portable_results.json, CI 50149570506 | частично: настоящие артефакты в target image не проверены |
| OOD-17 | Два portable research artifacts, checksums, private archive; не release | portable_results.json, MODEL_DATA_CARD.md | частично |
| OOD-18 | Adapter/API, production guard, bounded digest, schema и overload tests | src/ood_portable.py, server/app.py, CI 50149570506 | код и synthetic integration выполнены, фактический runtime ещё не активирован |
| OOD-19 | API synthetic text/audio; живой Telegram не тестировался | tests/test_ood_portable.py | частично |
| OOD-20 | 52/52 Python; 23/23 целевой Docker. Tamper/schema/restart/concurrency/overload/Telegram response contract | CI 50149570506 | частично: реальные веса/аудио/бот не проверены |
| OOD-21 | Local real-artifact и новый Docker fitted fixture p50/p95/p99, throughput, RSS и concurrency 8 | portable_results.json, technical_ci_evidence.json | частично: нет production нагрузки и замеров реальных весов в target |
| OOD-22 | Счётчик причин, status/latency/readiness, SHA загруженного OOD; тест метрик успешен | server/app.py, tests/test_ood_runtime.py, CI 50149570506 | код и synthetic тест выполнены; не production |
| OOD-23 | Railway pinned cbfd666c сохранён; deployment не выполнялся, 3 обязательные переменные отсутствуют | README.md, DEPLOY_ROLLBACK.md | блокировано реальным Test и итоговым sentiment/OOD acceptance |
| OOD-24 | Notebook, README, architecture/API/defense, model/data card, rollback | README.md, MODEL_DATA_CARD.md, DEPLOY_ROLLBACK.md | выполнено для текущего исследовательского этапа; финальный release документ после допуска |

Не считать локальный тест или synthetic holdout доказательством реального production quality. 

Дополнительная фактическая приёмка: [ACCEPTANCE_2026-12-17.md](ACCEPTANCE_2026-12-17.md), [technical_ci_evidence.json](technical_ci_evidence.json), [qualification_confidence.json](qualification_confidence.json). Реальные приватные артефакты не прошли новый Docker прогон из-за недоступного локального исполнителя. Статус production gate: NO-GO.
