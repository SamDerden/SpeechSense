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
| OOD-07 | V2 уменьшил отклонения; осталось 29, перекос и рекламный false accept | comparison_reproduced.json, src/ood_policy_v2.py | частично |
| OOD-08 | 12 вариантов ablation на известных 180 | ablation.json | выполнено как диагностика; независимость ограничена |
| OOD-09 | Sweep 0.05–0.99 и freeze .50 на exploratory Validation | expanded/combined_thresholds.csv, exploratory_freeze.json | выполнено для исследовательского кандидата |
| OOD-10 | 8 CPU вариантов малой серии, 7 расширенной; SVD вместо pretrained embedding | validation_model_comparison.json, expanded/model_progress.json | частично: expanded isotonic timeout, pretrained OOD не обучался |
| OOD-11 | Brier/ECE/logloss/reliability, grouped sigmoid/isotonic в малой серии | validation_model_comparison.json, expanded/model_progress.json | выполнено для доступных вариантов |
| OOD-12 | 550 синтетических ID-искажений; 3 отказа | synthetic_asr.json | частично: нет естественного Whisper test |
| OOD-13 | Ошибки по source/length/sentiment/reason и diagnostic | comparison_reproduced.json, ablation.json | частично: нет независимой реальной выборки |
| OOD-14 | 55 ячеек, 25 выполненных code cells, фактические outputs; original preserved | notebooks/07_OOD_detection.ipynb | выполнено в REPORT; полный REPLAY отдельно не подтверждён |
| OOD-15 | Рейтинг и замороженный exploratory combined LR; 414 synthetic holdout | expanded/model_progress.json, holdout_lock.json | частично: final natural Test и production winner не утверждены |
| OOD-16 | Explicit JSON parity; целевой Docker synthetic fixture PASS | portable_results.json, CI 50030378813 | частично: настоящие артефакты в target image не проверены |
| OOD-17 | Два portable research artifacts, checksums, private archive; не release | portable_results.json, MODEL_DATA_CARD.md | частично |
| OOD-18 | Реализован adapter и API contract, production guard | src/ood_portable.py, server/app.py, CI 50030378813 | код и synthetic integration выполнены, фактический runtime ещё не активирован |
| OOD-19 | API synthetic text/audio; живой Telegram не тестировался | tests/test_ood_portable.py | частично |
| OOD-20 | Targeted tests и Docker fixture PASS; расширенная regression запущена новым workflow | CI 50030378813 | частично до подтверждения всех обязательных тестов |
| OOD-21 | Измерена local latency, load, concurrency 8; peak process RSS включает data | portable_results.json | частично: нет production нагрузочного теста |
| OOD-22 | Фиксированный счётчик причин, существующие status/latency/readiness | server/app.py, tests/test_ood_portable.py | код и synthetic тест выполнены; не production |
| OOD-23 | Railway pinned cbfd666c сохранён; deployment не выполнялся | README.md, DEPLOY_ROLLBACK.md | блокировано реальным Test и итоговым sentiment/OOD acceptance |
| OOD-24 | Notebook, README, architecture/API/defense, model/data card, rollback | README.md, MODEL_DATA_CARD.md, DEPLOY_ROLLBACK.md | выполнено для текущего исследовательского этапа; финальный release документ после допуска |

Не считать локальный тест или synthetic holdout доказательством реального production quality. 
