# OOD: установка и откат (после допуска)

1. Проверить выбранную модель и реальные независимые метрики; freeze + SHA. Приведённые private JSON помечены production_eligible=false, не активировать их простой заменой поля. Новая release-версия создаётся только после допуска с новым SHA и manifest.
2. Разместить только утверждённый OOD artifact в существующем защищённом volume /models. Не разворачивать исследовательские модели.
3. Настроить SPEECHSENSE_OOD_FORMAT=portable-v1, SPEECHSENSE_OOD_PATH и SPEECHSENSE_OOD_SHA256. Не менять ASR и sentiment env. Для legacy-pickle использовать прежние путь и digest. Прежде чем переключать — зафиксировать прежние значения без публикации секретов.
4. Проверить /health, /ready и /v1/predict/text, /v1/predict/audio. OOD должен обходить sentiment, invalid_input и asr_error должны оставаться отдельными. /metrics содержит speechsense_ood_rejections_total{reason=...}, без текстов.
5. Rollback: вернуть исходный формат/путь/SHA и предыдущий pinned deploy; сервер 7f667220-75cf-450e-aaa5-19fdb1aaeedb и bot 9217ca20-098d-4b5e-9faa-c59f89178666 при последнем чтении на cbfd666c. Перед применением перепроверить актуальные IDs, availability и конфигурацию. Не перезаписывать baseline. Проверить readiness и бот.
Статус: инструкции подготовлены, production переключение не проводилось. 
