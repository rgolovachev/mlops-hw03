# NimbusDesk

надо запустить `make model` в отдельном терминале или указать свой сервер в `LLM_URL` с адресом до `/v1`

```bash
make up CONFIG=candidate
make seed
make health
make test
make chat
```

[Трассы](http://127.0.0.1:18074) - alice и TOKEN_ALICE из .env

Отчет и демо: reports/REPORT.md

Замеры: reports/results.zip

`make down` сохраняет данные

`make clean` удаляет том pg проекта
