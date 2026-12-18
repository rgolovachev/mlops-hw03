CONFIG ?= baseline
CONCURRENCY ?= 4
export CONFIG
run = docker compose exec -T agent python

.PHONY: up health seed test eval load down clean chat switch rebuild model faults dev report

.env:
	umask 077 && python3 tools/env.py

up: .env
	docker compose build agent
	docker compose up -d --wait

health:
	$(run) client.py --health

seed:
	$(run) common.py seed

rebuild:
	$(run) common.py rebuild

test:
	$(run) tools/validate_data.py
	docker compose exec -T -e LLM_URL=http://127.0.0.1:1 agent python -m pytest -q

faults:
	docker compose exec -T -e EXPORT_TRACES=1 agent python -m pytest -q test_all.py

dev:
	$(run) evaluate.py $(CONFIG) --dev

report:
	python3 tools/score.py

model:
	sh tools/model.sh

switch:
	docker compose up -d --wait --no-deps agent

eval:
	$(run) evaluate.py $(CONFIG)

load: switch
	$(run) client.py --load $(CONCURRENCY) --config $(CONFIG)

chat:
	docker compose exec agent python client.py alice

down:
	docker compose down

clean:
	docker compose down -v
