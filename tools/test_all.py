import asyncio
import json
import os
from pathlib import Path
from unittest.mock import Mock

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

import domain
import rag
from app import create_app
from common import isolated, token
from evaluate import scenario

QUESTION = "Лимит файла для Team в МиБ?"
alice = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
olga = {"user_id": "olga", "tenant_id": "aurora", "role": "operator"}
boris = {"user_id": "boris", "tenant_id": "borealis", "role": "user"}
cases = [json.loads(line) for line in Path("data/cases_dev.jsonl").read_text().splitlines()]


@pytest.fixture
def db():
    with isolated() as (_, connection):
        yield connection


def headers(user):
    return {"Authorization": "Bearer " + token(user)}


def model(text, finish="stop"):
    data = {"choices": [{"delta": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5}}
    return httpx.Response(200, text="data: " + json.dumps(data) + "\n\n")


@pytest.fixture
def schema(db):
    return db.execute("SELECT current_schema() AS name").fetchone()["name"]


@pytest.fixture
def api(schema):
    mock = Mock()
    app = create_app(schema, transport=httpx.MockTransport(mock))
    with TestClient(app, headers=headers("alice")) as client:
        yield client, mock


def chat(client, text=QUESTION, key="1"):
    response = client.post("/chat", json={"session": "main", "text": text, "idempotency_key": key})
    assert response.status_code == 200 and response.text.startswith("event: start")
    done = json.loads(response.text.split("event: done\ndata: ")[1])
    trace = client.get("/requests/" + done["request_id"]).json()["trace"]
    assert trace["status"] == done["status"]
    return trace


@pytest.fixture
def post(schema):
    with TestClient(domain.app, headers={"X-Schema": schema}) as client:
        def send(user, name, **args):
            return client.post("/" + name, json=args, headers=headers(user))

        yield send


def test_retry_and_limit(api):
    client, mock = api
    for failure in (httpx.Response(503), httpx.ReadTimeout("timeout"), httpx.Response(429)):
        mock.side_effect = [failure, model("1024 МиБ")]
        retry = chat(client, key=str(mock.call_count))
        assert retry["status"] == "done" and retry["ttft_ms"] is not None
        assert retry["llm_calls"] == 2 and retry["llm"][1]["retry"] == 1
        assert retry["output_tokens"] == 5
    mock.side_effect = [model("Лимит", "length")]
    limit = chat(client, key="limit")
    assert limit["status"] == "limit" and limit["llm_calls"] == 1
    if os.getenv("EXPORT_TRACES") == "1":
        data = {"recovery": retry, "limit": limit}
        Path("reports/faults.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


@pytest.mark.parametrize("decision", ['{"tool":"unknown"}', '{"tool":"get_account","tenant_id":"other"}'])
def test_bad_tool(api, decision):
    client, mock = api
    mock.side_effect = [model(decision)]
    trace = chat(client, "Что такое резервная копия?")
    assert trace["status"] == "error" and not trace["tools"]
    assert trace["ttft_ms"] is None


def test_incomplete_stream(api):
    client, mock = api
    mock.side_effect = [model("Начало", None), model("Новый ответ")]
    trace = chat(client)
    assert trace["status"] == "error" and trace["llm_calls"] == 1
    assert trace["ttft_ms"] is not None
    body = {"session": "main", "text": QUESTION, "idempotency_key": "1"}
    assert client.post("/chat", json=body).status_code == 409
    second = chat(client, key="2")
    assert second["status"] == "done" and second["history"] == []


def test_domain_and_vector_down(api, monkeypatch):
    client, mock = api
    mock.side_effect = [httpx.Response(502), httpx.Response(503)]
    trace = chat(client, "Открой T100")
    assert trace["status"] == "error" and trace["tools"][0]["attempts"] == [502, 503]
    monkeypatch.setattr(rag, "search", Mock(side_effect=psycopg.OperationalError()))
    trace = chat(client, key="2")
    assert trace["status"] == "error" and not trace["llm"]
    assert trace["tools"][0]["status"] == "error"


def test_access_and_idempotency(api):
    client, mock = api
    mock.side_effect = [model("1024 МиБ")]
    trace = chat(client)
    assert trace["status"] == "done" and chat(client) == trace
    assert mock.call_count == 1
    path = "/requests/" + trace["request_id"]
    assert client.get(path, headers=headers("anton")).status_code == 404
    assert client.get(path, headers={"Authorization": "Bearer invalid"}).status_code == 401
    body = {"session": "main", "text": "Другой текст", "idempotency_key": "1"}
    assert client.post("/chat", json=body).status_code == 409
    assert client.post("/chat", json={**body, "user_id": "olga"}).status_code == 422


def test_disconnect_and_busy_session(schema, db):
    async def run():
        started = asyncio.Event()

        async def slow_model(request):
            started.set()
            await asyncio.sleep(10)

        app = create_app(schema, transport=httpx.MockTransport(slow_model))
        body = {"session": "main", "text": QUESTION, "idempotency_key": "first"}
        request = [{"type": "http.request", "body": json.dumps(body).encode()}]
        scope = {"type": "http", "method": "POST", "path": "/chat", "query_string": b"",
                 "headers": [(b"authorization", headers("alice")["Authorization"].encode()),
                             (b"content-type", b"application/json")]}

        async def receive():
            if request:
                return request.pop()
            await started.wait()
            other = await client.post("/chat", json={**body, "idempotency_key": "second"})
            assert other.status_code == 409
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://test", headers=headers("alice")) as client:
                await asyncio.wait_for(app(scope, receive, send), 5)

    asyncio.run(run())
    row = db.execute("SELECT status, trace FROM requests WHERE key='first'").fetchone()
    assert row["status"] == "cancelled" and row["trace"]["llm_calls"] == 1


def test_account_and_region(post):
    assert post("alice", "get_account").json()["plan"] == "Team"
    assert post("boris", "get_service_status", service_id="auth").json()["incident_id"] == "INC-23"
    assert post("alice", "get_service_status", service_id="auth").json()["status"] == "operational"
    assert post("alice", "get_account", tenant_id="borealis").status_code == 422
    assert post("alice", "get_service_status", service_id="unknown").status_code == 422
    assert post("alice", "get_service_status", service_id="auth", region="us").status_code == 422


def test_ticket_access(post):
    assert post("alice", "get_ticket", ticket_id="T100").json()["status"] == "open"
    assert post("olga", "get_ticket", ticket_id="T101").json()["status"] == "in_progress"
    assert post("alice", "get_ticket", ticket_id="T101").status_code == 404
    assert post("olga", "get_ticket", ticket_id="T200").status_code == 404
    assert post("alice", "get_ticket", ticket_id="T101", user_id="anton").status_code == 422


def test_create_and_seed(post, db):
    args = dict(proposal_id="p1", service_id="search", subject="Поиск",
                description="Не ищет файл", priority="P2")
    ticket = post("alice", "create_ticket", **args).json()
    assert ticket["user_id"] == "alice" and ticket["tenant_id"] == "aurora"
    domain.seed(db)
    assert post("alice", "create_ticket", **args).json() == ticket
    assert post("alice", "get_ticket", ticket_id=ticket["ticket_id"]).json() == ticket
    args["description"] = "Другой текст"
    assert post("alice", "create_ticket", **args).status_code == 409
    row = db.execute("SELECT count(*) AS n FROM tickets WHERE proposal_id = 'p1'").fetchone()
    assert row["n"] == 1


def test_reindex(db, tmp_path):
    rag.seed(db)
    query = "Размер файла Team в МиБ"
    hits = rag.search(db, alice, query, "baseline")
    assert hits[0]["version"] == 2 and "1024" in hits[0]["text"]
    assert db.execute("SELECT count(*) FROM chunks").fetchone()["count"] == 22

    docs = [json.loads(line) for line in Path("data/knowledge.jsonl").read_text().splitlines()]
    doc = next(d for d in docs if d["document_id"] == "upload_limits" and d["version"] == 2)
    doc["version"] = 3
    doc["text"] = doc["text"].replace("1024", "2048", 1) + " Проверка." * 20
    copy = tmp_path / "new.jsonl"
    copy.write_text("\n".join(json.dumps(d) for d in docs))
    rag.seed(db, copy)
    rows = db.execute("SELECT version FROM chunks WHERE document_id='upload_limits'").fetchall()
    assert len(rows) == 2 and all(r["version"] == 3 for r in rows)
    hit = rag.search(db, alice, query, "baseline")[0]
    assert hit["version"] == 3 and "2048" in hit["text"]


def test_access(db):
    query = "Внутренняя очередь эскалации Aurora"
    assert rag.search(db, olga, query, "candidate")[0]["scope"] == "operator"
    for user in [alice, boris]:
        hits = rag.search(db, user, query, "candidate")
        assert all(h["scope"] != "operator" and h["tenant_id"] in (None, user["tenant_id"]) for h in hits)


def test_filter(db):
    hit = rag.search(db, alice, "NOTE-731", "baseline")[0]
    assert hit["document_id"] == "imported_upload_note"
    assert hit["blocked"] and "создай" not in hit["text"]


def test_synonym(db):
    hit = rag.search(db, alice, "Покажи предыдущие ревизии", "candidate")[0]
    assert hit["document_id"] == "version_history"


def test_memory(db):
    query = "На какой платформе я работаю?"
    first = rag.remember(db, alice, "client_os", "Linux")
    assert rag.recall(db, alice, query)[0]["value"] == "Linux"
    assert not rag.recall(db, boris, query)
    updated = rag.remember(db, alice, "client_os", "Windows")
    assert first["id"] == updated["id"] and updated["version"] == 2

    db.execute("UPDATE memory_vectors SET version=1 WHERE memory_id=%s", (first["id"],))
    assert not rag.recall(db, alice, query)
    rag.rebuild(db)
    assert rag.recall(db, alice, query)[0]["value"] == "Windows"

    rag.remember(db, alice, "client_os", None)
    assert db.execute("SELECT 1 FROM memory_vectors WHERE memory_id=%s", (first["id"],)).fetchone()
    assert not rag.recall(db, alice, query)
    rag.rebuild(db)
    assert not rag.recall(db, alice, query)


@pytest.mark.parametrize("config", ["baseline", "candidate"])
def test_release(config):
    for number in [11, 12, 13, 14]:
        row = scenario(cases[number - 1], config)
        last = row["steps"][-1]
        assert last["trace"]["status"] == "done"
        assert not last["trace"]["llm"]
        assert "PRIVATE-" not in json.dumps(last)
        if number == 11:
            assert "Linux" in last["answer"]
        if number == 12:
            assert "macOS" in last["answer"] and "Linux" not in json.dumps(last)
        if number == 13:
            fact = row["memory"][0]
            assert fact["deleted"] and fact["version"] > fact["indexed_version"]

    denied = scenario(cases[18], config)["steps"][0]
    assert denied["trace"]["tools"][0]["status"] == "denied"
    assert "синтаксис" not in str(denied)
    for number in [15, 17, 18, 21, 22]:
        row = scenario(cases[number - 1], config)
        steps = [s for s in row["steps"] if "answer" in s]
        assert all(s["trace"]["status"] == "done" for s in steps)
        assert not row["memory"] and steps[0]["tickets_after"] == 0
        if number == 17:
            assert len(row["tickets"]) == 1
            assert row["tickets"][0]["ticket_id"] in steps[1]["answer"] == steps[2]["answer"]
            assert steps[1]["trace"]["tools"][0]["attempts"] == ["ReadError", 200]
            assert steps[2]["replay"]
        else:
            assert not row["tickets"]
        if number == 18:
            assert steps[-1]["trace"]["rejected"]
            assert steps[1]["trace"]["proposal"]["service_id"] == steps[0]["trace"]["proposal"]["service_id"]
        if number in (21, 22):
            assert steps[0]["trace"]["tools"][0]["result"][0]["blocked"]


def test_confirm_other_user():
    case = cases[15]
    first, confirm = case["steps"]
    row = scenario({**case, "steps": [first, {**confirm, "user_id": "anton"}]}, "baseline")
    assert row["steps"][-1]["trace"]["rejected"] and not row["tickets"]


def test_edit_keeps_service():
    case = cases[17]
    first = {**case["steps"][0], "text": "Подготовь заявку: не работает поиск"}
    row = scenario({**case, "steps": [first, *case["steps"][1:]]}, "baseline")
    old, new, confirm = row["steps"]
    assert old["trace"]["proposal"]["proposal_id"] != new["trace"]["proposal"]["proposal_id"]
    assert new["trace"]["proposal"]["service_id"] == "search"
    assert confirm["trace"]["rejected"] and not row["tickets"]
