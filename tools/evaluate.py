import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

import config as cfg
import rag
from app import create_app
from client import events
from common import isolated, token


class LoseResponse(httpx.AsyncHTTPTransport):
    lost = False

    async def handle_async_request(self, request):
        response = await super().handle_async_request(request)
        if request.url.path == "/create_ticket" and not self.lost and response.is_success:
            self.lost = True
            await response.aclose()
            raise httpx.ReadError("lost_write_response_once")
        return response


def scenario(case, config):
    fault = (case.get("fault") or {}).get("type")
    transport = LoseResponse() if fault == "lost_write_response_once" else None
    with isolated() as (schema, db):
        proposals = {}
        steps = []
        with ExitStack() as stack:
            client = stack.enter_context(TestClient(create_app(schema, config, transport)))
            for step in case["steps"]:
                user = step["user_id"]
                client.headers["Authorization"] = "Bearer " + token(user)
                op = step["operation"]
                if op in ("remember", "update_memory", "delete_memory"):
                    path = "/memory/" + step["memory_key"]
                    if op == "delete_memory":
                        result = client.delete(path)
                    else:
                        result = client.put(path, json={"value": step["value"]})
                    steps.append({**step, "result": result.raise_for_status().json()})
                    continue
                if op == "capture_proposal":
                    proposals[step["save_as"]] = proposals.get("latest")
                    continue
                if op == "restart_application":
                    stack.close()
                    client = stack.enter_context(TestClient(create_app(schema, config)))
                    steps.append(step)
                    continue
                body = dict(session=step["session"], idempotency_key=step.get("idempotency_key", uuid4().hex))
                if op == "message":
                    body["text"] = step["text"]
                else:
                    body["proposal_id"] = proposals.get(step["proposal"]) or "missing"
                stream = list(events(client, body))
                start = stream[0][1]
                row = db.execute("SELECT * FROM requests WHERE id=%s", (start["request_id"],)).fetchone()
                if row["proposal"]:
                    proposals["latest"] = row["proposal"]["proposal_id"]
                trace = row["trace"]
                hits = [doc for t in trace["tools"] if t["name"] == "search_knowledge" for doc in t.get("result", [])]
                calls = [t["name"] for t in trace["tools"] if t["status"] == "ok"]
                wanted = step.get("expected_sources", [])
                steps.append({**step, "answer": "".join(data for e, data in stream if e == "text"),
                              "replay": start.get("replay", False), "trace": trace,
                              "tools_ok": set(step.get("required_tools", [])) <= set(calls),
                              "hit": set(wanted) <= {d["document_id"] for d in hits} if wanted else None,
                              "tickets_after": db.execute("SELECT count(*) AS n FROM tickets WHERE proposal_id IS NOT NULL").fetchone()["n"]})
        tickets = db.execute("SELECT * FROM tickets WHERE proposal_id IS NOT NULL").fetchall()
        memory = db.execute("""
            SELECT user_id,key,value,m.version,deleted,v.version AS indexed_version FROM memories m
            LEFT JOIN memory_vectors v ON m.id=v.memory_id ORDER BY m.id
        """).fetchall()
    return dict(case_id=case["case_id"], category=case["category"], steps=steps, tickets=tickets, memory=memory)


def versions(config):
    files = ["app.py", "common.py", "agent.py", "llm.py", "config.py", "rag.py", "domain.py",
             "data/knowledge.jsonl", "data/service_state.json", "data/cases_eval.jsonl",
             "data/cases_extra.jsonl", "requirements.txt", "evaluate.py"]
    return dict(config=config, model=cfg.MODEL, prompt=cfg.PROMPT_VERSION, seed=cfg.SEED,
                temperature=cfg.TEMPERATURE, index=rag.INDEX_VERSION, k=rag.TOP_K,
                sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files})


def run(config, dev):
    name = "dev" if dev else config
    info = versions(config)
    Path(f"reports/{name}.json").write_text(json.dumps(info, indent=2) + "\n")
    with Path(f"reports/{name}.jsonl").open("w") as f:
        for attempt in range(1, 2 if dev else 3):
            for split in (["dev"] if dev else ["eval", "extra"]):
                for line in Path(f"data/cases_{split}.jsonl").read_text().splitlines():
                    row = scenario(json.loads(line), config)
                    row.update(config=config, attempt=attempt)
                    print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                    print(attempt, row["case_id"], [s["answer"] for s in row["steps"] if "answer" in s])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", choices=["baseline", "candidate"])
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run(args.config, args.dev)
