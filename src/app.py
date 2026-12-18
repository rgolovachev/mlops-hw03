import asyncio
import json
import os
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

import httpx
import psycopg
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from psycopg.types.json import Jsonb
from pydantic import Field

import config as cfg
import rag
from agent import answer
from common import auth, connect, init, token, users
from domain import Args
from llm import Limit, elapsed


class Message(Args):
    session: str = Field(min_length=1, max_length=80)
    idempotency_key: str = Field(min_length=1, max_length=128)
    text: str | None = Field(default=None, min_length=1, max_length=800)
    proposal_id: str | None = Field(default=None, min_length=1, max_length=128)


class Memory(Args):
    value: str = Field(min_length=1, max_length=300)


def event(name, value):
    return f"event: {name}\ndata: {json.dumps(value, ensure_ascii=False)}\n\n"


def summary(trace):
    fields = ("request_id", "config", "status", "input_tokens", "output_tokens",
              "llm_calls", "ttft_ms", "duration_ms")
    return {key: trace.get(key) for key in fields}


def replay(row):
    trace = row["trace"]
    yield event("start", {"request_id": row["id"], "replay": True})
    yield event("text", row["answer"])
    if row["proposal"]:
        yield event("proposal", row["proposal"])
    yield event("done", summary(trace))


def save(db, user, body, trace, text, start):
    trace["duration_ms"] = elapsed(start)
    trace["answer"] = text
    trace["llm_calls"] = len(trace["llm"])
    for key in ("input_tokens", "output_tokens"):
        trace[key] = sum(call[key] or 0 for call in trace["llm"])
    proposal = trace.get("proposal") if trace["status"] == "done" else None
    with db.transaction():
        if proposal:
            db.execute("""
                INSERT INTO drafts VALUES (%s,%s,%s)
                ON CONFLICT (user_id, session) DO UPDATE SET body=excluded.body
            """, (user["user_id"], body.session, Jsonb(proposal)))
        db.execute("""
            UPDATE requests SET status=%s, answer=%s, trace=%s, proposal=%s WHERE id=%s
        """, (trace["status"], text, Jsonb(trace), Jsonb(proposal), trace["request_id"]))


async def stream(app, db, body, user, rid, start):
    trace = dict(request_id=rid, config=app.state.config, tools=[], llm=[], status="cancelled",
                 question=body.text, ttft_ms=None, index=rag.INDEX_VERSION,
                 filters={"status": "current", **user})
    text = ""
    try:
        yield event("start", {"request_id": rid})
        async with asyncio.timeout(cfg.TIMEOUT - (perf_counter() - start)), app.state.slots:
            trace["queue_ms"] = elapsed(start)
            async for piece in answer(app.state.client, db, trace, user, app.state.schema, body):
                if piece.strip() and trace["ttft_ms"] is None:
                    trace["ttft_ms"] = elapsed(start)
                text += piece
                yield event("text", piece)
            trace["status"] = "done"
    except Limit as error:
        trace.update(status="limit", error=str(error))
    except (TimeoutError, httpx.HTTPError, psycopg.Error, ValueError, KeyError) as error:
        trace.update(status="error", error=type(error).__name__)
    finally:
        try:
            save(db, user, body, trace, text, start)
        finally:
            db.close()
    if trace["status"] != "done":
        yield event("error", {"reason": trace["error"]})
    elif "proposal" in trace:
        yield event("proposal", trace["proposal"])
    yield event("done", summary(trace))


def create_app(schema="public", config="baseline", transport=None):
    if config not in ("baseline", "candidate"):
        raise ValueError(config)

    @asynccontextmanager
    async def lifespan(app):
        with connect(schema) as db:
            init(db)
            db.execute("UPDATE requests SET status='cancelled' WHERE status='running'")
        async with httpx.AsyncClient(transport=transport) as client:
            app.state.client = client
            app.state.slots = asyncio.Semaphore(cfg.PARALLEL)
            yield

    app = FastAPI(lifespan=lifespan)
    app.state.schema = schema
    app.state.config = config

    @app.get("/ready")
    def ready():
        with connect(schema) as db:
            row = db.execute("SELECT vector_dims('[1]'::vector) AS vector, count(*) AS chunks FROM chunks").fetchone()
        return {"config": config, **row}

    @app.put("/memory/{key}")
    def remember(key: str, data: Memory, user=Depends(auth)):
        if any(token(person["user_id"]) in key + data.value for person in users):
            raise HTTPException(422, "Cannot store access tokens in memory")
        with connect(schema) as db:
            return rag.remember(db, user, key, data.value)

    @app.delete("/memory/{key}")
    def forget(key: str, user=Depends(auth)):
        with connect(schema) as db:
            return rag.remember(db, user, key, None)

    @app.get("/requests/{rid}")
    def request_info(rid: str, user=Depends(auth)):
        with connect(schema) as db:
            row = db.execute("""
                SELECT id, session, status, answer, config, trace FROM requests
                WHERE id=%s AND user_id=%s
            """, (rid, user["user_id"])).fetchone()
        if not row:
            raise HTTPException(404)
        return row

    @app.post("/chat")
    async def chat(body: Message, user=Depends(auth)):
        start = perf_counter()
        if bool(body.text) == bool(body.proposal_id):
            raise HTTPException(422, "Provide either text or a confirmation, but not both")
        if body.text:
            for identity in users:
                body.text = body.text.replace(token(identity["user_id"]), "[redacted]")
        if app.state.slots.locked():
            raise HTTPException(429, "Too many concurrent requests")
        rid = uuid4().hex
        db = connect(schema)
        try:
            row = db.execute("""
                INSERT INTO requests (id,user_id,session,key,question,confirmation,config,status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,'running') ON CONFLICT DO NOTHING RETURNING id
            """, (rid, user["user_id"], body.session, body.idempotency_key, body.text, body.proposal_id, config)).fetchone()
            if row:
                return StreamingResponse(stream(app, db, body, user, rid, start), media_type="text/event-stream")
            old = db.execute("SELECT * FROM requests WHERE user_id=%s AND key=%s",
                             (user["user_id"], body.idempotency_key)).fetchone()
        except Exception:
            db.close()
            raise
        db.close()
        if not old or old["status"] == "running":
            raise HTTPException(409, "Another request is running in this session")
        if (old["session"], old["question"], old["confirmation"]) != (body.session, body.text, body.proposal_id):
            raise HTTPException(409, "Idempotency key already used with different data")
        if old["status"] != "done":
            raise HTTPException(409, "Incomplete response. Retry with a new idempotency key")
        return StreamingResponse(replay(old), media_type="text/event-stream")

    return app


app = create_app(config=os.getenv("CONFIG", "baseline"))
