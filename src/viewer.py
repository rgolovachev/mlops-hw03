import json
from html import escape
from urllib.parse import quote

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPBasic

from common import auth, connect

app = FastAPI(openapi_url=None)


def owner(credentials=Depends(HTTPBasic())):
    try:
        user = auth("Bearer " + credentials.password)
        if credentials.username == user["user_id"]:
            return user["user_id"]
    except HTTPException:
        pass
    raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Basic"})


def page(rows, details=False):
    html = """
        <!doctype html><meta charset="utf-8"><title>Трассы NimbusDesk</title>
        <style>
        body { margin: 2rem; font: 15px system-ui; color: #172539 }
        table { border-collapse: collapse }
        th, td { padding: .5rem; border-bottom: 1px solid #ddd; text-align: left }
        pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f3f6fa; padding: 1rem }
        </style>
        <h2><a href="/">Трассы NimbusDesk</a></h2>
        <table><tr><th>Запрос</th><th>Время</th><th>Диалог</th><th>Версия</th>
        <th>Статус</th><th>TTFT, мс</th><th>Всего, мс</th><th>Вызовы LLM</th>
        <th>Вход</th><th>Выход</th></tr>
    """
    for row in rows:
        trace = row["trace"] or {}
        html += f'<tr><td><a href="/{quote(row["id"], safe="")}">{escape(row["id"])}</a></td>'
        values = [row["created"].isoformat(timespec="seconds"), row["session"], row["config"], row["status"]]
        for key in ("ttft_ms", "duration_ms", "llm_calls", "input_tokens", "output_tokens"):
            values.append(trace.get(key))
        for value in values:
            html += "<td>" + escape(str(value) if value is not None else "-") + "</td>"
        html += "</tr>"
    html += "</table>"
    if details:
        data = json.dumps(rows[0]["trace"] or {}, ensure_ascii=False, indent=2)
        html += "<pre>" + escape(data) + "</pre>"
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/ready")
def ready():
    with connect() as db:
        db.execute("SELECT 1")
    return {"ok": True}


@app.get("/")
def recent(user=Depends(owner)):
    with connect() as db:
        rows = db.execute("""
            SELECT id, created, session, config, status, trace FROM requests
            WHERE user_id = %s ORDER BY created DESC LIMIT 100
        """, (user,)).fetchall()
    return page(rows)


@app.get("/{request_id}")
def detail(request_id: str, user=Depends(owner)):
    with connect() as db:
        row = db.execute("""
            SELECT id, created, session, config, status, trace FROM requests
            WHERE user_id = %s AND id = %s
        """, (user, request_id)).fetchone()
    if not row:
        raise HTTPException(404, "Request not found")
    return page([row], details=True)
