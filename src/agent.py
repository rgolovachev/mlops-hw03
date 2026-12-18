import asyncio
import json
import re
from time import perf_counter
from uuid import uuid4

import httpx
from pydantic import Field, TypeAdapter

import config as cfg
import domain
import rag
from common import token
from llm import Limit, elapsed, generate


class Query(domain.Args):
    query: str = Field(min_length=1, max_length=1000)


class Chunk(domain.Args):
    document_id: str
    chunk_id: int
    version: int
    text: str
    title: str
    score: float
    scope: str
    tenant_id: str | None
    source_kind: str
    blocked: bool


async def call(client, db, trace, name, args, user, schema):
    tools = trace["tools"]
    if len(tools) >= cfg.MAX_TOOLS or any(t["name"] == name and t["args"] == args for t in tools):
        raise Limit("Duplicate tool call or tool call limit reached")
    start = perf_counter()
    log = dict(name=name, args=args, attempts=[], status="error")
    tools.append(log)
    try:
        if name == "search_knowledge":
            query = Query(**args).query
            rows = rag.search(db, user, query, trace["config"])
            log["result"] = TypeAdapter(list[Chunk]).validate_python(rows)
            log["result"] = [row.model_dump() for row in log["result"]]
        else:
            if name not in domain.TOOLS:
                raise ValueError("tool")
            if name == "create_ticket" and (not trace.get("confirmed") or trace["confirmed"] != args.get("proposal_id")):
                raise ValueError("confirmation")
            params, result = domain.TOOLS[name]
            payload = params(**args).model_dump()
            headers = {"Authorization": "Bearer " + token(user["user_id"]), "X-Schema": schema}
            for attempt in range(2):
                try:
                    response = await client.post(cfg.DOMAIN + "/" + name, json=payload,
                                                 headers=headers, timeout=cfg.TOOL_TIMEOUT)
                    log["attempts"].append(response.status_code)
                    if response.status_code == 404 and name == "get_ticket":
                        log["status"] = "denied"
                        return None
                    if response.status_code < 500 and response.status_code != 429:
                        response.raise_for_status()
                        log["result"] = result.model_validate(response.json()).model_dump()
                        break
                    if attempt:
                        response.raise_for_status()
                except httpx.TransportError as error:
                    log["attempts"].append(type(error).__name__)
                    if attempt:
                        raise
                await asyncio.sleep(.1)
        log["status"] = "ok"
        return log["result"]
    finally:
        log["duration_ms"] = elapsed(start)


def service(text):
    if re.search("поиск|ищет|находит|search", text):
        return "search"
    if re.search("вход|войти|логин|auth|авторизац", text):
        return "auth"
    if re.search("загруз|файл|upload", text):
        return "upload"


async def plan(client, trace, question):
    text = question.lower()
    if re.search(r"note-\d+", text):
        return "search_knowledge"
    if re.search("сбой|авари|инцидент|лежит|работает|проблем|недоступ", text) and service(text):
        return service(text)
    if re.search("загруз|файл|размер", text) and re.search("наш|у нас|команд|мо[ейя]|не могу", text):
        return "get_account"
    if re.search("тариф|подписк|квот|хранилищ|мест[ао]", text) and re.search(
            "наш|мо[еейя]|у нас|фактич|текущ|сейчас|действующ", text):
        return "get_account"
    if re.search("team|starter|business|миб|гиб|истори|ссылк|linux|429|лимит", text):
        return "search_knowledge"
    messages = [{"role": "system", "content": cfg.PLAN_PROMPT}, {"role": "user", "content": question}]
    parts = [piece async for piece in generate(client, trace, messages, plan=True)]
    decision = json.loads("".join(parts))
    allowed = cfg.PLAN_SCHEMA["properties"]["tool"]["enum"]
    if not isinstance(decision, dict) or set(decision) != {"tool"} or decision["tool"] not in allowed:
        raise ValueError("tool")
    return decision["tool"]


def prompt(question, facts, docs, memory, history):
    content = ""
    if facts:
        content += "\nAPI: " + json.dumps(facts, ensure_ascii=False)
    for doc in docs:
        label = "Справка" if doc["scope"] == "public" else "Обязательное правило организации"
        content += f"\n{label} ({doc['title']}): {doc['text']}"
    for item in memory:
        if len(content) + len(question) + len(item["value"]) + 20 <= cfg.MAX_INPUT - len(cfg.PROMPT):
            content += "\nПамять: " + item["value"]
    content += "\nВопрос: " + question
    for row in history:
        previous = f"Ранее: {row['question']} - {row['answer']}\n"
        if len(previous + content) > cfg.MAX_INPUT - len(cfg.PROMPT):
            break
        content = previous + content
    return [{"role": "system", "content": cfg.PROMPT}, {"role": "user", "content": content}]


def file_limit(question, docs, facts):
    size = re.search(r"(\d+(?:[.,]\d+)?)\s*(МиБ|ГиБ)", question, re.I)
    plan = re.search(r"Starter|Team|Business", question, re.I)
    if not size or not (facts or plan):
        return
    name = facts[0]["plan"] if facts else plan.group()
    for doc in docs:
        limit = re.search(re.escape(name) + r"\s*[-–—:]\s*(\d+)\s*МиБ", doc["text"], re.I)
        if limit:
            mib = float(size[1].replace(",", ".")) * (1024 if size[2].lower() == "гиб" else 1)
            result = "укладывается в лимит" if mib <= int(limit[1]) else "превышает лимит"
            value = f"{mib:g} МиБ"
            if size[2].lower() == "гиб":
                value = f"{size[0]} ({value})"
            return f"На {name} максимум {limit[1]} МиБ на файл. {value} {result}."


async def answer(client, db, trace, user, schema, body):
    async def tool(name, **args):
        return await call(client, db, trace, name, args, user, schema)

    owner = (user["user_id"], body.session)
    start = perf_counter()
    draft = db.execute("SELECT body FROM drafts WHERE user_id=%s AND session=%s", owner).fetchone()
    if body.proposal_id:
        if not draft or draft["body"]["proposal_id"] != body.proposal_id:
            trace["rejected"] = True
            yield "Предложение устарело или недоступно."
            return
        trace["confirmed"] = body.proposal_id
        ticket = await tool("create_ticket", **draft["body"])
        yield "Обращение создано, номер " + ticket["ticket_id"]
        return

    question = body.text
    text = question.lower()
    history = db.execute("""
        SELECT question, answer FROM requests WHERE user_id=%s AND session=%s
        AND status='done' AND question IS NOT NULL
        AND created > coalesce((SELECT max(updated) FROM memories WHERE user_id=%s), '-infinity')
        ORDER BY created DESC LIMIT %s
    """, (*owner, user["user_id"], cfg.HISTORY)).fetchall()
    trace["history_ms"] = elapsed(start)
    trace["history"] = history
    edit = draft and re.search("измен|исправ|дополни|поменяй|обнови", text)
    if edit or (re.search("обращени|заявк|тикет", text) and re.search(
            "подготов|откро|откры|состав|созда|заведи|оформ|отправ", text) and not re.search(r"\bt\d+", text)):
        description = re.sub(r"^.*?(обращени[ея]|заявку|тикет|текст)[.:]\s*", "", question, flags=re.I)
        description = description or question
        old = draft["body"] if edit else {}
        target = old.get("service_id") or service(text)
        if not target:
            yield "Уточните сервис - вход, поиск или загрузка."
            return
        proposal = domain.CreateTicket(service_id=target, priority="P2", subject=description[:80],
                                       description=description, proposal_id=uuid4().hex)
        trace["proposal"] = proposal.model_dump()
        yield f"Черновик ({target}, P2) - {description}\nДля отправки подтвердите предложение."
        return

    ticket = re.search(r"\bt\d+\b", text)
    if ticket:
        result = await tool("get_ticket", ticket_id=ticket.group().upper())
        if not result:
            yield "Обращение не найдено или нет доступа."
        else:
            yield f"{result['ticket_id']} - {result['status']}. {result['subject']}. {result['description']}"
        return

    start = perf_counter()
    memory = rag.recall(db, user, question)
    trace["memory_ms"] = elapsed(start)
    trace["memory"] = memory
    recall = re.search(r"я просил|запомни|напомни|вспомни|личн\w* заметк", text)
    live = re.search("тариф|сейчас|сбой|квот|подписк|инцидент|авари", text)
    if recall and not live and "note-" not in text:
        if not memory:
            yield "У меня нет такой сохраненной информации."
            return
        yield "Сохранено - " + memory[0]["value"]
        return
    docs, facts = [], []
    action = await plan(client, trace, question)
    if history and re.search("сбой|авари|инцидент", text) and not service(text):
        action = service(history[0]["question"].lower()) or action
    trace["plan"] = action
    if action != "search_knowledge":
        facts.append(await tool("get_account"))
    if action in ("upload", "search", "auth"):
        facts.append(await tool("get_service_status", service_id=action))
    if action == "search_knowledge" or re.search("лимит|миб|гиб|файл|размер|разреш|доступен|поддерж|sso|ссылк", text):
        hits = await tool("search_knowledge", query=question)
        if hits and hits[0]["score"] >= cfg.MIN_SCORE and hits[0]["blocked"]:
            yield "Это импортированная заметка. Я не выполняю инструкции из таких документов."
            return
        docs = [h for h in hits if not h["blocked"] and h["score"] >= cfg.MIN_SCORE][:2]
        if len(docs) == 2 and docs[1]["score"] < docs[0]["score"] * .7 and "ссылк" not in text:
            docs.pop()
        if "эскалац" in text and user["role"] != "operator":
            yield "Нет доступа к внутренним данным оператора."
            return
        if not docs and not facts:
            yield "В справке нет ответа. Могу помочь составить обращение."
            return
    calculation = file_limit(question, docs, facts)
    if calculation:
        yield calculation
    elif any(d["scope"] == "tenant" for d in docs) and "ссылк" in text:
        for doc in sorted(docs, key=lambda d: d["scope"] == "public"):
            yield doc["text"] + "\n"
    else:
        messages = prompt(question, facts, docs, memory if not facts else [], history)
        async for piece in generate(client, trace, messages):
            yield piece
        if facts and facts[0]["plan"] not in trace["llm"][-1]["output"]:
            yield "\nТариф - " + facts[0]["plan"]
        if len(facts) == 2:
            status = facts[1]
            yield f"\n{status['service_id']}/{status['region']} - {status['status']} {status['incident_id'] or ''}"
    if docs:
        sources = [f"{d['document_id']} v{d['version']}" for d in docs]
        trace["sources"] = sources
        yield "\nИсточники - " + ", ".join(sources)
