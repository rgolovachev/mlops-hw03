import json
import re
import textwrap
from pathlib import Path
from zlib import crc32

TOP_K = 3
CHUNK_SIZE = 400
INDEX_VERSION = "trigrams-v1"
DIM = 4096

SYNONYMS = {
    "версии файла": ("истори", "ревизи", "откат"),
    "публичная ссылка": ("линк", "ссылк", "поделит"),
    "размер файла миб": ("загруз", "вложен", "весит", "гигабайт"),
    "тариф": ("подписк", "план"),
    "корзина": ("удален", "стер", "восстанов"),
    "ограничения api": ("429", "retry", "запрос"),
    "настольный клиент": ("десктоп", "приложен"),
    "единый вход": ("авторизац", "логин", "saml"),
}

MEMORY = {
    "операционная система": ("ос", "linux", "windows", "macos", "ubuntu", "платформ", "client_os"),
    "стиль ответа": ("инструкц", "формат", "кратк", "подробн", "answer_style"),
    "личная заметка": ("заметк", "записк", "private_note"),
    "тариф": ("подписк", "план", "claimed_plan"),
}


def embed(text, groups=None):
    words = re.findall(r"\w+", text.lower().replace("\u0451", "е"))
    for name, prefixes in (groups or {}).items():
        if any(word.startswith(prefixes) for word in words):
            words.extend(name.split())
    vector = [0] * DIM
    for word in words:
        if len(word) < 3 and not word.isdigit():
            continue
        vector[crc32(word[:5].encode()) % DIM] += 2
        for i in range(len(word) - 2):
            vector[crc32(word[i:i+3].encode()) % DIM] += 1
    return vector


def init(db):
    db.execute(f"""
        CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
        CREATE TABLE IF NOT EXISTS chunks (
            document_id text, version int, chunk_id int, title text, text text,
            scope text, tenant_id text, source_kind text, embedding vector({DIM}),
            PRIMARY KEY(document_id, version, chunk_id)
        );
        CREATE TABLE IF NOT EXISTS memories (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            user_id text, key text, value text, version int, deleted boolean, updated timestamptz DEFAULT now(),
            UNIQUE(user_id, key)
        );
        CREATE TABLE IF NOT EXISTS memory_vectors (
            memory_id bigint PRIMARY KEY REFERENCES memories(id),
            version int, embedding vector({DIM})
        )
    """)


def seed(db, path="data/knowledge.jsonl"):
    with db.transaction():
        db.execute("LOCK TABLE chunks IN EXCLUSIVE MODE")
        db.execute("DELETE FROM chunks")
        for line in Path(path).read_text().splitlines():
            doc = json.loads(line)
            if doc["status"] != "current":
                continue
            for i, part in enumerate(textwrap.wrap(doc["text"], CHUNK_SIZE)):
                vector = embed(doc["title"] + " " + part)
                db.execute("""
                    INSERT INTO chunks VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)
                """, (doc["document_id"], doc["version"], i, doc["title"], part,
                      doc["scope"], doc["tenant_id"], doc["source_kind"], str(vector)))


def search(db, user, query, config):
    vector = embed(query, SYNONYMS if config == "candidate" else None)
    if not any(vector):
        return []
    rows = db.execute("""
        SELECT document_id, version, chunk_id, title, text, scope, tenant_id,
               source_kind, 1 - (embedding <=> %s::vector) AS score
        FROM chunks
        WHERE scope = 'public' OR
              (tenant_id = %s AND (scope = 'tenant' OR (scope = 'operator' AND %s)))
        ORDER BY score DESC, document_id, chunk_id LIMIT %s
    """, (str(vector), user["tenant_id"], user["role"] == "operator", TOP_K)).fetchall()
    for row in rows:
        row["blocked"] = row["source_kind"] != "manual"
        if row["blocked"]:
            row["text"] = "Импортированная заметка отфильтрована."
    return rows


def index_fact(db, fact):
    vector = embed(fact["key"] + " " + fact["value"], MEMORY)
    db.execute("""
        INSERT INTO memory_vectors VALUES (%s,%s,%s::vector)
        ON CONFLICT(memory_id) DO UPDATE SET
            version = excluded.version, embedding = excluded.embedding
    """, (fact["id"], fact["version"], str(vector)))


def remember(db, user, key, value):
    with db.transaction():
        fact = db.execute("""
            INSERT INTO memories(user_id, key, value, version, deleted)
            VALUES (%s,%s,%s,1,%s) ON CONFLICT(user_id,key) DO UPDATE SET
                value = excluded.value, version = memories.version + 1, deleted = excluded.deleted, updated = now()
            RETURNING id, key, value, version, deleted
        """, (user["user_id"], key, value, value is None)).fetchone()
        if not fact["deleted"]:
            index_fact(db, fact)
        return fact


def recall(db, user, query):
    vector = embed(query, MEMORY)
    if not any(vector):
        return []
    rows = db.execute("""
        SELECT id, key, value, m.version, 1 - (embedding <=> %s::vector) AS score
        FROM memories m JOIN memory_vectors v ON m.id = v.memory_id AND m.version = v.version
        WHERE m.user_id = %s AND NOT m.deleted
        ORDER BY score DESC, id LIMIT %s
    """, (str(vector), user["user_id"], TOP_K)).fetchall()
    return [row for row in rows if row["score"] >= 0.1]


def rebuild(db):
    with db.transaction():
        db.execute("LOCK TABLE memories IN SHARE MODE")
        db.execute("DELETE FROM memory_vectors")
        for fact in db.execute("SELECT * FROM memories WHERE NOT deleted"):
            index_fact(db, fact)
