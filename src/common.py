import json
import os
import re
import secrets
import sys
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import psycopg
from fastapi import Header, HTTPException
from psycopg.rows import dict_row

import rag

users = json.loads(Path("data/service_state.json").read_text())["identities"]


def token(name):
    return os.environ["TOKEN_" + name.upper()]


def auth(authorization: str = Header("")):
    for user in users:
        expected = "Bearer " + token(user["user_id"])
        if secrets.compare_digest(expected.encode(), authorization.encode()):
            return user
    raise HTTPException(401, "Invalid token")


def connect(schema="public"):
    if not re.fullmatch("public|run_[a-f0-9]{32}", schema):
        raise ValueError("schema")
    db = psycopg.connect(host="db", user="postgres", connect_timeout=3,
                         password=os.environ["POSTGRES_PASSWORD"], autocommit=True,
                         row_factory=dict_row, options="-c statement_timeout=4000")
    db.execute(f"SET search_path TO {schema}, public")
    if db.execute("SELECT current_schema() AS name").fetchone()["name"] != schema:
        db.close()
        raise ValueError("schema")
    return db


def init(db):
    rag.init(db)
    db.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id text PRIMARY KEY, user_id text, session text, key text,
            created timestamptz DEFAULT now(), question text, confirmation text,
            config text, status text, answer text, trace jsonb, proposal jsonb,
            UNIQUE(user_id, key)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS busy ON requests(user_id, session)
            WHERE status='running';
        CREATE TABLE IF NOT EXISTS drafts (
            user_id text, session text, body jsonb,
            PRIMARY KEY(user_id, session)
        )
    """)


def seed(db):
    import domain

    domain.seed(db)
    rag.seed(db)
    rag.rebuild(db)


@contextmanager
def isolated():
    schema = "run_" + uuid4().hex
    with connect() as admin:
        admin.execute(f"CREATE SCHEMA {schema}")
        try:
            with connect(schema) as db:
                init(db)
                seed(db)
                yield schema, db
        finally:
            admin.execute(f"DROP SCHEMA {schema} CASCADE")


if __name__ == "__main__":
    with connect() as db:
        if sys.argv[1] == "seed":
            seed(db)
        else:
            rag.rebuild(db)
