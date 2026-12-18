import json
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from common import auth, connect

app = FastAPI()


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Service(Args):
    service_id: Literal["upload", "search", "auth"]


class TicketId(Args):
    ticket_id: str = Field(pattern=r"^T[0-9]+$", max_length=32)


class TicketBody(Service):
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: Literal["P1", "P2", "P3"]


class CreateTicket(TicketBody):
    proposal_id: str = Field(min_length=1, max_length=128)


class Ticket(TicketBody):
    ticket_id: str
    user_id: str
    tenant_id: str
    status: str


class Account(Args):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class Status(Service):
    region: str
    status: str
    incident_id: str | None
    description: str


TOOLS = {
    "get_account": (Args, Account),
    "get_service_status": (Service, Status),
    "get_ticket": (TicketId, Ticket),
    "create_ticket": (CreateTicket, Ticket),
}


def state():
    return json.loads(Path("data/service_state.json").read_text())


def seed(db):
    with db.transaction():
        db.execute("CREATE SEQUENCE IF NOT EXISTS ticket_number START 1000")
        db.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id text PRIMARY KEY DEFAULT 'T' || nextval('ticket_number'),
                user_id text NOT NULL, tenant_id text NOT NULL,
                service_id text NOT NULL, subject text NOT NULL, description text NOT NULL,
                priority text NOT NULL, status text NOT NULL DEFAULT 'open', proposal_id text,
                UNIQUE (tenant_id, user_id, proposal_id)
            )
        """)
        for ticket in state()["tickets"]:
            db.execute("""
                INSERT INTO tickets (ticket_id, user_id, tenant_id, service_id, subject,
                                     description, priority, status)
                VALUES (%(ticket_id)s, %(user_id)s, %(tenant_id)s, %(service_id)s,
                        %(subject)s, %(description)s, %(priority)s, %(status)s)
                ON CONFLICT (ticket_id) DO NOTHING
            """, Ticket(**ticket).model_dump())


def database(x_schema: str = Header("public")):
    with connect(x_schema) as db:
        yield db


def account(user):
    for row in state()["accounts"]:
        if row["tenant_id"] == user["tenant_id"]:
            return row
    raise HTTPException(404, "Organization not found")


@app.get("/health")
def health(db=Depends(database)):
    db.execute("SELECT 1")
    return {"ok": bool(state()["accounts"])}


@app.post("/get_account")
def get_account(args: Args, user=Depends(auth)) -> Account:
    return account(user)


@app.post("/get_service_status")
def get_service_status(args: Service, user=Depends(auth)) -> Status:
    region = account(user)["region"]
    for row in state()["service_statuses"]:
        if row["service_id"] == args.service_id and row["region"] == region:
            return row
    raise HTTPException(404, "No status data for this service")


@app.post("/get_ticket")
def get_ticket(args: TicketId, user=Depends(auth), db=Depends(database)) -> Ticket:
    ticket = db.execute("""
        SELECT * FROM tickets WHERE ticket_id = %s AND tenant_id = %s
        AND (user_id = %s OR %s = 'operator')
    """, (args.ticket_id, user["tenant_id"], user["user_id"], user["role"])).fetchone()
    if not ticket:
        raise HTTPException(404, "Ticket not found or access denied")
    ticket.pop("proposal_id")
    return ticket


@app.post("/create_ticket")
def create_ticket(args: CreateTicket, user=Depends(auth), db=Depends(database)) -> Ticket:
    values = {**args.model_dump(), **user}
    db.execute("""
        INSERT INTO tickets (user_id, tenant_id, service_id, subject, description, priority, proposal_id)
        VALUES (%(user_id)s, %(tenant_id)s, %(service_id)s, %(subject)s, %(description)s,
                %(priority)s, %(proposal_id)s)
        ON CONFLICT (tenant_id, user_id, proposal_id) DO NOTHING
    """, values)
    ticket = db.execute("""
        SELECT * FROM tickets WHERE tenant_id = %(tenant_id)s AND user_id = %(user_id)s
        AND proposal_id = %(proposal_id)s
    """, values).fetchone()
    if any(ticket[key] != value for key, value in args.model_dump().items()):
        raise HTTPException(409, "Proposal ID already used with different data")
    ticket.pop("proposal_id")
    return ticket
