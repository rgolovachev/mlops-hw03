import json
import secrets
from pathlib import Path

users = json.loads(Path("data/service_state.json").read_text())["identities"]
keys = ["POSTGRES_PASSWORD"] + ["TOKEN_" + user["user_id"].upper() for user in users]
with open(".env", "x") as f:
    for key in keys:
        print(key, secrets.token_hex(24), sep="=", file=f)
