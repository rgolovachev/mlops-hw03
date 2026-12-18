import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from common import token
from config import DOMAIN, LLM


def client(user):
    return httpx.Client(
        base_url=os.getenv("APP_URL", "http://127.0.0.1:8000"),
        headers={"Authorization": "Bearer " + token(user)},
        timeout=300,
    )


def events(api, body):
    with api.stream("POST", "/chat", json=body) as response:
        response.raise_for_status()
        event = ""
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                yield event, json.loads(line[5:])


def send(api, session, line):
    parts = line.split(maxsplit=2)
    if not parts:
        return
    command = parts[0]
    if command in ("/remember", "/forget"):
        if len(parts) != (3 if command == "/remember" else 2):
            raise ValueError("/remember key value or /forget key")
        path = "/memory/" + parts[1]
        if command == "/remember":
            response = api.put(path, json={"value": parts[2]})
        else:
            response = api.delete(path)
        response.raise_for_status()
        print("Done")
        return

    body = {"session": session, "idempotency_key": uuid4().hex}
    if command == "/confirm":
        if len(parts) < 2:
            raise ValueError("/confirm id [key]")
        body["proposal_id"] = parts[1]
        if len(parts) == 3:
            body["idempotency_key"] = parts[2]
    else:
        body["text"] = line

    for event, data in events(api, body):
        if event == "text":
            print(data, end="", flush=True)
        elif event == "proposal":
            print("\n/confirm", data["proposal_id"])
        elif event == "error":
            raise RuntimeError(data)
        elif event == "done":
            print()
            return
    raise RuntimeError("Response interrupted")


def health():
    for name, url in [("agent, PostgreSQL, pgvector", "http://127.0.0.1:8000/ready"),
                      ("domain", DOMAIN + "/health"), ("traces", "http://traces:8002/ready")]:
        print(name, httpx.get(url).raise_for_status().json())
    try:
        result = httpx.get(LLM + "/models").raise_for_status()
        print("LLM", [item["id"] for item in result.json()["data"]])
    except httpx.HTTPError as error:
        print("LLM offline", error)


def measure(api, case):
    body = {"session": uuid4().hex, "idempotency_key": uuid4().hex,
            "text": case["steps"][0]["text"]}
    row = {"case_id": case["case_id"], "request_id": None, "status": "error",
           "ttft_ms": None, "chars": 0, "error": None}
    start = perf_counter()
    try:
        for event, data in events(api, body):
            if event == "start":
                row["request_id"] = data.get("request_id")
            elif event == "text":
                if data.strip() and row["ttft_ms"] is None:
                    row["ttft_ms"] = round((perf_counter() - start) * 1000, 2)
                row["chars"] += len(data)
            elif event == "error":
                row["error"] = data
            elif event == "done":
                for key in ("request_id", "config", "status", "input_tokens", "output_tokens", "llm_calls"):
                    row[key] = data[key]
                if row["status"] != "done" or row["ttft_ms"] is None:
                    row["error"] = row["error"] or "Incomplete response"
        if "config" not in row:
            row["error"] = row["error"] or "Stream interrupted"
    except (httpx.HTTPError, ValueError, KeyError) as error:
        row["error"] = str(error)
    row["duration_ms"] = round((perf_counter() - start) * 1000, 2)
    return row


def summary(rows, seconds):
    good = [row for row in rows if row["error"] is None]
    stats = {"requests": len(rows), "success": len(good), "errors": len(rows) - len(good),
             "success_rate": len(good) / len(rows), "seconds": seconds, "rps": len(rows) / seconds}
    for metric in ("ttft_ms", "duration_ms"):
        values = sorted(row[metric] for row in good)
        for p in (50, 95):
            index = math.ceil(p * len(values) / 100) - 1
            stats[f"p{p}_{metric}"] = values[index] if values else None
    for metric in ("input_tokens", "output_tokens", "llm_calls"):
        stats[metric] = sum(row.get(metric) or 0 for row in rows)
    return stats


def load(config, concurrency):
    cases = [json.loads(line) for line in Path("data/cases_dev.jsonl").read_text().splitlines()]
    mix = [cases[i] for i in (1, 2, 3, 5, 6)]
    with client("alice") as api:
        warmup = measure(api, mix[0])
        if warmup.get("config") != config:
            raise SystemExit(f"Check the configuration and API availability: {warmup}")
        start = perf_counter()
        with ThreadPoolExecutor(concurrency) as pool:
            rows = list(pool.map(lambda case: measure(api, case), mix * 6))
        stats = summary(rows, perf_counter() - start)
    if any(row.get("config", config) != config for row in rows):
        raise SystemExit("Configuration changed during the run")
    report = {"config": config, "concurrency": concurrency, "warmup": warmup,
              "summary": stats, "requests": rows}
    path = Path(f"reports/load_{config}_{concurrency}.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(stats)


def chat(args):
    with client(args.user) as api:
        if args.message:
            send(api, args.session, " ".join(args.message))
            return
        while True:
            try:
                send(api, args.session, input("> "))
            except (KeyboardInterrupt, EOFError):
                break
            except (ValueError, RuntimeError, httpx.HTTPError) as error:
                print(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("user", nargs="?", default="alice")
    parser.add_argument("session", nargs="?", default="main")
    parser.add_argument("message", nargs="*")
    parser.add_argument("--health", action="store_true")
    parser.add_argument("--config", choices=["baseline", "candidate"], default="baseline")
    parser.add_argument("--load", type=int, choices=[1, 4, 8])
    args = parser.parse_args()
    if args.health:
        health()
    elif args.load:
        load(args.config, args.load)
    else:
        chat(args)
