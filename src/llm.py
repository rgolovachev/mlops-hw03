import asyncio
import json
from time import perf_counter

import httpx

import config as cfg


class Limit(Exception):
    pass


def elapsed(start):
    return round(1000 * (perf_counter() - start), 2)


async def generate(client, trace, messages, plan=False):
    params = dict(model=cfg.MODEL, temperature=cfg.TEMPERATURE, seed=cfg.SEED,
                  max_tokens=40 if plan else cfg.MAX_OUTPUT, stream=True,
                  stream_options={"include_usage": True})
    if plan:
        params["response_format"] = {"type": "json_object", "schema": cfg.PLAN_SCHEMA}
    if sum(len(m["content"]) for m in messages) > cfg.MAX_INPUT:
        raise Limit("Context too long")
    for attempt in range(2):
        if len(trace["llm"]) >= cfg.MAX_CALLS:
            raise Limit("Model call limit reached")
        start = perf_counter()
        call = dict(prompt=cfg.PROMPT_VERSION, params=params, messages=messages,
                    retry=attempt, status="cancelled", ttft_ms=None, cost="local",
                    input_tokens=None, output_tokens=None)
        trace["llm"].append(call)
        output = ""
        finished = False
        try:
            async with client.stream("POST", cfg.LLM + "/chat/completions",
                                     json={**params, "messages": messages},
                                     timeout=cfg.MODEL_TIMEOUT) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    if line[5:].strip() == "[DONE]":
                        break
                    data = json.loads(line[5:])
                    if data.get("usage"):
                        call["input_tokens"] = data["usage"]["prompt_tokens"]
                        call["output_tokens"] = data["usage"]["completion_tokens"]
                    if not data.get("choices"):
                        continue
                    choice = data["choices"][0]
                    text = choice["delta"].get("content")
                    if text:
                        if not output:
                            call["ttft_ms"] = elapsed(start)
                        output += text
                        yield text
                    if choice.get("finish_reason"):
                        call["finish"] = choice["finish_reason"]
                        finished = True
                if not finished or not output.strip():
                    raise httpx.ReadError("incomplete")
                if call["finish"] == "length":
                    call["status"] = "limit"
                    raise Limit("Output token limit reached")
            call["status"] = "ok"
            return
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            call["status"] = str(code or type(exc).__name__)
            if attempt or output or (code and code < 500 and code != 429):
                raise
        finally:
            call["duration_ms"] = elapsed(start)
            call["output"] = output
        await asyncio.sleep(0.2)
