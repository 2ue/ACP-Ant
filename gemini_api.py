"""Gemini wire protocol over the existing account dispatcher and ACP runtime."""
from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse


def error_response(code: int, message: str) -> JSONResponse:
    status = {400: "INVALID_ARGUMENT", 401: "UNAUTHENTICATED", 403: "PERMISSION_DENIED",
              404: "NOT_FOUND", 429: "RESOURCE_EXHAUSTED", 503: "UNAVAILABLE", 504: "DEADLINE_EXCEEDED"}.get(code, "INTERNAL")
    return JSONResponse({"error": {"code": code, "message": message, "status": status}}, status_code=code)


def to_chat(body: dict, model: str, stream: bool) -> dict:
    messages: list[dict] = []
    system = body.get("systemInstruction", body.get("system_instruction"))
    if system:
        parts = system.get("parts", [])
        if any("text" not in p for p in parts):
            raise ValueError("systemInstruction only accepts text parts")
        messages.append({"role": "system", "content": "\n".join(p["text"] for p in parts)})
    contents = body.get("contents")
    if not isinstance(contents, list) or not contents:
        raise ValueError("contents must be a non-empty array")
    pending: dict[str, list[str]] = {}
    call_index = 0
    for turn in contents:
        role = turn.get("role", "user")
        if role not in ("user", "model"):
            raise ValueError("contents role must be user or model")
        content, calls, results = [], [], []
        for part in turn.get("parts", []):
            if part.get("thought"):
                continue
            if "text" in part:
                content.append({"type": "text", "text": part["text"]})
            elif "inlineData" in part or "inline_data" in part:
                inline = part.get("inlineData", part.get("inline_data"))
                mime = inline.get("mimeType", inline.get("mime_type", ""))
                if not mime.startswith("image/"):
                    raise ValueError("inlineData currently supports images only")
                content.append({"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, inline["data"])}})
            elif "functionCall" in part:
                call = part["functionCall"]
                name = call["name"]
                cid = call.get("id") or "gemini_call_%d" % call_index
                call_index += 1
                pending.setdefault(name, []).append(cid)
                calls.append({"id": cid, "type": "function", "function": {
                    "name": name, "arguments": json.dumps(call.get("args", {}), ensure_ascii=False)}})
            elif "functionResponse" in part:
                result = part["functionResponse"]
                ids = pending.get(result["name"], [])
                cid = result.get("id") or (ids[0] if ids else result["name"])
                if cid in ids:
                    ids.remove(cid)
                results.append({"role": "tool", "tool_call_id": cid,
                                "content": json.dumps(result.get("response", {}), ensure_ascii=False)})
            else:
                raise ValueError("unsupported Gemini part; text, inlineData, functionCall and functionResponse are supported")
        if content or calls:
            msg: dict[str, Any] = {"role": "assistant" if role == "model" else "user", "content": content or None}
            if calls:
                msg["tool_calls"] = calls
            messages.append(msg)
        messages.extend(results)
    tools = []
    for group in body.get("tools", []):
        if set(group) - {"functionDeclarations", "function_declarations"}:
            raise ValueError("only functionDeclarations tools are supported on the ACP channel")
        for declaration in group.get("functionDeclarations", group.get("function_declarations", [])):
            tools.append({"type": "function", "function": declaration})
    out: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
    if tools:
        out["tools"] = tools
    config = body.get("generationConfig", {})
    if config.get("candidateCount", 1) != 1:
        raise ValueError("candidateCount must be 1")
    for key in ("cachedContent", "safetySettings", "topK", "mediaResolution", "imageConfig"):
        if body.get(key):
            raise ValueError("%s is not supported by the ACP channel" % key)
    if config.get("topK") is not None:
        top_k = config["topK"]
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("generationConfig.topK must be a positive integer")
    thinking = config.get("thinkingConfig") or config.get("thinking_config") or {}
    if "includeThoughts" in thinking and not isinstance(thinking["includeThoughts"], bool):
        raise ValueError("thinkingConfig.includeThoughts must be boolean")
    if thinking.get("thinkingBudget") is not None:
        budget = thinking["thinkingBudget"]
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < -1:
            raise ValueError("thinkingConfig.thinkingBudget must be -1 or a non-negative integer")
    if thinking.get("thinkingLevel"):
        level = str(thinking["thinkingLevel"]).lower()
        if level not in {"minimal", "low", "medium", "high"}:
            raise ValueError("unsupported thinkingConfig.thinkingLevel")
        out["reasoning_effort"] = level
    for source, target in (("temperature", "temperature"), ("topP", "top_p"),
                           ("maxOutputTokens", "max_tokens"), ("stopSequences", "stop")):
        if source in config:
            out[target] = config[source]
    mime = config.get("responseMimeType")
    if mime not in (None, "text/plain", "application/json"):
        raise ValueError("generationConfig.responseMimeType is not supported")
    if mime == "application/json":
        schema = config.get("responseJsonSchema", config.get("responseSchema"))
        out["response_format"] = ({"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}
                                  if schema else {"type": "json_object"})
    fn = body.get("toolConfig", {}).get("functionCallingConfig", {})
    mode = fn.get("mode", "AUTO").upper()
    if mode not in ("AUTO", "ANY", "NONE", "VALIDATED"):
        raise ValueError("unsupported functionCallingConfig mode")
    allowed = fn.get("allowedFunctionNames", [])
    if allowed:
        out["tools"] = [t for t in tools if t["function"]["name"] in allowed]
        if not out["tools"]:
            raise ValueError("allowedFunctionNames does not match any declaration")
    out["tool_choice"] = {"AUTO": "auto", "ANY": "required", "NONE": "none", "VALIDATED": "auto"}[mode]
    if stream:
        out["stream_options"] = {"include_usage": True}
    return out


def usage_metadata(usage: dict) -> dict:
    reasoning = usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
    result = {"promptTokenCount": usage.get("prompt_tokens", 0), "candidatesTokenCount": max(0, usage.get("completion_tokens", 0) - reasoning),
              "totalTokenCount": usage.get("total_tokens", 0)}
    for source, key in (("prompt_tokens_details", "cachedContentTokenCount"), ("completion_tokens_details", "thoughtsTokenCount")):
        result[key] = usage.get(source, {}).get("cached_tokens" if source.startswith("prompt") else "reasoning_tokens", 0)
    if usage.get("estimated"):
        result["estimated"] = True
    return result


def candidate(message: dict, finish: str | None = None) -> dict:
    parts = []
    if message.get("reasoning_content"):
        parts.append({"text": message["reasoning_content"], "thought": True})
    if message.get("content"):
        parts.append({"text": message["content"]})
    for call in message.get("tool_calls", []):
        fn = call["function"]
        args = fn.get("arguments", "{}")
        parts.append({"functionCall": {"name": fn["name"], "args": json.loads(args) if isinstance(args, str) else args,
                                       **({"id": call["id"]} if call.get("id") else {})}})
    result = {"index": 0, "content": {"role": "model", "parts": parts}}
    if finish:
        result["finishReason"] = {"length": "MAX_TOKENS", "content_filter": "SAFETY"}.get(finish, "STOP")
    return result


async def _native_stream(response, model: str):
    buffer, calls = "", {}
    async for chunk in response.body_iterator:
        buffer += chunk.decode() if isinstance(chunk, bytes) else chunk
        buffer = buffer.replace("\r\n", "\n")
        while "\n\n" in buffer:
            event, buffer = buffer.split("\n\n", 1)
            data = "\n".join(line[5:].lstrip() for line in event.splitlines() if line.startswith("data:"))
            if not data or data == "[DONE]":
                continue
            item = json.loads(data)
            if "error" in item:
                err = item["error"]
                code = err.get("code")
                code = code if isinstance(code, int) else {"QUOTA": 429, "RATE_LIMIT": 429, "UPSTREAM_LIMIT": 429,
                    "NO_ACCOUNT": 503, "BUSY": 503, "TIMEOUT": 504, "BLOCKED": 400, "UNKNOWN_MODEL": 404}.get(str(code), 502)
                yield "data: %s\n\n" % error_response(code, err.get("message", "upstream error")).body.decode()
                return
            result: dict = {"modelVersion": model}
            for choice in item.get("choices", []):
                delta = choice.get("delta", {})
                for call in delta.get("tool_calls", []):
                    acc = calls.setdefault(call.get("index", 0), {"id": "", "function": {"name": "", "arguments": ""}})
                    if call.get("id"):
                        acc["id"] = call["id"]
                    for key in ("name", "arguments"):
                        acc["function"][key] += call.get("function", {}).get(key, "")
                message = {"content": delta.get("content"), "reasoning_content": delta.get("reasoning_content")}
                finish = choice.get("finish_reason")
                if finish and calls:
                    message["tool_calls"] = list(calls.values())
                    calls.clear()
                if message.get("content") or message.get("reasoning_content") or message.get("tool_calls") or finish:
                    result["candidates"] = [candidate(message, finish)]
            if "usage" in item:
                result["usageMetadata"] = usage_metadata(item["usage"])
            if len(result) > 1:
                yield "data: %s\n\n" % json.dumps(result, ensure_ascii=False)


async def native_stream(response, model: str):
    try:
        async for frame in _native_stream(response, model):
            yield frame
    except (ValueError, KeyError, TypeError):
        yield "data: %s\n\n" % error_response(502, "invalid upstream stream").body.decode()
    finally:
        close = getattr(response.body_iterator, "aclose", None)
        if close:
            await close()
        close = getattr(response, "aclose", None)
        if close:
            await close()


def install(app, core):
    def authenticate(request):
        key = request.headers.get("x-goog-api-key") or request.query_params.get("key")
        scope = dict(request.scope)
        if key:
            scope["headers"] = [(k, v) for k, v in scope["headers"] if k.lower() != b"authorization"] + [(b"authorization", ("Bearer " + key).encode())]
        checked = Request(scope, request.receive)
        core.check_key(checked)
        return checked

    @app.get("/v1beta/models")
    async def models(request: Request):
        try:
            result = await core.models(authenticate(request))
            return {"models": [{"name": "models/" + m["id"], "displayName": m["id"],
                                "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"]}
                               for m in result["data"]]}
        except HTTPException as e:
            return error_response(e.status_code, str(e.detail))

    @app.post("/v1beta/models/{model:path}")
    async def generate(model: str, request: Request):
        try:
            checked = authenticate(request)
            model, sep, operation = model.rpartition(":")
            if not sep or operation not in ("generateContent", "streamGenerateContent", "countTokens"):
                return error_response(404, "unsupported Gemini method")
            stream = operation == "streamGenerateContent"
            body = await core._read_body(request)
            if operation == "countTokens":
                body = body.get("generateContentRequest", body)
            payload = to_chat(body, model, stream)
            if operation == "countTokens":
                system, messages, tools, choice = core.from_openai(payload)
                for message in messages:
                    message["parts"] = [part if part["type"] != "image_url" else
                                        {"type": "text", "text": "[image]"} for part in message["parts"]]
                system, blocks = core.to_acp(system, messages, tools, choice)
                return JSONResponse({"totalTokens": core.est_prompt(system, blocks), "estimated": True},
                                    headers={"X-ACP-Token-Count": "estimated"})
            ignored = [key for key in ("topK", "temperature", "topP", "maxOutputTokens", "stopSequences")
                       if key in body.get("generationConfig", {})]
            thinking = body.get("generationConfig", {}).get("thinkingConfig") or body.get("generationConfig", {}).get("thinking_config") or {}
            if "thinkingBudget" in thinking:
                ignored.append("thinkingBudget")
            compatibility_headers = {}
            if ignored:
                compatibility_headers["X-ACP-Uncontrolled-Parameters"] = ",".join(ignored)
                core.log.info("Gemini sampling remains controlled by ACP upstream: %s", ",".join(ignored))
            scope = dict(checked.scope)
            scope["path"] = "/v1/chat/completions"
            bridge = Request(scope, checked.receive)
            bridge._json = payload
            response = await core.chat_completions(bridge)
            if response.status_code >= 400:
                body = json.loads(response.body)
                return error_response(response.status_code, body.get("error", {}).get("message", "upstream error"))
            if stream:
                return StreamingResponse(native_stream(response, model), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **compatibility_headers})
            body = json.loads(response.body)
            return JSONResponse({"candidates": [candidate(c["message"], c.get("finish_reason")) for c in body["choices"]],
                                 "modelVersion": model, "usageMetadata": usage_metadata(body.get("usage", {}))},
                                headers=compatibility_headers)
        except HTTPException as e:
            return error_response(e.status_code, str(e.detail))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return error_response(400, "invalid Gemini request: %s" % e)
        except core.BadContent as e:
            return error_response(400, str(e))
