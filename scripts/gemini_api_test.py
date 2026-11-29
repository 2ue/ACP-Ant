"""Offline Gemini HTTP contract tests; no Google account or agy required."""
import asyncio
import atexit
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["AGY_ROOT"] = tempfile.mkdtemp(prefix="acpant-gemini-")
os.environ["AGY_GATEWAY_KEY"] = "test-key"
os.environ["AGY_PANEL_PASSWORD"] = "test-panel"
os.environ["AGY_REQUIRE_PROXY"] = "0"
atexit.register(shutil.rmtree, os.environ["AGY_ROOT"], True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx
import acp_ant as core
from gemini_api import to_chat, native_stream, usage_metadata, candidate
from fastapi.responses import StreamingResponse


class GeminiHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=core.app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_authentication_and_errors(self):
        r = await self.client.get("/v1beta/models")
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.json()["error"]["status"], "UNAUTHENTICATED")
        r = await self.client.post("/v1beta/models/m:generateContent?key=test-key", json={})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["status"], "INVALID_ARGUMENT")

    async def test_models(self):
        r = await self.client.get("/v1beta/models", headers={"x-goog-api-key": "test-key"})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["models"])
        self.assertIn("generateContent", r.json()["models"][0]["supportedGenerationMethods"])

    async def test_generate_and_stream_share_runtime(self):
        async def dispatch(path, body, headers):
            return None, body

        async def generate(*args):
            yield "text", "你好", "test-account"
            yield "text", "，Gemini", "test-account"

        payload = {"contents": [{"role": "user", "parts": [{"text": "hello"}]}], "generationConfig": {
            "topK": 64, "thinkingConfig": {"includeThoughts": True, "thinkingBudget": -1}}}
        with patch.object(core, "dispatch", dispatch), patch.object(core, "generate", generate):
            r = await self.client.post("/v1beta/models/gemini-test:generateContent?key=test-key", json=payload)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertIn("topK", r.headers["x-acp-uncontrolled-parameters"])
            self.assertEqual(r.json()["candidates"][0]["content"]["parts"], [{"text": "你好，Gemini"}])
            self.assertEqual(r.json()["candidates"][0]["finishReason"], "STOP")
            r = await self.client.post("/v1beta/models/gemini-test:streamGenerateContent?alt=sse&key=test-key", json=payload)
            self.assertEqual(r.status_code, 200, r.text)
            frames = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
            self.assertTrue(any(x.get("usageMetadata") for x in frames))
            self.assertNotIn("[DONE]", r.text)
            self.assertEqual("".join(p.get("text", "") for f in frames for c in f.get("candidates", []) for p in c["content"]["parts"]), "你好，Gemini")

    async def test_count_tokens_is_authenticated_offline_and_estimated(self):
        payload = {"contents": [{"parts": [{"text": "你好 hello"}]}]}
        with patch.object(core, "dispatch", side_effect=AssertionError("count must not contact upstream")):
            for body in (payload, {"generateContentRequest": payload}):
                r = await self.client.post("/v1beta/models/m:countTokens?key=test-key", json=body)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertGreater(r.json()["totalTokens"], 0)
                self.assertTrue(r.json()["estimated"])
                self.assertEqual(r.headers["x-acp-token-count"], "estimated")
        r = await self.client.post("/v1beta/models/m:countTokens", json=payload)
        self.assertEqual(r.status_code, 401)

    async def test_fragmented_tool_stream(self):
        events = [
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "lookup", "arguments": '{"q":'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"你好"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        wire = "".join("data: " + json.dumps(x) + "\n\n" for x in events)
        async def chunks():
            for i in range(0, len(wire), 7):
                yield wire[i:i+7].encode()
        frames = [json.loads(x[6:]) async for x in native_stream(StreamingResponse(chunks()), "m")]
        self.assertEqual(frames[-1]["candidates"][0]["content"]["parts"][0]["functionCall"]["args"], {"q": "你好"})


class GeminiConversionTests(unittest.TestCase):
    def test_reasoning_is_separate_from_answer(self):
        result = candidate({"content": "answer", "reasoning_content": "reasoning"}, "stop")
        self.assertEqual(result["content"]["parts"], [
            {"text": "reasoning", "thought": True}, {"text": "answer"}])

    def test_sub2api_usage_does_not_double_count_thoughts(self):
        usage = usage_metadata({"prompt_tokens": 100, "completion_tokens": 70, "total_tokens": 170,
                                "completion_tokens_details": {"reasoning_tokens": 50},
                                "prompt_tokens_details": {"cached_tokens": 30}})
        self.assertEqual(usage["candidatesTokenCount"], 20)
        self.assertEqual(usage["thoughtsTokenCount"], 50)
        self.assertEqual(usage["cachedContentTokenCount"], 30)
        self.assertEqual(usage["totalTokenCount"], 170)

    def test_function_roundtrip_and_images(self):
        request = {"systemInstruction": {"parts": [{"text": "system"}]}, "contents": [
            {"role": "model", "parts": [{"functionCall": {"name": "f", "args": {"x": 1}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "f", "response": {"ok": True}}}]},
            {"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": "YWJj"}}]},
        ], "tools": [{"functionDeclarations": [{"name": "f", "parameters": {"type": "object"}}]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}
        result = to_chat(request, "m", False)
        self.assertEqual(result["messages"][1]["tool_calls"][0]["id"], result["messages"][2]["tool_call_id"])
        self.assertEqual(result["tool_choice"], "required")
        self.assertTrue(result["messages"][3]["content"][0]["image_url"]["url"].startswith("data:image/png"))

    def test_unsupported_media_is_not_silently_dropped(self):
        for part in [{"fileData": {"fileUri": "gs://test"}}, {"inlineData": {"mimeType": "application/pdf", "data": "abc"}}]:
            with self.assertRaises(ValueError):
                to_chat({"contents": [{"parts": [part]}]}, "m", False)

    def test_generation_options_are_translated_or_rejected(self):
        payload = {"contents": [{"parts": [{"text": "x"}]}],
                   "generationConfig": {"thinkingConfig": {"thinkingLevel": "high"}}}
        self.assertEqual(to_chat(payload, "m", False)["reasoning_effort"], "high")
        for config in ({"topK": 0}, {"topK": True}, {"thinkingConfig": {"thinkingBudget": -2}},
                       {"responseMimeType": "application/xml"}):
            with self.assertRaises(ValueError):
                to_chat({"contents": [{"parts": [{"text": "x"}]}], "generationConfig": config}, "m", False)


if __name__ == "__main__":
    unittest.main()
