"""Batch onboarding exercises validation, persistence and partial-failure cleanup."""
import asyncio
import atexit
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["AGY_ROOT"] = tempfile.mkdtemp(prefix="acpant-import-")
os.environ["AGY_GATEWAY_KEY"] = "test-key"
os.environ["AGY_PANEL_PASSWORD"] = "test-panel"
os.environ["AGY_REQUIRE_PROXY"] = "0"
atexit.register(shutil.rmtree, os.environ["AGY_ROOT"], True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx
import acp_ant as core
import acp_panel as panel
from fastapi import HTTPException

RT = "1//" + "a" * 30
RT2 = "1//" + "b" * 30


class FormatTests(unittest.TestCase):
    def test_json_and_text(self):
        self.assertEqual(panel.import_tokens(json.dumps({"accounts": [{"token": {"refresh_token": RT}}, {"refreshToken": RT2}]}), "json"), [RT, RT2])
        self.assertEqual(panel.import_tokens(RT + "\r\n# ignored\nrefresh_token=" + RT, "text"), [RT])
        for content, kind in [("{bad", "json"), ("{}", "json"), ("ya29.access", "text"), (RT, "csv")]:
            with self.assertRaises(HTTPException):
                panel.import_tokens(content, kind)


class ImportTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_keeps_only_verified_accounts(self):
        async def logged_in(home):
            with open(panel.token_path(home)) as f:
                data = json.load(f)
            if data["token"]["refresh_token"] == RT2:
                return False, "issuer refused " + RT2
            data["id_token_email"] = "owner@example.test"
            panel._write_private(panel.token_path(home), json.dumps(data))
            return True, "gemini-test"

        async def restart(acc):
            return None

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=core.app), base_url="http://test") as client:
            login = await client.post("/panel/api/login", json={"password": "test-panel"})
            self.assertEqual(login.status_code, 200)
            r = await client.post("/panel/api/accounts/import", json={"name": "batch", "format": "text", "content": RT})
            self.assertEqual(r.status_code, 403)
            with patch.object(panel, "logged_in", logged_in), patch.object(panel, "restart_acp", restart):
                r = await client.post("/panel/api/accounts/import", headers={"X-ACP-Panel": "1"}, json={
                    "name": "batch", "format": "text", "content": RT + "\n" + RT2})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(len(r.json()["imported"]), 1)
                self.assertEqual(len(r.json()["failed"]), 1)
                self.assertNotIn(RT, r.text)
                self.assertNotIn(RT2, r.text)
                self.assertTrue(os.path.exists(panel.token_path(panel.home_of("batch-1"))))
                self.assertFalse(os.path.exists(panel.home_of("batch-2")))
                self.assertTrue(core.POOL.accounts["batch-1"].enabled)
                r = await client.post("/panel/api/accounts/import", headers={"X-ACP-Panel": "1"}, json={
                    "name": "batch-1", "format": "json", "content": json.dumps({"refresh_token": RT2})})
                self.assertEqual(len(r.json()["failed"]), 1)
                with open(panel.token_path(panel.home_of("batch-1"))) as f:
                    self.assertEqual(json.load(f)["token"]["refresh_token"], RT)


if __name__ == "__main__":
    unittest.main()
