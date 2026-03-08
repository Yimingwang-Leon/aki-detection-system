# tests/test_pager_client.py
import os
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from pager_client import PagerClient


class TestPagerClient(unittest.TestCase):

    def test_logs_body_with_timestamp(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "pager.log")
            os.environ["PAGER_LOG"] = log_path

            client = PagerClient("localhost:8441")

            # Mock urlopen so we don't do real HTTP
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value.status = 200

            with patch("urllib.request.urlopen", return_value=mock_resp):
                ok = client.send_pager("123456", "20240101120000")
                self.assertTrue(ok)

            with open(log_path, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]

            self.assertIn("123456,20240101120000", lines)

    def test_logs_body_without_timestamp(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "pager.log")
            os.environ["PAGER_LOG"] = log_path

            client = PagerClient("localhost:8441")

            mock_resp = MagicMock()
            mock_resp.__enter__.return_value.status = 200

            with patch("urllib.request.urlopen", return_value=mock_resp):
                ok = client.send_pager("999", None)
                self.assertTrue(ok)

            with open(log_path, "r", encoding="utf-8") as f:
                content = f.read()

            self.assertIn("999\n", content)

    def test_http_non_200_returns_false(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "pager.log")
            os.environ["PAGER_LOG"] = log_path

            client = PagerClient("localhost:8441")

            mock_resp = MagicMock()
            mock_resp.__enter__.return_value.status = 500

            with patch("urllib.request.urlopen", return_value=mock_resp):
                ok = client.send_pager("123", "20240101")
                self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
