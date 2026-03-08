import os
import signal
import tempfile
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

from mllp_client import MLLPClient
import main


class TestMLLPReadErrors(unittest.TestCase):
    """MLLP read failures should raise RuntimeError so the run loop can reconnect."""

    def _client_with_sock(self, mock_sock):
        client = MLLPClient("localhost", 8440)
        client.sock = mock_sock
        return client

    def test_connection_reset_raises_runtime_error(self):
        mock_sock = MagicMock()
        mock_sock.recv.side_effect = ConnectionResetError("connection reset by peer")
        client = self._client_with_sock(mock_sock)
        with self.assertRaises(RuntimeError):
            list(client.receive_messages())

    def test_oserror_raises_runtime_error(self):
        mock_sock = MagicMock()
        mock_sock.recv.side_effect = OSError("network unreachable")
        client = self._client_with_sock(mock_sock)
        with self.assertRaises(RuntimeError):
            list(client.receive_messages())

    def test_remote_close_raises_runtime_error(self):
        mock_sock = MagicMock()
        mock_sock.recv.return_value = b""  # server closed connection
        client = self._client_with_sock(mock_sock)
        with self.assertRaises(RuntimeError):
            list(client.receive_messages())


class TestSigtermHandler(unittest.TestCase):
    """SIGTERM should set the global stop flag."""

    def test_sigterm_sets_stop_requested(self):
        original = main.STOP_REQUESTED
        try:
            main.STOP_REQUESTED = False
            main._handle_sigterm(signal.SIGTERM, None)
            self.assertTrue(main.STOP_REQUESTED)
        finally:
            main.STOP_REQUESTED = original


class TestStatePersistence(unittest.TestCase):
    """State saved to /state should be fully restored after a restart."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.history_path = os.path.join(self.tmpdir.name, "history.csv")
        with open(self.history_path, "w") as f:
            f.write("mrn,creatinine_date_1,creatinine_result_1\n")
            f.write("1,2024-01-01 00:00:00,100.0\n")
        self.state_file = os.path.join(self.tmpdir.name, "state.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_parser(self):
        with patch("aki_detect.AKIDetector.load_model", return_value=MagicMock()):
            return main.HL7Parser(
                mllp_address="localhost:8440",
                pager_address="localhost:8441",
                history_file=self.history_path,
                model_file="unused.pkl",
                state_file=self.state_file,
            )

    def test_save_and_load_roundtrip(self):
        parser = self._make_parser()
        parser.admitted_patients = {"mrn1", "mrn2"}
        parser.aki_detector.patient_info["mrn1"] = {
            "birth_date": datetime(1990, 1, 1),
            "sex": "M",
        }
        parser.aki_detector.patient_history["mrn1"] = [
            {"dt": datetime(2024, 1, 10), "val": 120.0}
        ]
        parser._save_state()

        parser2 = self._make_parser()
        self.assertEqual(parser2.admitted_patients, {"mrn1", "mrn2"})
        self.assertIn("mrn1", parser2.aki_detector.patient_info)
        self.assertEqual(parser2.aki_detector.patient_info["mrn1"]["sex"], "M")
        self.assertIn("mrn1", parser2.aki_detector.patient_history)
        self.assertAlmostEqual(
            parser2.aki_detector.patient_history["mrn1"][0]["val"], 120.0
        )

    def test_load_missing_state_file_starts_fresh(self):
        # state_file does not exist — should not raise, admitted_patients stays empty
        parser = self._make_parser()
        self.assertEqual(parser.admitted_patients, set())

    def test_atomic_write_no_partial_state(self):
        # Simulate a crash mid-write: .tmp file left behind should not corrupt on next load
        parser = self._make_parser()
        parser.admitted_patients = {"mrn_ok"}
        parser._save_state()

        # Leave a broken .tmp file
        with open(self.state_file + ".tmp", "w") as f:
            f.write("BROKEN JSON{{{")

        # Loading should still use the good state file, not the .tmp
        parser2 = self._make_parser()
        self.assertEqual(parser2.admitted_patients, {"mrn_ok"})


if __name__ == "__main__":
    unittest.main()
