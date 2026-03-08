# tests/test_mllp_client.py
import unittest

from mllp_client import (
    MLLPClient,
    MLLP_START_OF_BLOCK,
    MLLP_END_OF_BLOCK,
    MLLP_CARRIAGE_RETURN,
)


class TestMLLPClientFraming(unittest.TestCase):

    def setUp(self):
        self.client = MLLPClient("localhost", 8440)

    def test_wrap_mllp_message(self):
        msg = b"HELLO"
        wrapped = self.client.wrap_mllp_message(msg)
        self.assertEqual(
            wrapped,
            MLLP_START_OF_BLOCK + msg + MLLP_END_OF_BLOCK + MLLP_CARRIAGE_RETURN
        )

    def test_parse_complete_message(self):
        buf = MLLP_START_OF_BLOCK + b"ABC" + MLLP_END_OF_BLOCK + MLLP_CARRIAGE_RETURN
        msg, remaining = self.client.parse_mllp_message(buf)
        self.assertEqual(msg, b"ABC")
        self.assertEqual(remaining, b"")

    def test_parse_partial_message_returns_none(self):
        # Start byte present but no end delimiter yet
        buf = MLLP_START_OF_BLOCK + b"PARTIAL"
        msg, remaining = self.client.parse_mllp_message(buf)
        self.assertIsNone(msg)
        self.assertEqual(remaining, buf)

    def test_parse_two_messages_in_one_buffer(self):
        buf = (
            MLLP_START_OF_BLOCK + b"A" + MLLP_END_OF_BLOCK + MLLP_CARRIAGE_RETURN +
            MLLP_START_OF_BLOCK + b"B" + MLLP_END_OF_BLOCK + MLLP_CARRIAGE_RETURN
        )

        msg1, rem1 = self.client.parse_mllp_message(buf)
        self.assertEqual(msg1, b"A")

        msg2, rem2 = self.client.parse_mllp_message(rem1)
        self.assertEqual(msg2, b"B")
        self.assertEqual(rem2, b"")

    def test_parse_invalid_start_byte_raises(self):
        with self.assertRaises(ValueError):
            self.client.parse_mllp_message(b"NOT_MLLP")


if __name__ == "__main__":
    unittest.main()
