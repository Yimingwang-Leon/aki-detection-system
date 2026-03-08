import socket

# MLLP framing bytes
MLLP_START_OF_BLOCK = b"\x0b"   # VT
MLLP_END_OF_BLOCK = b"\x1c"     # FS
MLLP_CARRIAGE_RETURN = b"\x0d"  # CR


class MLLPClient:
    """
    Minimal MLLP client for HL7-over-TCP.

    Responsibilities:
    - Connect/disconnect a TCP socket
    - Wrap outgoing HL7 payloads in MLLP framing
    - Receive raw bytes, reassemble into full MLLP-framed messages, and yield HL7 payload bytes

    Notes:
    - TCP is a byte stream: one recv() can contain partial or multiple MLLP messages.
    - This client keeps an internal buffer to handle message boundaries.
    """

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.sock: socket.socket | None = None

    def connect(self):
        """Open a TCP connection to the MLLP server."""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # Optional: disable Nagle for lower latency (usually fine either way)
        # self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect((self.host, self.port))

    def close(self):
        """Close the socket if open."""
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    @staticmethod
    def wrap_mllp_message(message: bytes) -> bytes:
        """
        Wrap an HL7 message payload in MLLP framing:
        <VT> payload <FS><CR>
        """
        return MLLP_START_OF_BLOCK + message + MLLP_END_OF_BLOCK + MLLP_CARRIAGE_RETURN

    def send_message(self, message: bytes):
        """
        Send an HL7 payload as an MLLP-framed message.
        """
        if self.sock is None:
            raise RuntimeError("Socket is not connected")

        wrapped = self.wrap_mllp_message(message)
        self.sock.sendall(wrapped)

    @staticmethod
    def parse_mllp_message(buffer: bytes) -> tuple[bytes | None, bytes]:
        """
        Try to parse a single full MLLP message from the front of `buffer`.

        Returns:
        - (payload, remaining_buffer) if a full message is present
        - (None, buffer) if not enough data yet
        Raises:
        - ValueError if buffer begins with an unexpected byte (not <VT>)
        """
        if not buffer:
            return None, buffer

        # Must start with VT
        if buffer[:1] != MLLP_START_OF_BLOCK:
            raise ValueError("Invalid MLLP frame: missing start-of-block (0x0b)")

        # Look for FS CR terminator
        end_marker = MLLP_END_OF_BLOCK + MLLP_CARRIAGE_RETURN
        end_idx = buffer.find(end_marker)
        if end_idx == -1:
            # Need more bytes
            return None, buffer

        # payload is between VT and FS
        payload = buffer[1:end_idx]
        remaining = buffer[end_idx + len(end_marker):]
        return payload, remaining

    def receive_messages(self):
        """
        Generator yielding HL7 payload bytes (without MLLP framing).

        Behavior on failure:
        - Raises RuntimeError on socket read errors or remote close, so caller can reconnect.
        """
        if self.sock is None:
            raise RuntimeError("Socket is not connected")

        buffer = b""

        while True:
            try:
                data = self.sock.recv(4096)
            except (ConnectionResetError, OSError) as e:
                raise RuntimeError(f"MLLP read error: {e}") from e

            if not data:
                # Remote closed connection
                raise RuntimeError("MLLP connection closed by server")

            buffer += data

            # There may be multiple messages in the buffer
            while True:
                payload, buffer = self.parse_mllp_message(buffer)
                if payload is None:
                    break
                yield payload