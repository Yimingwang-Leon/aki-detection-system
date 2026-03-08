import os
import time
import urllib.request
import urllib.error

# Prometheus metrics (from metrics.py)
from metrics import PAGER_NON_200_TOTAL, PAGER_FAILURE_TOTAL


class PagerClient:
    """
    Sends an HTTP POST to the pager management system.

    - Endpoint: http://{PAGER_ADDRESS}/page
    - Body: "mrn,timestamp" (UTF-8)

    Also appends each call to a log file (default: pager_calls.log) for evaluation.
    """

    def __init__(self, pager_address: str):
        self.pager_address = pager_address
        self.log_file = os.environ.get("PAGER_LOG", "pager_calls.log")

    def send_pager(self, mrn, timestamp: str | None = None) -> bool:
        """
        Send a pager request. Returns True on HTTP 200.

        Retries on failure to handle transient pager outages (CW5 failure mode).
        """
        # Build request body
        if timestamp is not None and timestamp != "":
            body = f"{mrn},{timestamp}"
        else:
            body = str(mrn)

        data = body.encode("utf-8")
        url = f"http://{self.pager_address}/page"

        # Log pager call for evaluation (non-fatal if logging fails)
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(f"{body}\n")
        except Exception as e:
            print(f"Failed to log pager call: {e}")

        # Retry loop
        retries = 3
        backoff = 0.2  # seconds
        timeout_s = 2.0

        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(url, data=data, method="POST")
                with urllib.request.urlopen(req, timeout=timeout_s) as response:
                    status = getattr(response, "status", None)

                    if status == 200:
                        print(f"Pager sent: {body}")
                        return True

                    # Non-200 response
                    PAGER_NON_200_TOTAL.inc()
                    print(f"Pager failed: status={status}")

            except urllib.error.URLError as e:
                # Network/connection/timeout type failures
                PAGER_FAILURE_TOTAL.inc()
                print(f"Pager failed (URLError): {e.reason}")

            except Exception as e:
                # Any unexpected exception
                PAGER_FAILURE_TOTAL.inc()
                print(f"Pager failed (Exception): {e}")

            # Backoff before retry (if attempts remain)
            if attempt < retries:
                time.sleep(backoff)
                backoff *= 2

        return False