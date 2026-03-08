# metrics.py
from prometheus_client import Counter, Histogram

# Suggested metrics (CW5) :contentReference[oaicite:6]{index=6}
MESSAGES_TOTAL = Counter(
    "messages_received_total",
    "Total number of HL7 messages received"
)

BLOOD_TESTS_TOTAL = Counter(
    "blood_test_results_received_total",
    "Total number of blood test results received (creatinine)"
)

AKI_POSITIVE_TOTAL = Counter(
    "aki_positive_total",
    "Total number of positive AKI predictions"
)

PAGER_NON_200_TOTAL = Counter(
    "pager_non_200_total",
    "Number of times pager HTTP request returned non-200"
)

PAGER_FAILURE_TOTAL = Counter(
    "pager_failure_total",
    "Number of times pager HTTP request failed (exception/timeout)"
)

MLLP_RECONNECT_TOTAL = Counter(
    "mllp_reconnect_total",
    "Number of reconnections to the MLLP socket"
)

MLLP_READ_ERROR_TOTAL = Counter(
    "mllp_read_error_total",
    "Number of read errors from the MLLP connection"
)

CREATININE_VALUE = Histogram(
    "creatinine_value",
    "Distribution of creatinine values",
    buckets=(25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1000)
)