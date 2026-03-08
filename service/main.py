import argparse
import json
import os
import sys
import datetime
import time
import signal

from prometheus_client import start_http_server

from mllp_client import MLLPClient
from aki_detect import AKIDetector
from pager_client import PagerClient
from hl7_message import (
    parse_hl7_message,
    get_message_type,
    extract_creatinine_result,
    extract_patient_mrn,
)

# Prometheus metrics (you should create metrics.py as in the previous steps)
from metrics import (
    MESSAGES_TOTAL,
    BLOOD_TESTS_TOTAL,
    AKI_POSITIVE_TOTAL,
    CREATININE_VALUE,
    MLLP_RECONNECT_TOTAL,
    MLLP_READ_ERROR_TOTAL,
)

STOP_REQUESTED = False


def _handle_sigterm(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("Received SIGTERM: requesting shutdown...")


class HL7Parser:
    def __init__(self, mllp_address, pager_address, history_file, model_file, state_file="/state/state.json"):
        print("Initializing HL7 Parser...")
        host, port = self._parse_address(mllp_address)

        # Initialize MLLP client
        self.mllp_client = MLLPClient(host, port)

        # Initialize Pager client
        self.pager_client = PagerClient(pager_address)

        # Initialize AKI Detector
        self.aki_detector = AKIDetector(model_file, history_file)

        # Track admitted patients in-memory
        self.admitted_patients = set()

        # State persistence
        self.state_file = state_file
        self._load_state()

        print("Initialization complete.")

    def _save_state(self):
        """Persist runtime state to state_file atomically."""
        try:
            state = {
                "admitted_patients": list(self.admitted_patients),
                "patient_info": {
                    str(mrn): {
                        "birth_date": info["birth_date"].isoformat(),
                        "sex": info["sex"],
                    }
                    for mrn, info in self.aki_detector.patient_info.items()
                },
                "patient_history": {
                    str(mrn): [
                        {"dt": m["dt"].isoformat(), "val": m["val"]}
                        for m in measurements
                    ]
                    for mrn, measurements in self.aki_detector.patient_history.items()
                },
            }
            tmp = self.state_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f)
            os.replace(tmp, self.state_file)
        except Exception as e:
            print(f"Failed to save state: {e}")

    def _load_state(self):
        """Restore runtime state from state_file if it exists."""
        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                state = json.load(f)

            self.admitted_patients = set(state.get("admitted_patients", []))

            for mrn, info in state.get("patient_info", {}).items():
                self.aki_detector.patient_info[mrn] = {
                    "birth_date": datetime.datetime.fromisoformat(info["birth_date"]),
                    "sex": info["sex"],
                }

            for mrn, measurements in state.get("patient_history", {}).items():
                self.aki_detector.patient_history[mrn] = [
                    {"dt": datetime.datetime.fromisoformat(m["dt"]), "val": m["val"]}
                    for m in measurements
                ]

            print(f"State restored: {len(self.admitted_patients)} admitted patients, "
                  f"{len(self.aki_detector.patient_history)} patients with history.")
        except FileNotFoundError:
            print("No saved state found, starting fresh.")
        except Exception as e:
            print(f"Failed to load state: {e}")

    def _parse_address(self, address: str):
        """Parses address in the form host:port"""
        parts = address.split(":")
        host = parts[0]
        port = int(parts[1])
        return host, port

    def create_ack_message(self):
        """Creates an HL7 ACK message."""
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        ack_message = f"MSH|^~\\&|||||{timestamp}||ACK|||2.5\rMSA|AA"
        return ack_message.encode("utf-8")

    def process_admission(self, segments):
        """Processes an ADT^A01 message to track admitted patients."""
        mrn = extract_patient_mrn(segments)
        if not mrn:
            print("No MRN found in ADT^A01 message.")
            return

        for segment in segments:
            if segment and segment[0] == "PID" and len(segment) > 8:
                birth_date_str = segment[7] if segment[7] else None
                sex = segment[8] if segment[8] else None

                if birth_date_str and sex:
                    self.aki_detector.update_patient_info(mrn, birth_date_str, sex)
                    self.admitted_patients.add(mrn)
                    print(f"Patient {mrn} admitted.")
                    self._save_state()
                break

    def process_discharge(self, segments):
        """Processes an ADT^A03 message to track discharged patients."""
        mrn = extract_patient_mrn(segments)
        if mrn and mrn in self.admitted_patients:
            self.admitted_patients.remove(mrn)
            print(f"Patient {mrn} discharged.")
            self._save_state()

    def process_creatinine_result(self, segments):
        """Processes an ORU^R01 message to detect AKI and send pager if needed."""
        result = extract_creatinine_result(segments)
        if not result:
            print("No creatinine result found in ORU^R01 message.")
            return

        mrn = result["mrn"]
        timestamp_str = result["timestamp"]
        creatinine = result["creatinine"]

        # Metrics: blood test count + value distribution
        BLOOD_TESTS_TOTAL.inc()
        try:
            CREATININE_VALUE.observe(float(creatinine))
        except Exception:
            # If somehow not numeric, don't crash the service
            pass

        # Parse timestamp (with seconds first, then without)
        try:
            timestamp = datetime.datetime.strptime(timestamp_str, "%Y%m%d%H%M%S")
        except ValueError:
            try:
                timestamp = datetime.datetime.strptime(timestamp_str, "%Y%m%d%H%M")
            except ValueError:
                print(f"Invalid timestamp format: {timestamp_str}")
                return

        # Check admitted
        if mrn not in self.admitted_patients:
            print(f"Patient {mrn} is not admitted. Skipping AKI detection.")
            return

        # Update history + predict
        self.aki_detector.add_creatinine_result(mrn, creatinine, timestamp)
        self._save_state()
        has_aki = self.aki_detector.predict_aki(mrn, timestamp)

        if has_aki:
            AKI_POSITIVE_TOTAL.inc()
            timestamp_formatted = timestamp.strftime("%Y%m%d%H%M%S")
            self.pager_client.send_pager(mrn, timestamp_formatted)

    def run(self):
        """
        Main loop to run the HL7 parser.

        CW5 expectations:
        - Handle MLLP failures via reconnect loop.
        - Stop cleanly on SIGTERM.
        """
        backoff = 1.0
        max_backoff = 30.0

        while not STOP_REQUESTED:
            try:
                # Connect (or reconnect)
                self.mllp_client.connect()
                MLLP_RECONNECT_TOTAL.inc()
                print("Starting main loop ...")

                # Reset backoff after a successful connect
                backoff = 1.0

                for message in self.mllp_client.receive_messages():
                    if STOP_REQUESTED:
                        break

                    MESSAGES_TOTAL.inc()

                    segments = parse_hl7_message(message)
                    msg_type = get_message_type(segments)
                    print(f"Received message of type: {msg_type}")

                    if msg_type == "ADT^A01":
                        self.process_admission(segments)
                    elif msg_type == "ADT^A03":
                        self.process_discharge(segments)
                    elif msg_type == "ORU^R01":
                        self.process_creatinine_result(segments)

                    # Send ACK
                    ack = self.create_ack_message()
                    self.mllp_client.send_message(ack)

            except KeyboardInterrupt:
                print("KeyboardInterrupt: requesting shutdown...")
                break

            except Exception as e:
                # Treat as MLLP run-loop error: record and retry
                MLLP_READ_ERROR_TOTAL.inc()
                print(f"Run loop error: {e}. Will reconnect after {backoff:.1f}s")

                try:
                    self.mllp_client.close()
                except Exception:
                    pass

                time.sleep(backoff)
                backoff = min(max_backoff, backoff * 2)

            finally:
                try:
                    self.mllp_client.close()
                except Exception:
                    pass

        print("HL7 Parser shut down.")


def main():
    """Main function to parse arguments and start HL7 Parser."""
    # Handle SIGTERM for Kubernetes
    signal.signal(signal.SIGTERM, _handle_sigterm)

    parser = argparse.ArgumentParser(description="HL7 Parser for AKI Detection System")
    parser.add_argument(
        "--mllp",
        default=os.environ.get("MLLP_ADDRESS", "localhost:8440"),
        help="MLLP server address (host:port)",
    )
    parser.add_argument(
        "--pager",
        default=os.environ.get("PAGER_ADDRESS", "localhost:8441"),
        help="Pager server address (host:port)",
    )
    parser.add_argument(
        "--history",
        default="/data/history.csv",
        help="Patient history file path",
    )
    parser.add_argument(
        "--model",
        default="saved_models/aki_model.pkl",
        help="Model file path",
    )
    args = parser.parse_args()

    # Start Prometheus metrics endpoint on :8000/metrics
    start_http_server(8000)
    print("Prometheus metrics available on :8000/metrics")

    # Check history file exists
    history_file = args.history
    if not os.path.exists(history_file):
        if os.path.exists("history.csv"):
            history_file = "history.csv"
        else:
            print(f"History file {history_file} not found.")
            sys.exit(1)

    hl7_parser = HL7Parser(args.mllp, args.pager, history_file, args.model)
    hl7_parser.run()


if __name__ == "__main__":
    main()