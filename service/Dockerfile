FROM ubuntu:noble

# Install Python and dependencies
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get -yq install python3-pip python3-venv

# Set working directory
WORKDIR /app

# Create virtual environment and install dependencies
RUN python3 -m venv /app/venv
RUN /app/venv/bin/pip install --upgrade pip
RUN /app/venv/bin/pip install pandas numpy joblib scikit-learn==1.6.1 prometheus-client

# Copy application files
COPY main.py /app/
COPY metrics.py /app/
COPY aki_detect.py /app/
COPY mllp_client.py /app/
COPY pager_client.py /app/
COPY hl7_message.py /app/
COPY saved_models/ /app/saved_models/

# Set environment variables with defaults
ENV MLLP_ADDRESS=localhost:8440
ENV PAGER_ADDRESS=localhost:8441

# Run the main application
ENTRYPOINT ["/app/venv/bin/python3", "/app/main.py"]
