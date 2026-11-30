
#!/bin/bash

set -e

IMAGE_NAME="egt309-predictive-maintenance"

echo "Building Docker image..."

docker build -t "$IMAGE_NAME" .

echo "Running predictive maintenance pipeline..."

docker run --rm \
    -v "$(pwd)/data:/app/data" \
    "$IMAGE_NAME"

echo "Pipeline completed."
