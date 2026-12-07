
#!/bin/bash
set -e

IMAGE_NAME="egt309-predictive-maintenance"

# Check whether Docker is available
if ! docker info > /dev/null 2>&1; then
    echo "Error: Docker is unavailable. Please start Docker Desktop."
    exit 1
fi

case "$1" in
    pipeline)
        echo "Building Docker image..."
        docker build -t "$IMAGE_NAME" .

        echo "Running predictive maintenance pipeline..."
        docker run --rm \
            -v "$(pwd)/data:/app/data" \
            -v "$(pwd)/saved_model:/app/saved_model" \
            "$IMAGE_NAME"
        ;;

    eda)
        echo "Building Docker image..."
        docker build -t "$IMAGE_NAME" .

        echo "Starting Jupyter Notebook..."
        docker run --rm \
            -p 8888:8888 \
            -v "$(pwd):/app" \
            "$IMAGE_NAME" \
            jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
        ;;

    *)
        echo "Usage: ./run.sh {pipeline|eda}"
        exit 1
        ;;
esac
