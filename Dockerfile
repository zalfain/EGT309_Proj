FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose Jupyter Notebook port
EXPOSE 8888

# Default: Run predictive maintenance pipeline
CMD ["python", "main.py"]
