FROM python:3.9-slim-bullseye

# Install a comprehensive set of OpenCV system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install python packages directly to avoid hash issues
RUN pip install --no-cache-dir numpy opencv-python

# Copy script and requirements file
COPY requirements.txt .
COPY generate_maps.py .

ENTRYPOINT ["python", "generate_maps.py"]