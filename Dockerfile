FROM python:3.10-slim

# Install system dependencies (needed for compiling some python packages like lightgbm/xgboost if wheel is not available)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set up user to run the container as non-root (required by Hugging Face for security)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Copy requirements file first to cache dependency installation
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application files
COPY --chown=user . .

# Run the pipeline to build the static dashboard during the build stage
RUN python main.py

# Expose Hugging Face's default app port
EXPOSE 7860

# Serve the generated HTML dashboard on port 7860
CMD ["python", "-m", "http.server", "7860", "--directory", "output/reports"]
