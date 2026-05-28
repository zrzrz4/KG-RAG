#!/bin/bash
# Start the RAG API server
set -e

cd "$(dirname "$0")/.."

# Load env
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | xargs)
fi

echo "Starting RAG API..."
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
