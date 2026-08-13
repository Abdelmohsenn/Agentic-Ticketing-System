#!/bin/sh
set -e

# Start ollama server in the background
ollama serve &
SERVER_PID=$!

# Wait until the API responds (ollama image has no curl)
echo "Waiting for Ollama server to start..."
until ollama list >/dev/null 2>&1; do
  sleep 1
done

echo "Ollama server is up. Ensuring model is available: $OLLAMA_MODEL"
# pull is a no-op download if the model is already present locally
ollama pull "$OLLAMA_MODEL"

echo "Model ready. Ollama is serving on port 11434."

# Bring server back to foreground
wait $SERVER_PID
