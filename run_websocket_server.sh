#!/bin/bash

# Check if virtual environment exists
if [ ! -d "venv-multimodal" ]; then
    echo "❌ Virtual environment not found. Please run setup_multimodal.sh first."
    exit 1
fi

# Activate virtual environment
source venv-multimodal/bin/activate

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo "⚠️ .env file not found. Creating from template..."
    cp .env.example .env
    echo "📝 Please edit .env file with your configuration"
fi

# Check if GPT-OSS server is running
echo "🔍 Checking GPT-OSS server status..."
if curl -s http://localhost:8000/v1/models > /dev/null 2>&1; then
    echo "✅ GPT-OSS server is running"
else
    echo "⚠️ GPT-OSS server not detected. Starting Docker container..."
    docker run -d --gpus all --name scott-bernard -p 8000:8000 --restart unless-stopped gpt-oss-server
    echo "⏳ Waiting for GPT-OSS server to start..."
    sleep 30
fi

# Get host and port from command line or use defaults
HOST=${1:-localhost}
PORT=${2:-8080}

echo "🚀 Starting Scott Bernard WebSocket Server..."
echo "🌐 Web interface will be available at: http://${HOST}:${PORT}"
echo "📡 WebSocket endpoint: ws://${HOST}:${PORT}/ws"
echo ""
echo "Press Ctrl+C to stop the server"

# Run the WebSocket server
python multimodal_chat_websocket.py --host ${HOST} --port ${PORT}
