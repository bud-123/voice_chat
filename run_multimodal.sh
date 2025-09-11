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

# Run the multimodal chat
echo "🚀 Starting GPT-OSS Multimodal Chat..."
python multimodal_chat.py
