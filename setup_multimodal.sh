#!/bin/bash

echo "🔧 Setting up Multimodal AI Chat with GPT-OSS and WebSocket support..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv-multimodal" ]; then
    echo "🔄 Creating virtual environment..."
    python3 -m venv venv-multimodal
fi

# Activate virtual environment
source venv-multimodal/bin/activate
echo "✅ Activated virtual environment"

# Upgrade pip and setuptools first
echo "⬆️ Upgrading pip and setuptools..."
pip install --upgrade pip setuptools wheel

# Install uv for better package management
echo "📦 Installing uv package manager..."
pip install uv

# Completely clean up problematic packages
echo "🗑️ Removing ALL potentially conflicting packages..."
pip uninstall -y httpx httpcore h11 anyio sniffio certifi urllib3

# Install HTTP dependencies in specific order with exact compatible versions
echo "🔗 Installing HTTP stack with compatible versions..."
pip install "certifi>=2023.7.22"
pip install "sniffio>=1.3.0"
pip install "anyio>=3.7.1,<5.0.0"
pip install "h11>=0.14.0,<1.0.0"
pip install "httpcore>=0.18.0,<1.0.0"
pip install "httpx>=0.24.1,<0.26.0"

# Install WebSocket dependencies
echo "🌐 Installing WebSocket and web server dependencies..."
pip install "websockets>=12.0"
pip install "websocket-client>=1.6.0"
pip install "fastapi>=0.104.0"
pip install "uvicorn>=0.24.0"

# Install PyTorch and related ML libraries
echo "🧠 Installing PyTorch and ML libraries..."
pip install torch>=2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install transformers>=4.30.0 datasets accelerate

# Install multimedia packages
echo "🎵 Installing multimedia packages..."
pip install pygame soundfile librosa pydub

# Install remaining requirements
echo "📋 Installing remaining requirements..."
pip install -r requirements-multimodal.txt --force-reinstall

# Test installations
echo "🧪 Testing critical imports..."
python3 -c "
import sys
print(f'Python version: {sys.version}')

# Test PyTorch
try:
    import torch
    print(f'✅ PyTorch import successful - version: {torch.__version__}')
    print(f'✅ CUDA available: {torch.cuda.is_available()}')
except Exception as e:
    print(f'❌ PyTorch error: {e}')
    sys.exit(1)

# Test Transformers
try:
    import transformers
    print(f'✅ Transformers import successful - version: {transformers.__version__}')
except Exception as e:
    print(f'❌ Transformers error: {e}')
    sys.exit(1)

# Test HTTP client
try:
    import httpx
    print(f'✅ HTTPX import successful - version: {httpx.__version__}')
except Exception as e:
    print(f'❌ HTTPX error: {e}')

# Test WebSocket libraries
try:
    import websockets
    print(f'✅ WebSockets import successful - version: {websockets.__version__}')
except Exception as e:
    print(f'❌ WebSockets error: {e}')

try:
    import fastapi
    print(f'✅ FastAPI import successful - version: {fastapi.__version__}')
except Exception as e:
    print(f'❌ FastAPI error: {e}')

try:
    import uvicorn
    print(f'✅ Uvicorn import successful - version: {uvicorn.__version__}')
except Exception as e:
    print(f'❌ Uvicorn error: {e}')

# Test other critical imports
try:
    import cv2
    print('✅ OpenCV import successful')
except ImportError:
    print('❌ OpenCV import failed')

try:
    import pygame
    print('✅ Pygame import successful')
except ImportError:
    print('❌ Pygame import failed')

try:
    from TTS.api import TTS
    print('✅ TTS import successful')
except ImportError as e:
    print(f'⚠️ TTS import failed: {e}')

try:
    import speech_recognition as sr
    print('✅ Speech Recognition import successful')
except ImportError:
    print('❌ Speech Recognition import failed')

try:
    import pyaudio
    print('✅ PyAudio import successful')
except ImportError as e:
    print(f'⚠️ PyAudio import failed: {e}')
"

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Setup completed successfully!"
    echo ""
    echo "Available run options:"
    echo "1. Command-line interface: ./run_multimodal.sh"
    echo "2. WebSocket server (recommended): ./run_websocket_server.sh"
    echo ""
    echo "For WebSocket server:"
    echo "- Server will start at http://localhost:8080"
    echo "- Open the URL in your browser for the web interface"
    echo "- Real-time video and audio streaming included"
    echo ""
    echo "Make sure your .env file contains your GPT_OSS_API_URL (default: http://localhost:8000/v1)"
else
    echo ""
    echo "❌ Setup encountered errors. Please check the output above."
fi
