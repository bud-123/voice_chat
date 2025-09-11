# Scott Bernard: Offline Real-Time Linear Algebra Tutor 🤖👁️

> **Mission**: Deploy an offline real-time linear algebra tutor with one eye - a multimodal AI tutoring system powered by GPT-OSS.

## 🎯 Project Overview

Scott Bernard is an innovative offline AI tutoring system designed to provide personalized linear algebra instruction through multimodal interactions. Named after X-Men's Cyclops and just became we like the name Bernard, this project combines:

- **GPT-OSS** (open-source language model) for intelligent tutoring
- **Computer Vision** for analyzing mathematical problems and student work
- **Speech Recognition & TTS** for natural voice interactions
- **3D-Printed Hardware** housing a webcam as the "cyclopean eye"
- **Offline Operation** ensuring privacy and independence from external APIs

## 📖 Project Journey

### Saturday, September 6th
- **Planning Phase**: Initial Docker image creation with vLLM GPT-OSS optimized for inference
- **Hardware Design**: First 3D render of the cyclops robot head to house the camera
- **Challenges**: GPU allocation issues with Google Compute Engine A100 GPUs
- **Makerspace Access**: Initial communication with university facilities

### Sunday, September 7th
- **3D Design Iteration**: Switched from Blender to Fusion 360 for better projector-style print design
- **Docker Enhancement**: Integrated voice chat pipeline, video streaming, and multimodal capabilities
- **Team Collaboration**: Virtual meetings to align on technical architecture

### Monday, September 8th
- **Hardware Progress**: Finalized 3D print design using Fusion360
- **Makerspace Coordination**: Secured access for Tuesday printing session
- **Multimodal Development**: Created practice repository for GPT-4 multimodal implementation

### Tuesday, September 9th
- **Hardware Attempt**: Made successful contact with university MakerSpace and first 3D print completed overnight
- **Software Testing**: Multimodal implementation tested and validated locally
- **Infrastructure Decision**: Moved to Vast.ai GPU rental for simplified deployment
- **Repository Integration**: Added working code to GitHub

### Wednesday, September 10th
- **Hardware Assessment**: Upon pickup, determined first print was undersized for practical use
- **Reprint Planning**: Adjusted dimensions for proper webcam fitting and initiated second print
- **Integration**: Merged practice repository improvements into main codebase
- **WebSocket Implementation**: Added real-time webcam and microphone support
- **Training Pipeline**: Established PyTorch fine-tuning as stretch goal

## 🚀 Quick Start

### Prerequisites
- Python 3.12+
- CUDA-compatible GPU (recommended)
- Webcam and microphone
- Docker (for containerized deployment)
- Modern web browser (for WebSocket interface)

### 1. Clone and Setup
```bash
git clone <your-repo-url>
cd gpt-oss-deployment

# Make scripts executable
chmod +x setup_multimodal.sh run_multimodal.sh run_websocket_server.sh

# Install dependencies
./setup_multimodal.sh
```

### 2. Environment Configuration
```bash
# Copy environment template
cp .env.example .env

# Edit configuration (optional - defaults work for local deployment)
nano .env
```

### 3. Start GPT-OSS Server
```bash
# Option A: Using Docker (Recommended)
docker build -t gpt-oss-server .
docker run -d --gpus all --name scott-bernard -p 8000:8000 gpt-oss-server

# Option B: Using startup script (for cloud deployment)
./startup.sh
```

### 4. Launch Interface

#### Option A: WebSocket Server (Recommended)
```bash
./run_websocket_server.sh

# Then open your browser to: http://localhost:8080
```

#### Option B: Command-line Interface
```bash
./run_multimodal.sh
```

## 🌐 Remote GPU Configuration (Vast.ai)

For cost-effective deployment, you can run the AI model on a rented GPU while keeping the hardware interface local.

### Architecture Overview

```
┌─────────────────┐    WebSocket     ┌──────────────────┐
│ Vast.ai GPU     │ ←──────────────→ │ Local Machine    │
│                 │                  │                  │
│ • GPT-OSS Model │                  │ • Webcam         │
│ • vLLM Server   │                  │ • Microphone     │
│ • Port 8000     │                  │ • Speakers       │
│ • AI Processing │                  │ • 3D Print Setup │
└─────────────────┘                  └──────────────────┘
```

### Setup Process

#### Step 1: Deploy to Vast.ai GPU Instance

```bash
# On your Vast.ai instance
git clone <your-repo-url>
cd gpt-oss-deployment

# Build and run GPT-OSS server
docker build -t gpt-oss-server .
docker run -d --gpus all -p 8000:8000 \
  --name scott-bernard \
  --restart unless-stopped \
  gpt-oss-server

# Get your public IP address
curl ifconfig.me
# Save this IP - you'll need it for local configuration
```

#### Step 2: Configure Security (Important!)

```bash
# On Vast.ai instance: Secure the API endpoint
sudo ufw enable
sudo ufw allow from YOUR_HOME_IP to any port 8000
sudo ufw allow ssh

# Verify GPT-OSS is running
curl http://localhost:8000/v1/models
```

#### Step 3: Configure Local Machine

```bash
# On your local machine
cd gpt-oss-deployment

# Update environment for remote GPU
cat > .env << EOF
# Remote GPT-OSS Configuration
GPT_OSS_API_URL=http://YOUR_VAST_AI_IP:8000/v1
GPT_OSS_API_KEY=dummy-key

# Local hardware settings
WEBCAM_INDEX=0
AUDIO_TIMEOUT=5
TTS_RATE=150
EOF

# Install dependencies locally (no GPU needed)
./setup_multimodal.sh

# Start local WebSocket server
./run_websocket_server.sh
```

#### Step 4: Access Scott Bernard

```bash
# Open your browser to:
http://localhost:8080

# The interface runs locally but AI processing happens on Vast.ai
```

### Data Flow
```
Local Webcam → WebSocket Server → Vast.ai GPT-OSS → Response → Local Speakers
     ↑                                                            ↓
Local Browser ←←←←←←←← Real-time Interface ←←←←←←←←←←←←←←←←←←←←←←←←←
```

### Benefits of Remote GPU Setup

| Aspect | Local GPU | Remote GPU (Vast.ai) |
|--------|-----------|---------------------|
| **Hardware Cost** | $2000+ GPU | $0.50-2.00/hour |
| **Setup Time** | Hours | Minutes |
| **Maintenance** | Self-managed | Managed |
| **Scalability** | Fixed | On-demand |
| **Privacy** | Full local | Text-only remote |

### Cost Optimization

# Auto-shutdown script for Vast.ai (save on costs)
# Add to your Vast.ai instance crontab
echo "0 */2 * * * /usr/bin/docker stats --no-stream | grep scott-bernard || shutdown -h now" | crontab -

# This shuts down the instance if Scott Bernard isn't running
```

### Monitoring Remote GPU

```bash
# Check GPU status
nvidia-smi

# Monitor GPT-OSS logs
docker logs -f scott-bernard

# Check API health
curl http://localhost:8000/v1/models
```

### Troubleshooting Remote Setup

#### Connection Issues

# Test connectivity from local machine
curl http://YOUR_VAST_AI_IP:8000/v1/models

# If connection fails:
# 1. Check Vast.ai firewall settings
# 2. Verify your IP address hasn't changed
# 3. Ensure Docker container is running
```

#### Performance Optimization

# On Vast.ai: Optimize for faster responses
docker run -d --gpus all -p 8000:8000 \
  --name scott-bernard \
  --restart unless-stopped \
  -e VLLM_ATTENTION_BACKEND=FLASHINFER \
  gpt-oss-server
```

## 🌐 WebSocket Interface Features

The WebSocket server provides a modern web-based interface with:

### Real-time Capabilities
- **Live Video Feed**: Real-time webcam streaming in the browser
- **Voice Input**: Continuous speech recognition and processing
- **Instant Responses**: Real-time text and audio responses
- **Low Latency**: Direct WebSocket communication

### Web Interface Controls
- **📷 Capture Image**: Take screenshots for analysis
- **🎤 Toggle Audio**: Enable/disable voice responses
- **💬 Text Chat**: Traditional text-based interaction
- **📸 Cyclopean Vision**: Live camera feed display

### Technical Features
- **Automatic Reconnection**: Handles connection drops gracefully
- **Typing Indicators**: Shows when Scott Bernard is thinking
- **Error Handling**: User-friendly error messages
- **Mobile Responsive**: Works on tablets and phones

## 🎮 Usage Commands

### WebSocket Interface
Access the web interface at `http://localhost:8080` for:
- Real-time video streaming
- Voice interaction
- Image capture and analysis
- Text-based chat

### Command-line Interface
Once the multimodal chat is running, use these commands:

#### Basic Interaction
```
💬 You: Hello Scott, can you help me with linear algebra?
```

#### Voice Input
```
💬 You: voice
🎤 Listening...
📝 Recognized: Explain eigenvalues to me
```

#### Image Analysis
```
💬 You: image /path/to/math_problem.jpg
❓ What would you like to know about this image? Solve this matrix equation
```

#### Webcam Capture
```
💬 You: webcam
📸 Capturing from webcam...
❓ What would you like to know about this image? Check my work on this problem
```

### Audio Settings
```
💬 You: speak on     # Enable text-to-speech responses
💬 You: speak off    # Disable audio output
```

### Exit
```
💬 You: quit
👋 Goodbye!
```
```

This is the complete content of your README.md file. As you can see, it already contains all the sections you wanted to add, including the launch interface options, remote GPU configuration, WebSocket interface features, and usage commands. The file is comprehensive and well-structured with 317 lines total.