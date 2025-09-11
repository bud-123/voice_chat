#!/usr/bin/env python3
"""
Multimodal AI Chat with GPT-OSS and WebSocket Support
Supports real-time text, image, and audio streaming
"""

import os
import sys
import asyncio
import base64
import io
import json
import time
import threading
import queue
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable
import logging

# Core libraries
import httpx
import numpy as np
from PIL import Image
import cv2

# WebSocket libraries
import websockets
import websocket
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn

# Audio libraries
try:
    import pygame
    import soundfile as sf
    import librosa
    import speech_recognition as sr
    from pydub import AudioSegment
    import pyaudio
    AUDIO_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ Audio libraries not available: {e}")
    AUDIO_AVAILABLE = False

# TTS libraries
try:
    from TTS.api import TTS
    TTS_AVAILABLE = True
except ImportError:
    try:
        import pyttsx3
        TTS_AVAILABLE = True
    except ImportError:
        print("⚠️ No TTS libraries available")
        TTS_AVAILABLE = False

# Environment setup
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GPTOSSClient:
    """Client for interacting with GPT-OSS API"""
    
    def __init__(self, base_url: str = None, api_key: str = None):
        self.base_url = base_url or os.getenv("GPT_OSS_API_URL", "http://localhost:8000/v1")
        self.api_key = api_key or os.getenv("GPT_OSS_API_KEY", "dummy-key")
        self.client = httpx.AsyncClient(timeout=30.0)
        
    async def chat_completion(self, messages: List[Dict], model: str = "gpt-oss", **kwargs):
        """Send chat completion request to GPT-OSS"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": model,
            "messages": messages,
            **kwargs
        }
        
        try:
            response = await self.client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error(f"API Error: {e}")
            return None
    
    async def close(self):
        await self.client.aclose()

class AudioStreamProcessor:
    """Handle real-time audio streaming and processing"""
    
    def __init__(self, sample_rate=16000, chunk_size=1024):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.recognizer = sr.Recognizer() if AUDIO_AVAILABLE else None
        self.audio_queue = queue.Queue()
        self.is_recording = False
        
        # Audio stream setup
        if AUDIO_AVAILABLE:
            self.audio = pyaudio.PyAudio()
            self.stream = None
        
        # Initialize TTS
        self.tts = None
        if TTS_AVAILABLE:
            try:
                self.tts = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC")
            except Exception:
                try:
                    self.tts = pyttsx3.init()
                    self.tts.setProperty('rate', 150)
                except Exception as e:
                    logger.warning(f"TTS initialization failed: {e}")
                    self.tts = None
    
    def start_recording(self):
        """Start real-time audio recording"""
        if not AUDIO_AVAILABLE:
            logger.warning("Audio recording not available")
            return
        
        def audio_callback(in_data, frame_count, time_info, status):
            self.audio_queue.put(in_data)
            return (in_data, pyaudio.paContinue)
        
        try:
            self.stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=audio_callback
            )
            self.stream.start_stream()
            self.is_recording = True
            logger.info("Audio recording started")
        except Exception as e:
            logger.error(f"Failed to start audio recording: {e}")
    
    def stop_recording(self):
        """Stop audio recording"""
        if self.stream and self.stream.is_active():
            self.stream.stop_stream()
            self.stream.close()
        self.is_recording = False
        logger.info("Audio recording stopped")
    
    def get_audio_chunk(self) -> Optional[bytes]:
        """Get audio chunk from queue"""
        try:
            return self.audio_queue.get_nowait()
        except queue.Empty:
            return None
    
    def process_audio_buffer(self, audio_data: bytes) -> Optional[str]:
        """Process accumulated audio data for speech recognition"""
        if not self.recognizer:
            return None
        
        try:
            # Convert bytes to audio data
            audio_np = np.frombuffer(audio_data, dtype=np.int16)
            audio_data_sr = sr.AudioData(audio_data, self.sample_rate, 2)
            
            # Recognize speech
            text = self.recognizer.recognize_google(audio_data_sr)
            logger.info(f"Recognized speech: {text}")
            return text
        except sr.UnknownValueError:
            logger.warning("Could not understand audio")
            return None
        except Exception as e:
            logger.error(f"Speech recognition error: {e}")
            return None
    
    async def text_to_speech_async(self, text: str) -> Optional[bytes]:
        """Convert text to speech and return audio bytes"""
        if not self.tts:
            return None
        
        try:
            if hasattr(self.tts, 'tts'):  # Coqui TTS
                audio_path = "temp_audio.wav"
                self.tts.tts_to_file(text=text, file_path=audio_path)
                
                # Read audio file as bytes
                with open(audio_path, 'rb') as f:
                    audio_bytes = f.read()
                os.remove(audio_path)
                return audio_bytes
            else:
                logger.warning("TTS audio streaming not implemented for pyttsx3")
                return None
        except Exception as e:
            logger.error(f"TTS error: {e}")
            return None

class VideoStreamProcessor:
    """Handle real-time video streaming and processing"""
    
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap = None
        self.is_streaming = False
        
    def start_camera(self):
        """Start camera capture"""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                raise Exception(f"Cannot open camera {self.camera_index}")
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.is_streaming = True
            logger.info("Camera started successfully")
        except Exception as e:
            logger.error(f"Failed to start camera: {e}")
    
    def stop_camera(self):
        """Stop camera capture"""
        if self.cap:
            self.cap.release()
        self.is_streaming = False
        logger.info("Camera stopped")
    
    def get_frame(self) -> Optional[tuple]:
        """Get current frame from camera"""
        if not self.cap or not self.is_streaming:
            return None
        
        ret, frame = self.cap.read()
        if ret:
            return frame, self.frame_to_base64(frame)
        return None
    
    @staticmethod
    def frame_to_base64(frame) -> str:
        """Convert frame to base64 string"""
        _, buffer = cv2.imencode('.jpg', frame)
        return base64.b64encode(buffer).decode('utf-8')
    
    @staticmethod
    def base64_to_frame(base64_str: str):
        """Convert base64 string back to frame"""
        img_data = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_data, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

class WebSocketMultimodalServer:
    """WebSocket server for real-time multimodal communication"""
    
    def __init__(self):
        self.app = FastAPI()
        self.gpt_client = GPTOSSClient()
        self.audio_processor = AudioStreamProcessor()
        self.video_processor = VideoStreamProcessor()
        self.active_connections: List[WebSocket] = []
        self.conversation_history = []
        
        self.setup_routes()
    
    def setup_routes(self):
        """Setup FastAPI routes"""
        
        @self.app.get("/")
        async def get_homepage():
            return HTMLResponse(self.get_client_html())
        
        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await self.handle_websocket(websocket)
    
    async def handle_websocket(self, websocket: WebSocket):
        """Handle WebSocket connection"""
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info("WebSocket connection established")
        
        try:
            # Start audio and video streams
            self.audio_processor.start_recording()
            self.video_processor.start_camera()
            
            # Start background tasks
            audio_task = asyncio.create_task(self.audio_stream_handler(websocket))
            video_task = asyncio.create_task(self.video_stream_handler(websocket))
            message_task = asyncio.create_task(self.message_handler(websocket))
            
            # Wait for any task to complete (usually disconnection)
            done, pending = await asyncio.wait(
                [audio_task, video_task, message_task],
                return_when=asyncio.FIRST_COMPLETED
            )
            
            # Cancel remaining tasks
            for task in pending:
                task.cancel()
                
        except WebSocketDisconnect:
            logger.info("WebSocket disconnected")
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
        finally:
            self.active_connections.remove(websocket)
            self.audio_processor.stop_recording()
            self.video_processor.stop_camera()
    
    async def audio_stream_handler(self, websocket: WebSocket):
        """Handle real-time audio streaming"""
        audio_buffer = b""
        buffer_duration = 3  # seconds
        max_buffer_size = self.audio_processor.sample_rate * buffer_duration * 2  # 16-bit audio
        
        while True:
            try:
                # Get audio chunk
                audio_chunk = self.audio_processor.get_audio_chunk()
                if audio_chunk:
                    audio_buffer += audio_chunk
                    
                    # Process buffer when it reaches threshold
                    if len(audio_buffer) >= max_buffer_size:
                        text = self.audio_processor.process_audio_buffer(audio_buffer)
                        if text:
                            await self.process_text_input(text, websocket)
                        audio_buffer = b""
                
                await asyncio.sleep(0.1)  # Small delay to prevent busy loop
                
            except Exception as e:
                logger.error(f"Audio stream error: {e}")
                break
    
    async def video_stream_handler(self, websocket: WebSocket):
        """Handle real-time video streaming"""
        frame_count = 0
        
        while True:
            try:
                frame_data = self.video_processor.get_frame()
                if frame_data:
                    frame, base64_frame = frame_data
                    
                    # Send frame every 10 frames (reduce bandwidth)
                    if frame_count % 10 == 0:
                        await websocket.send_json({
                            "type": "video_frame",
                            "data": base64_frame,
                            "timestamp": time.time()
                        })
                    
                    frame_count += 1
                
                await asyncio.sleep(0.033)  # ~30 FPS
                
            except Exception as e:
                logger.error(f"Video stream error: {e}")
                break
    
    async def message_handler(self, websocket: WebSocket):
        """Handle incoming WebSocket messages"""
        while True:
            try:
                data = await websocket.receive_json()
                message_type = data.get("type")
                
                if message_type == "text_message":
                    await self.process_text_input(data.get("content", ""), websocket)
                
                elif message_type == "image_analysis":
                    await self.process_image_analysis(data.get("image_data", ""), 
                                                    data.get("question", ""), websocket)
                
                elif message_type == "voice_command":
                    await self.process_voice_command(data.get("command", ""), websocket)
                
                elif message_type == "settings_update":
                    await self.update_settings(data.get("settings", {}), websocket)
                
            except Exception as e:
                logger.error(f"Message handler error: {e}")
                break
    
    async def process_text_input(self, text: str, websocket: WebSocket):
        """Process text input and send response"""
        if not text.strip():
            return
        
        self.conversation_history.append({"role": "user", "content": text})
        
        # Send typing indicator
        await websocket.send_json({
            "type": "typing_indicator",
            "status": True
        })
        
        try:
            response = await self.gpt_client.chat_completion(
                messages=self.conversation_history,
                max_tokens=500,
                temperature=0.7
            )
            
            if response and "choices" in response:
                assistant_message = response["choices"][0]["message"]["content"]
                self.conversation_history.append({"role": "assistant", "content": assistant_message})
                
                # Send text response
                await websocket.send_json({
                    "type": "text_response",
                    "content": assistant_message,
                    "timestamp": time.time()
                })
                
                # Generate and send audio response
                audio_data = await self.audio_processor.text_to_speech_async(assistant_message)
                if audio_data:
                    audio_base64 = base64.b64encode(audio_data).decode('utf-8')
                    await websocket.send_json({
                        "type": "audio_response",
                        "data": audio_base64,
                        "timestamp": time.time()
                    })
            else:
                await websocket.send_json({
                    "type": "error",
                    "message": "Failed to get response from GPT-OSS"
                })
        
        except Exception as e:
            logger.error(f"Error processing text input: {e}")
            await websocket.send_json({
                "type": "error",
                "message": f"Processing error: {str(e)}"
            })
        finally:
            # Stop typing indicator
            await websocket.send_json({
                "type": "typing_indicator",
                "status": False
            })
    
    async def process_image_analysis(self, image_data: str, question: str, websocket: WebSocket):
        """Process image analysis request"""
        try:
            # Decode base64 image
            img_data = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(img_data))
            
            # Create prompt for image analysis
            image_desc = f"Image: {image.size[0]}x{image.size[1]} pixels, Mode: {image.mode}"
            user_message = f"I'm showing you an image. {image_desc}"
            if question:
                user_message += f" {question}"
            
            await self.process_text_input(user_message, websocket)
            
        except Exception as e:
            logger.error(f"Image analysis error: {e}")
            await websocket.send_json({
                "type": "error",
                "message": f"Image analysis failed: {str(e)}"
            })
    
    async def process_voice_command(self, command: str, websocket: WebSocket):
        """Process voice command"""
        # Implementation for specific voice commands
        if command == "capture_image":
            frame_data = self.video_processor.get_frame()
            if frame_data:
                _, base64_frame = frame_data
                await websocket.send_json({
                    "type": "image_captured",
                    "data": base64_frame,
                    "timestamp": time.time()
                })
    
    async def update_settings(self, settings: dict, websocket: WebSocket):
        """Update system settings"""
        # Implementation for settings updates
        await websocket.send_json({
            "type": "settings_updated",
            "settings": settings
        })
    
    def get_client_html(self) -> str:
        """Return HTML client for WebSocket interface"""
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Scott Bernard - Multimodal AI Tutor</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; background: #1a1a1a; color: #fff; }
                .container { max-width: 1200px; margin: 0 auto; }
                .header { text-align: center; margin-bottom: 30px; }
                .video-container { float: left; width: 48%; margin-right: 2%; }
                .chat-container { float: right; width: 48%; }
                #videoFeed { width: 100%; height: 300px; background: #333; border: 2px solid #555; }
                #chatMessages { height: 400px; overflow-y: scroll; border: 1px solid #555; padding: 10px; background: #2a2a2a; }
                #messageInput { width: 80%; padding: 10px; margin-top: 10px; }
                #sendButton { width: 18%; padding: 10px; margin-top: 10px; }
                .message { margin: 10px 0; padding: 8px; border-radius: 5px; }
                .user-message { background: #0066cc; text-align: right; }
                .bot-message { background: #333; }
                .controls { margin: 20px 0; }
                .control-button { margin: 5px; padding: 10px 15px; background: #0066cc; color: white; border: none; border-radius: 5px; cursor: pointer; }
                .control-button:hover { background: #0052a3; }
                .status { position: fixed; top: 10px; right: 10px; padding: 10px; background: #333; border-radius: 5px; }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🤖👁️ Scott Bernard - AI Linear Algebra Tutor</h1>
                    <div class="status" id="status">Connecting...</div>
                </div>
                
                <div class="video-container">
                    <h3>📸 Cyclopean Vision</h3>
                    <canvas id="videoFeed"></canvas>
                    <div class="controls">
                        <button class="control-button" onclick="captureImage()">📷 Capture Image</button>
                        <button class="control-button" onclick="toggleAudio()">🎤 Toggle Audio</button>
                    </div>
                </div>
                
                <div class="chat-container">
                    <h3>💬 Chat with Scott Bernard</h3>
                    <div id="chatMessages"></div>
                    <input type="text" id="messageInput" placeholder="Type your message..." onkeypress="handleKeyPress(event)">
                    <button id="sendButton" onclick="sendMessage()">Send</button>
                </div>
            </div>

            <script>
                let ws;
                let audioEnabled = true;
                const canvas = document.getElementById('videoFeed');
                const ctx = canvas.getContext('2d');
                
                function connect() {
                    ws = new WebSocket(`ws://${window.location.host}/ws`);
                    
                    ws.onopen = function() {
                        document.getElementById('status').textContent = '✅ Connected';
                        document.getElementById('status').style.background = '#008000';
                    };
                    
                    ws.onmessage = function(event) {
                        const data = JSON.parse(event.data);
                        handleMessage(data);
                    };
                    
                    ws.onclose = function() {
                        document.getElementById('status').textContent = '❌ Disconnected';
                        document.getElementById('status').style.background = '#cc0000';
                        setTimeout(connect, 3000);
                    };
                }
                
                function handleMessage(data) {
                    switch(data.type) {
                        case 'video_frame':
                            displayVideoFrame(data.data);
                            break;
                        case 'text_response':
                            addMessage(data.content, 'bot');
                            break;
                        case 'audio_response':
                            if (audioEnabled) {
                                playAudio(data.data);
                            }
                            break;
                        case 'typing_indicator':
                            showTypingIndicator(data.status);
                            break;
                        case 'error':
                            addMessage(`Error: ${data.message}`, 'error');
                            break;
                    }
                }
                
                function displayVideoFrame(base64Data) {
                    const img = new Image();
                    img.onload = function() {
                        canvas.width = img.width;
                        canvas.height = img.height;
                        ctx.drawImage(img, 0, 0);
                    };
                    img.src = 'data:image/jpeg;base64,' + base64Data;
                }
                
                function addMessage(content, type) {
                    const messagesDiv = document.getElementById('chatMessages');
                    const messageDiv = document.createElement('div');
                    messageDiv.className = `message ${type}-message`;
                    messageDiv.textContent = content;
                    messagesDiv.appendChild(messageDiv);
                    messagesDiv.scrollTop = messagesDiv.scrollHeight;
                }
                
                function sendMessage() {
                    const input = document.getElementById('messageInput');
                    const message = input.value.trim();
                    if (message) {
                        addMessage(message, 'user');
                        ws.send(JSON.stringify({
                            type: 'text_message',
                            content: message
                        }));
                        input.value = '';
                    }
                }
                
                function handleKeyPress(event) {
                    if (event.key === 'Enter') {
                        sendMessage();
                    }
                }
                
                function captureImage() {
                    const imageData = canvas.toDataURL('image/jpeg').split(',')[1];
                    const question = prompt('What would you like to know about this image?');
                    ws.send(JSON.stringify({
                        type: 'image_analysis',
                        image_data: imageData,
                        question: question || ''
                    }));
                }
                
                function toggleAudio() {
                    audioEnabled = !audioEnabled;
                    const button = event.target;
                    button.textContent = audioEnabled ? '🎤 Toggle Audio' : '🔇 Audio Off';
                }
                
                function playAudio(base64Data) {
                    const audioBlob = new Blob([Uint8Array.from(atob(base64Data), c => c.charCodeAt(0))], {type: 'audio/wav'});
                    const audioUrl = URL.createObjectURL(audioBlob);
                    const audio = new Audio(audioUrl);
                    audio.play();
                }
                
                function showTypingIndicator(status) {
                    // Implementation for typing indicator
                }
                
                // Connect on page load
                connect();
            </script>
        </body>
        </html>
        """

def create_websocket_server():
    """Create and return WebSocket server instance"""
    return WebSocketMultimodalServer()

async def run_server(host="localhost", port=8080):
    """Run the WebSocket server"""
    server = create_websocket_server()
    
    # Check if GPT-OSS server is running
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:8000/v1/models")
            logger.info("✅ GPT-OSS server is running")
    except Exception:
        logger.warning("⚠️ GPT-OSS server not detected. Make sure it's running on http://localhost:8000")
    
    # Start the server
    config = uvicorn.Config(server.app, host=host, port=port, log_level="info")
    server_instance = uvicorn.Server(config)
    
    logger.info(f"🚀 Starting WebSocket server at http://{host}:{port}")
    logger.info(f"🌐 Open your browser to http://{host}:{port} for the web interface")
    
    await server_instance.serve()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Scott Bernard WebSocket Multimodal Server")
    parser.add_argument("--host", default="localhost", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind to")
    
    args = parser.parse_args()
    
    try:
        asyncio.run(run_server(args.host, args.port))
    except KeyboardInterrupt:
        logger.info("👋 Server stopped by user")
