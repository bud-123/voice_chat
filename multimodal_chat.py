#!/usr/bin/env python3
"""
Multimodal AI Chat with GPT-OSS
Supports text, image, and audio input/output
"""

import os
import sys
import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
import threading
import queue
import time

# Core libraries
import httpx
import numpy as np
from PIL import Image
import cv2

# Audio libraries
try:
    import pygame
    import soundfile as sf
    import librosa
    import speech_recognition as sr
    from pydub import AudioSegment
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
            print(f"❌ API Error: {e}")
            return None
    
    async def close(self):
        await self.client.aclose()

class AudioProcessor:
    """Handle audio input and output"""
    
    def __init__(self):
        self.recognizer = sr.Recognizer() if AUDIO_AVAILABLE else None
        self.microphone = sr.Microphone() if AUDIO_AVAILABLE else None
        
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
                    print(f"⚠️ TTS initialization failed: {e}")
                    self.tts = None
    
    def listen_for_speech(self, timeout: int = 5) -> Optional[str]:
        """Listen for speech input"""
        if not AUDIO_AVAILABLE or not self.recognizer or not self.microphone:
            print("❌ Audio input not available")
            return None
        
        try:
            print("🎤 Listening...")
            with self.microphone as source:
                audio = self.recognizer.listen(source, timeout=timeout)
            
            print("🔄 Processing speech...")
            text = self.recognizer.recognize_google(audio)
            print(f"📝 Recognized: {text}")
            return text
        except sr.WaitTimeoutError:
            print("⏰ No speech detected")
            return None
        except sr.UnknownValueError:
            print("❓ Could not understand audio")
            return None
        except Exception as e:
            print(f"❌ Speech recognition error: {e}")
            return None
    
    def text_to_speech(self, text: str):
        """Convert text to speech"""
        if not self.tts:
            print("❌ TTS not available")
            return
        
        try:
            if hasattr(self.tts, 'tts'):  # Coqui TTS
                audio_path = "temp_audio.wav"
                self.tts.tts_to_file(text=text, file_path=audio_path)
                self.play_audio(audio_path)
                os.remove(audio_path)
            elif hasattr(self.tts, 'say'):  # pyttsx3
                self.tts.say(text)
                self.tts.runAndWait()
        except Exception as e:
            print(f"❌ TTS error: {e}")
    
    def play_audio(self, file_path: str):
        """Play audio file"""
        if not AUDIO_AVAILABLE:
            return
        
        try:
            pygame.mixer.init()
            pygame.mixer.music.load(file_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
        except Exception as e:
            print(f"❌ Audio playback error: {e}")

class ImageProcessor:
    """Handle image input and processing"""
    
    @staticmethod
    def load_image(image_path: str) -> Optional[Image.Image]:
        """Load image from file"""
        try:
            return Image.open(image_path)
        except Exception as e:
            print(f"❌ Error loading image: {e}")
            return None
    
    @staticmethod
    def image_to_base64(image: Image.Image) -> str:
        """Convert PIL Image to base64 string"""
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()
    
    @staticmethod
    def webcam_capture() -> Optional[Image.Image]:
        """Capture image from webcam"""
        try:
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return Image.fromarray(frame_rgb)
            return None
        except Exception as e:
            print(f"❌ Webcam capture error: {e}")
            return None
    
    @staticmethod
    def describe_image(image: Image.Image) -> str:
        """Generate a simple description of the image"""
        return f"Image: {image.size[0]}x{image.size[1]} pixels, Mode: {image.mode}"

class MultimodalChat:
    """Main multimodal chat application"""
    
    def __init__(self):
        self.gpt_client = GPTOSSClient()
        self.audio_processor = AudioProcessor()
        self.image_processor = ImageProcessor()
        self.conversation_history = []
        
    async def process_text_input(self, text: str) -> str:
        """Process text input and get response"""
        self.conversation_history.append({"role": "user", "content": text})
        
        response = await self.gpt_client.chat_completion(
            messages=self.conversation_history,
            max_tokens=500,
            temperature=0.7
        )
        
        if response and "choices" in response:
            assistant_message = response["choices"][0]["message"]["content"]
            self.conversation_history.append({"role": "assistant", "content": assistant_message})
            return assistant_message
        else:
            return "❌ Sorry, I couldn't process your request."
    
    async def process_image_input(self, image_path: str, question: str = "") -> str:
        """Process image input with optional question"""
        image = self.image_processor.load_image(image_path)
        if not image:
            return "❌ Could not load the image."
        
        # Create a description of the image
        image_desc = self.image_processor.describe_image(image)
        
        # Combine image description with user question
        user_message = f"I'm showing you an image. {image_desc}"
        if question:
            user_message += f" {question}"
        
        return await self.process_text_input(user_message)
    
    async def process_voice_input(self) -> str:
        """Process voice input"""
        text = self.audio_processor.listen_for_speech()
        if text:
            return await self.process_text_input(text)
        else:
            return "❌ Could not understand voice input."
    
    def speak_response(self, text: str):
        """Convert response to speech"""
        if TTS_AVAILABLE:
            # Run TTS in a separate thread to avoid blocking
            threading.Thread(target=self.audio_processor.text_to_speech, args=(text,)).start()
    
    async def interactive_session(self):
        """Run interactive chat session"""
        print("🤖 GPT-OSS Multimodal Chat")
        print("=" * 50)
        print("Commands:")
        print("  'quit' or 'exit' - Exit the chat")
        print("  'voice' - Use voice input")
        print("  'image <path>' - Analyze an image")
        print("  'webcam' - Capture from webcam")
        print("  'speak on/off' - Toggle speech output")
        print("=" * 50)
        
        speak_enabled = False
        
        while True:
            try:
                user_input = input("\n💬 You: ").strip()
                
                if user_input.lower() in ['quit', 'exit']:
                    print("👋 Goodbye!")
                    break
                
                elif user_input.lower() == 'voice':
                    if not AUDIO_AVAILABLE:
                        print("❌ Audio input not available")
                        continue
                    
                    response = await self.process_voice_input()
                    print(f"🤖 GPT-OSS: {response}")
                    
                    if speak_enabled:
                        self.speak_response(response)
                
                elif user_input.lower().startswith('image '):
                    image_path = user_input[6:].strip()
                    if not os.path.exists(image_path):
                        print(f"❌ Image file not found: {image_path}")
                        continue
                    
                    question = input("❓ What would you like to know about this image? (optional): ").strip()
                    response = await self.process_image_input(image_path, question)
                    print(f"🤖 GPT-OSS: {response}")
                    
                    if speak_enabled:
                        self.speak_response(response)
                
                elif user_input.lower() == 'webcam':
                    print("📸 Capturing from webcam...")
                    image = self.image_processor.webcam_capture()
                    if image:
                        # Save temporary image
                        temp_path = "temp_webcam.png"
                        image.save(temp_path)
                        
                        question = input("❓ What would you like to know about this image? (optional): ").strip()
                        response = await self.process_image_input(temp_path, question)
                        print(f"🤖 GPT-OSS: {response}")
                        
                        os.remove(temp_path)
                        
                        if speak_enabled:
                            self.speak_response(response)
                    else:
                        print("❌ Could not capture from webcam")
                
                elif user_input.lower() == 'speak on':
                    speak_enabled = True
                    print("🔊 Speech output enabled")
                
                elif user_input.lower() == 'speak off':
                    speak_enabled = False
                    print("🔇 Speech output disabled")
                
                elif user_input:
                    response = await self.process_text_input(user_input)
                    print(f"🤖 GPT-OSS: {response}")
                    
                    if speak_enabled:
                        self.speak_response(response)
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
        
        await self.gpt_client.close()

async def main():
    """Main entry point"""
    # Check if GPT-OSS server is running
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:8000/v1/models")
            print("✅ GPT-OSS server is running")
    except Exception:
        print("⚠️ GPT-OSS server not detected. Make sure it's running on http://localhost:8000")
        print("Run: docker run -p 8000:8000 your-gpt-oss-image")
        
    chat = MultimodalChat()
    await chat.interactive_session()

if __name__ == "__main__":
    asyncio.run(main())
