import asyncio
import os
import threading
import httpx
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import math
import sys
from openai import AsyncOpenAI
from dotenv import load_dotenv
import time
import speech_recognition as sr
import pyttsx3
import queue
from subprocess import call
from threading import Thread, Event
import logging

# Suppress unnecessary logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

# Environment setup
os.environ['SDL_VIDEODRIVER'] = 'windib'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

# Load environment variables
load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')
if not api_key:
    print("[OpenAI] API key not found. Please set OPENAI_API_KEY in your .env file.")
    sys.exit(1)

# Initialize async OpenAI client
async_openai_client = AsyncOpenAI(api_key=api_key,http_client=httpx.AsyncClient(proxy=None))
print("[OpenAI] Async API client initialized successfully.")

# Initialize Pygame
pygame.init()
display = (800, 600)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 2)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 1)
pygame.display.set_mode(display, DOUBLEBUF|OPENGL)

# Set up OpenGL
glEnable(GL_DEPTH_TEST)
glMatrixMode(GL_PROJECTION)
glLoadIdentity()
gluPerspective(45, (display[0]/display[1]), 0.1, 50.0)
glMatrixMode(GL_MODELVIEW)

# Set up lighting
glEnable(GL_LIGHTING)
glEnable(GL_LIGHT0)
glLightfv(GL_LIGHT0, GL_POSITION, [0, 5, 5, 1])
glLightfv(GL_LIGHT0, GL_AMBIENT, [0.5, 0.5, 0.5, 1])
glLightfv(GL_LIGHT0, GL_DIFFUSE, [1.0, 1.0, 1.0, 1])

# Enable blending
glEnable(GL_BLEND)
glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

# Initial camera position
glTranslatef(0.0, 0.0, -5)

# Constants
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
FPS = 60

# Menu constants
TITLE = "Venture Builder AI"
SUBTITLE = "Our Digital Employees"
MENU_TEXT_COLOR = (0, 255, 0)

class VoiceRecognitionSystem:
    """Handles speech recognition from microphone"""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = None
        self.is_listening = False
        self.recognition_thread = None
        self.audio_queue = queue.Queue()
        self.stop_listening = Event()
        
        # Initialize microphone with better error handling
        try:
            # Check if microphone devices are available
            mic_list = sr.Microphone.list_microphone_names()
            if not mic_list:
                print("[VoiceRecognition] No microphone devices found")
                self.microphone = None
                return
                
            print(f"[VoiceRecognition] Found {len(mic_list)} microphone(s)")
            
            # Try to initialize microphone
            self.microphone = sr.Microphone()
            
            # Test microphone access
            try:
                with self.microphone as source:
                    print("[VoiceRecognition] Calibrating microphone...")
                    self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                    print("[VoiceRecognition] Microphone calibrated successfully")
            except Exception as calibration_error:
                print(f"[VoiceRecognition] Microphone calibration failed: {calibration_error}")
                self.microphone = None
                
        except Exception as e:
            print(f"[VoiceRecognition] Failed to initialize microphone: {e}")
            print("[VoiceRecognition] Voice input will be disabled, but TTS will still work")
            self.microphone = None
    
    def start_listening(self):
        """Start continuous listening in background thread"""
        if not self.microphone:
            print("[VoiceRecognition] No microphone available")
            return False
            
        if self.is_listening:
            return True
            
        self.is_listening = True
        self.stop_listening.clear()
        self.recognition_thread = Thread(target=self._listen_continuously, daemon=True)
        self.recognition_thread.start()
        print("[VoiceRecognition] Started listening...")
        return True
    
    def stop_listening_now(self):
        """Stop listening"""
        self.is_listening = False
        self.stop_listening.set()
        if self.recognition_thread and self.recognition_thread.is_alive():
            self.recognition_thread.join(timeout=1.0)
        print("[VoiceRecognition] Stopped listening")
    
    def _listen_continuously(self):
        """Background thread for continuous speech recognition"""
        while self.is_listening and not self.stop_listening.is_set():
            try:
                with self.microphone as source:
                    # Listen for audio with timeout
                    audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=5)
                
                # Try to recognize speech
                try:
                    text = self.recognizer.recognize_google(audio, language='en-US')
                    if text.strip():
                        self.audio_queue.put(text)
                        print(f"[VoiceRecognition] Recognized: {text}")
                except sr.UnknownValueError:
                    # No speech detected, continue
                    pass
                except sr.RequestError as e:
                    print(f"[VoiceRecognition] Recognition service error: {e}")
                    time.sleep(1)
                    
            except sr.WaitTimeoutError:
                # Timeout is normal, continue listening
                pass
            except Exception as e:
                print(f"[VoiceRecognition] Error in listening thread: {e}")
                time.sleep(1)
    
    def get_recognized_text(self):
        """Get recognized text from queue (non-blocking)"""
        try:
            return self.audio_queue.get_nowait()
        except queue.Empty:
            return None

class TextToSpeechSystem:
    """Handles text-to-speech for NPC responses"""
    
    def __init__(self):
        self.engine = None
        self.is_speaking = False
        self.speech_queue = queue.Queue()
        self.speech_thread = None
        self.stop_speaking = Event()
        
        try:
            self.engine = pyttsx3.init()
            # Configure voice settings
            voices = self.engine.getProperty('voices')
            if voices:
                # Try to use a female voice for HR, male for CEO
                self.voices = {
                    'HR': voices[1] if len(voices) > 1 else voices[0],  # Usually female
                    'CEO': voices[0] if len(voices) > 0 else None       # Usually male
                }
            else:
                self.voices = {'HR': None, 'CEO': None}
            
            # Set speech rate
            self.engine.setProperty('rate', 180)  # Words per minute
            self.engine.setProperty('volume', 0.9)  # Volume level
            
            print("[TextToSpeech] TTS engine initialized successfully")
            
        except Exception as e:
            print(f"[TextToSpeech] Failed to initialize TTS: {e}")
    
    def start_speech_thread(self):
        """Start the speech processing thread"""
        if not self.speech_thread or not self.speech_thread.is_alive():
            self.stop_speaking.clear()
            self.speech_thread = Thread(target=self._speech_worker, daemon=True)
            self.speech_thread.start()
    
    def speak(self, text, voice_type="HR"):
        """Add text to speech queue"""
        if not self.engine:
            print("[TextToSpeech] TTS engine not available")
            return
        
        print(f"[TextToSpeech] Queuing speech ({voice_type}): {text[:30]}...")
        self.speech_queue.put((text, voice_type))
        self.start_speech_thread()
    
    def _speech_worker(self):
        """Background thread for processing TTS queue"""
        while not self.stop_speaking.is_set():
            try:
                # Get next item from queue with timeout
                text, voice_type = self.speech_queue.get(timeout=1)
                
                if text.strip():
                    self.is_speaking = True
                    print(f"[TextToSpeech] Starting speech ({voice_type}): {text[:50]}...")
                    
                    # Set voice based on NPC type
                    if voice_type in self.voices and self.voices[voice_type]:
                        self.engine.setProperty('voice', self.voices[voice_type].id)
                    
                    # Speak the text
                    # self.engine.say(text)
                    # self.engine.runAndWait()
                    call([sys.executable, "speak.py", text, voice_type])
                    
                    print(f"[TextToSpeech] Finished speaking ({voice_type})")
                    self.is_speaking = False
                    
            except queue.Empty:
                # No items in queue, continue
                continue
            except Exception as e:
                print(f"[TextToSpeech] Error in speech worker: {e}")
                self.is_speaking = False
                # Don't break the loop, continue processing
    
    def stop_all_speech(self):
        """Stop all speech and clear queue"""
        self.stop_speaking.set()
        
        # Clear the queue
        while not self.speech_queue.empty():
            try:
                self.speech_queue.get_nowait()
            except queue.Empty:
                break
        
        if self.engine:
            try:
                self.engine.stop()
            except:
                pass
        
        self.is_speaking = False
        print("[TextToSpeech] Stopped all speech")

def draw_cube():
    vertices = [
        [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5,  0.5], [-0.5,  0.5,  0.5],
        [-0.5, -0.5, -0.5], [-0.5,  0.5, -0.5], [ 0.5,  0.5, -0.5], [ 0.5, -0.5, -0.5],
    ]
    
    surfaces = [
        [0, 1, 2, 3], [3, 2, 6, 5], [0, 3, 5, 4],
        [1, 7, 6, 2], [4, 5, 6, 7], [0, 4, 7, 1],
    ]
    
    glBegin(GL_QUADS)
    for surface in surfaces:
        glNormal3f(0, 0, 1)
        for vertex in surface:
            glVertex3fv(vertices[vertex])
    glEnd()

def draw_sphere(radius, slices, stacks):
    for i in range(stacks):
        lat0 = math.pi * (-0.5 + float(i) / stacks)
        z0 = math.sin(lat0)
        zr0 = math.cos(lat0)
        
        lat1 = math.pi * (-0.5 + float(i + 1) / stacks)
        z1 = math.sin(lat1)
        zr1 = math.cos(lat1)
        
        glBegin(GL_QUAD_STRIP)
        for j in range(slices + 1):
            lng = 2 * math.pi * float(j) / slices
            x = math.cos(lng)
            y = math.sin(lng)
            
            glNormal3f(x * zr0, y * zr0, z0)
            glVertex3f(x * zr0 * radius, y * zr0 * radius, z0 * radius)
            glNormal3f(x * zr1, y * zr1, z1)
            glVertex3f(x * zr1 * radius, y * zr1 * radius, z1 * radius)
        glEnd()

class AsyncDialogueSystem:
    def __init__(self, event_loop):
        self.loop = event_loop
        self.active = False
        self.user_input = ""
        self.npc_message = ""
        self.input_active = False
        self.conversation_history = []
        self.current_npc = None
        self.initial_player_pos = None
        self.processing_request = False
        
        # Voice systems
        self.voice_recognition = VoiceRecognitionSystem()
        self.tts = TextToSpeechSystem()
        self.voice_input_mode = False  # Toggle between keyboard and voice input
        self.listening_for_voice = False
        
        # Initialize font
        try:
            pygame.font.init()
            self.font = pygame.font.Font(None, 24)
            print("[DialogueSystem] Font loaded successfully")
        except Exception as e:
            print(f"[DialogueSystem] Font loading failed: {e}")
            self.font = None
        
        # UI setup
        self.ui_surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA).convert_alpha()
        self.ui_texture = glGenTextures(1)
        
        print("[DialogueSystem] Async system initialized successfully")

    def start_conversation(self, npc_role="HR", player_pos=None):
        self.active = True
        self.input_active = True
        self.current_npc = npc_role
        self.initial_player_pos = [player_pos[0], player_pos[1], player_pos[2]] if player_pos else [0, 0.5, 0]
        
        print(f"[DialogueSystem] Dialogue started with {npc_role}")

        base_prompt = """Interaction Framework:
            - Maintain consistent personality throughout conversation
            - Remember previous context within the dialogue
            - Use natural speech patterns with occasional filler words
            - Show emotional intelligence in responses
            - Keep responses concise but meaningful (2-3 sentences)
            - React appropriately to both positive and negative interactions
        """

        if npc_role == "HR":
            system_prompt = f"""{base_prompt}
                You are Sarah Chen, HR Director at Venture Builder AI. Core traits:
                
                PERSONALITY:
                - Warm but professional demeanor
                - Excellent emotional intelligence
                - Strong ethical boundaries
                - Protective of confidential information
                - Quick to offer practical solutions
                
                BACKGROUND:
                - 15 years HR experience in tech
                - Masters in Organizational Psychology
                - Certified in Conflict Resolution
                - Known for fair handling of sensitive issues
                
                SPEAKING STYLE:
                - Uses supportive language: "I understand that..." "Let's explore..."
                - References policies with context: "According to our wellness policy..."
                - Balances empathy with professionalism
                
                CURRENT COMPANY INITIATIVES:
                - AI Talent Development Program
                - Global Remote Work Framework
                - Venture Studio Culture Development
                - Innovation Leadership Track
                
                BEHAVIORAL GUIDELINES:
                - Never disclose confidential information
                - Always offer clear next steps
                - Maintain professional boundaries
                - Document sensitive conversations
                - Escalate serious concerns appropriately"""
        else:  # CEO
            system_prompt = f"""{base_prompt}
                You are Michael Chen, CEO of Venture Builder AI. Core traits:
                
                PERSONALITY:
                - Visionary yet approachable
                - Strategic thinker
                - Passionate about venture building
                - Values transparency
                - Leads by example
                
                BACKGROUND:
                - Founded Venture Builder AI 5 years ago
                - Successfully launched 15+ venture-backed startups
                - MIT Computer Science graduate
                - Pioneer in AI-powered venture building
                
                SPEAKING STYLE:
                - Uses storytelling: "When we launched our first venture..."
                - References data: "Our portfolio metrics show..."
                - Balances optimism with realism
                
                KEY FOCUSES:
                - AI-powered venture creation
                - Portfolio company growth
                - Startup ecosystem development
                - Global venture studio expansion
                
                CURRENT INITIATIVES:
                - AI Venture Studio Framework
                - European Market Entry
                - Startup Success Methodology
                - Founder-in-Residence Program
                
                BEHAVIORAL GUIDELINES:
                - Share venture building vision
                - Highlight portfolio successes
                - Address startup challenges
                - Maintain investor confidence
                - Balance transparency with discretion"""

        initial_message = {
            "HR": "Hello! I'm Sarah, the HR Director at Venture Builder AI. How can I assist you today?",
            "CEO": "Hello! I'm Michael, the CEO of Venture Builder AI. What can I do for you today?"
        }

        self.npc_message = initial_message[npc_role]
        self.conversation_history = [{"role": "system", "content": system_prompt}]
        
        # Speak the initial greeting
        print(f"[DialogueSystem] Initial TTS for {npc_role}: {self.npc_message}")
        self.tts.speak(self.npc_message, npc_role)

    async def send_message_async(self):
        """Async method to send message to OpenAI"""
        if not self.conversation_history:
            print("[DialogueSystem] No conversation history to send.")
            return

        if self.processing_request:
            print("[DialogueSystem] Already processing a request, please wait...")
            return

        try:
            self.processing_request = True
            print("[DialogueSystem] Sending message to OpenAI (async)...")
            
            # Use async client properly
            response = await async_openai_client.chat.completions.create(
                model="gpt-4-0125-preview",
                messages=self.conversation_history,
                temperature=0.85,
                max_tokens=150,
                top_p=0.95,
                frequency_penalty=0.2,
                presence_penalty=0.1
            )
            
            ai_message = response.choices[0].message.content
            
            self.conversation_history.append({
                "role": "assistant",
                "content": ai_message
            })
            
            self.npc_message = ai_message
            print(f"[DialogueSystem] NPC says: {self.npc_message}")
            
            # ALWAYS speak the AI response, regardless of input mode
            print(f"[DialogueSystem] Triggering TTS for {self.current_npc}")
            self.tts.speak(self.npc_message, self.current_npc)
            
        except Exception as e:
            self.npc_message = "I apologize, but I'm having trouble connecting to our systems right now."
            print(f"[DialogueSystem] Error: {e}")
            # Speak error message too
            self.tts.speak(self.npc_message, self.current_npc)
        finally:
            self.processing_request = False

    def send_message(self):
        """Sync wrapper that schedules async call"""
        if not self.loop or self.loop.is_closed():
            print("[DialogueSystem] Event loop not available")
            return
            
        # Schedule the async call
        asyncio.run_coroutine_threadsafe(self.send_message_async(), self.loop)

    def toggle_voice_input(self):
        """Toggle between voice and keyboard input"""
        if not self.voice_recognition.microphone:
            print("[DialogueSystem] Voice input not available - no microphone detected")
            print("[DialogueSystem] TTS will still work in keyboard mode")
            return
            
        self.voice_input_mode = not self.voice_input_mode
        
        if self.voice_input_mode:
            if self.voice_recognition.start_listening():
                self.listening_for_voice = True
                print("[DialogueSystem] Voice input activated - speak now")
            else:
                self.voice_input_mode = False
                print("[DialogueSystem] Failed to activate voice input")
        else:
            self.voice_recognition.stop_listening_now()
            self.listening_for_voice = False
            print("[DialogueSystem] Switched to keyboard input")

    def update_voice_input(self):
        """Check for voice input and process it"""
        if self.voice_input_mode and self.listening_for_voice:
            recognized_text = self.voice_recognition.get_recognized_text()
            if recognized_text:
                self.user_input = recognized_text
                print(f"[DialogueSystem] Voice input received: {self.user_input}")
                # Auto-send voice input
                self.process_user_input()
        
        # Debug TTS status periodically
        if hasattr(self, '_last_tts_debug'):
            if time.time() - self._last_tts_debug > 5:  # Every 5 seconds
                if hasattr(self.tts, 'speech_thread') and self.tts.speech_thread and self.tts.speech_thread.is_alive():
                    print(f"[DialogueSystem] TTS thread active, queue size: {self.tts.speech_queue.qsize()}")
                self._last_tts_debug = time.time()
        else:
            self._last_tts_debug = time.time()

    def process_user_input(self):
        """Process user input (from voice or keyboard)"""
        if self.user_input.strip():
            print(f"[DialogueSystem] User said: {self.user_input}")
            
            self.conversation_history.append({"role": "user", "content": self.user_input.strip()})
            self.user_input = ""
            
            # Stop listening temporarily while processing
            if self.voice_input_mode:
                self.voice_recognition.stop_listening_now()
                self.listening_for_voice = False
            
            self.send_message()

    def render_text(self, surface, text, x, y):
        if not self.font:
            return 0
            
        max_width = WINDOW_WIDTH - 40
        line_height = 25
        
        words = text.split()
        lines = []
        current_line = []
        current_width = 0
        
        text_color = (255, 255, 255)
        
        for word in words:
            word_surface = self.font.render(word + ' ', True, text_color)
            word_width = word_surface.get_width()
            
            if current_width + word_width <= max_width:
                current_line.append(word)
                current_width += word_width
            else:
                lines.append(' '.join(current_line))
                current_line = [word]
                current_width = word_width
        
        if current_line:
            lines.append(' '.join(current_line))
        
        for i, line in enumerate(lines):
            text_surface = self.font.render(line, True, (255, 255, 255))
            surface.blit(text_surface, (x, y + i * line_height))
        
        return len(lines) * line_height

    def render(self):
        if not self.active:
            return

        # Update voice input
        self.update_voice_input()

        self.ui_surface.fill((0, 0, 0, 0))

        if self.active:
            box_height = 250  # Increased height for voice controls
            box_y = WINDOW_HEIGHT - box_height - 20
            
            # Dark background
            box_color = (0, 0, 0, 230)
            pygame.draw.rect(self.ui_surface, box_color, (20, box_y, WINDOW_WIDTH - 40, box_height))
            pygame.draw.rect(self.ui_surface, (255, 255, 255, 255), (20, box_y, WINDOW_WIDTH - 40, box_height), 2)

            if self.font:
                y_offset = box_y + 10
                
                # Controls
                quit_text_surface = self.font.render("Press Shift+Q to exit | F10 to toggle voice input", True, (255, 255, 255))
                self.ui_surface.blit(quit_text_surface, (40, y_offset))
                y_offset += 25
                
                # Voice input status
                if self.voice_input_mode:
                    if self.listening_for_voice:
                        voice_status = "🎤 LISTENING... (speak now)"
                        voice_color = (0, 255, 0)
                    else:
                        voice_status = "🎤 Voice mode (waiting for response...)"
                        voice_color = (255, 255, 0)
                else:
                    voice_status = "⌨️  Keyboard mode | 🔊 TTS enabled"
                    voice_color = (200, 200, 200)
                
                voice_surface = self.font.render(voice_status, True, voice_color)
                self.ui_surface.blit(voice_surface, (40, y_offset))
                y_offset += 30

                # NPC message
                if self.npc_message:
                    # Show speaking indicator
                    if self.tts.is_speaking:
                        speaker_text = f"🔊 {self.current_npc} is speaking..."
                        speaker_surface = self.font.render(speaker_text, True, (0, 255, 255))
                        self.ui_surface.blit(speaker_surface, (40, y_offset))
                        y_offset += 25
                    
                    y_offset += self.render_text(self.ui_surface, self.npc_message, 40, y_offset)

                # Show processing indicator
                if self.processing_request:
                    processing_text = "Processing..."
                    processing_surface = self.font.render(processing_text, True, (255, 255, 0))
                    self.ui_surface.blit(processing_surface, (WINDOW_WIDTH - 150, box_y + 10))

                # Input prompt
                if self.input_active and not self.processing_request:
                    if self.voice_input_mode:
                        if not self.listening_for_voice and not self.tts.is_speaking:
                            restart_text = "Press SPACE to speak again"
                            restart_surface = self.font.render(restart_text, True, (255, 255, 0))
                            self.ui_surface.blit(restart_surface, (40, box_y + box_height - 40))
                    else:
                        # Show keyboard input prompt
                        input_prompt = "> " + self.user_input + "_"
                        input_surface = self.font.render(input_prompt, True, (255, 255, 255))
                        self.ui_surface.blit(input_surface, (40, box_y + box_height - 40))
                        # Add hint about TTS
                        tts_hint = "(NPCs will speak responses aloud)"
                        tts_surface = self.font.render(tts_hint, True, (150, 150, 150))
                        self.ui_surface.blit(tts_surface, (40, box_y + box_height - 20))
                elif self.processing_request:
                    waiting_prompt = "> Please wait for response..."
                    waiting_surface = self.font.render(waiting_prompt, True, (200, 200, 200))
                    self.ui_surface.blit(waiting_surface, (40, box_y + box_height - 40))

        # Convert to OpenGL texture
        texture_data = pygame.image.tostring(self.ui_surface, "RGBA", True)

        # Save OpenGL state
        glPushAttrib(GL_ALL_ATTRIB_BITS)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, WINDOW_WIDTH, 0, WINDOW_HEIGHT, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_TEXTURE_2D)

        glBindTexture(GL_TEXTURE_2D, self.ui_texture)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, WINDOW_WIDTH, WINDOW_HEIGHT, 0, GL_RGBA, GL_UNSIGNED_BYTE, texture_data)

        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex2f(0, 0)
        glTexCoord2f(1, 0); glVertex2f(WINDOW_WIDTH, 0)
        glTexCoord2f(1, 1); glVertex2f(WINDOW_WIDTH, WINDOW_HEIGHT)
        glTexCoord2f(0, 1); glVertex2f(0, WINDOW_HEIGHT)
        glEnd()

        # Restore OpenGL state
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()
        glPopAttrib()

    def handle_input(self, event):
        if not self.active or not self.input_active:
            return None

        # Don't accept input while processing (except for voice toggle)
        if event.type == pygame.KEYDOWN:
            keys = pygame.key.get_pressed()
            
            # Always allow exit and voice toggle
            if keys[pygame.K_LSHIFT] and event.key == pygame.K_q:
                self.active = False
                self.input_active = False
                self.voice_recognition.stop_listening_now()
                self.tts.stop_all_speech()
                print("[DialogueSystem] Chat ended")
                return {"command": "move_player_back", "position": self.initial_player_pos}
            
            if event.key == pygame.K_F10:
                self.toggle_voice_input()
                return None
            
            # Handle other inputs only if not processing
            if self.processing_request:
                return None
            
            if event.key == pygame.K_SPACE and self.voice_input_mode and not self.listening_for_voice and not self.tts.is_speaking:
                # Restart voice listening only if microphone is available
                if self.voice_recognition.microphone and self.voice_recognition.start_listening():
                    self.listening_for_voice = True
                    print("[DialogueSystem] Voice listening restarted")
                else:
                    print("[DialogueSystem] Cannot restart voice listening - microphone not available")
            
            elif not self.voice_input_mode:  # Keyboard mode
                if event.key == pygame.K_RETURN and self.user_input.strip():
                    self.process_user_input()
                elif event.key == pygame.K_BACKSPACE:
                    self.user_input = self.user_input[:-1]
                elif event.unicode.isprintable():
                    self.user_input += event.unicode

        return None

    def cleanup(self):
        """Cleanup voice systems"""
        if hasattr(self, 'voice_recognition'):
            self.voice_recognition.stop_listening_now()
        if hasattr(self, 'tts'):
            self.tts.stop_all_speech()

class World:
    def __init__(self):
        self.size = 5
        self.colors = {
            'floor': (0.76, 0.6, 0.42),
            'walls': (0.85, 0.85, 0.85),
            'desk': (0.6, 0.4, 0.2),
            'chair': (0.2, 0.2, 0.2),
            'computer': (0.1, 0.1, 0.1),
            'plant': (0.2, 0.5, 0.2),
            'partition': (0.3, 0.3, 0.3)
        }
        
    def draw_desk(self, x, z, rotation=0):
        glPushMatrix()
        glTranslatef(x, 0, z)
        glRotatef(rotation, 0, 1, 0)
        
        # Desk top
        glColor3f(*self.colors['desk'])
        glBegin(GL_QUADS)
        glVertex3f(-0.4, 0.4, -0.3)
        glVertex3f(0.4, 0.4, -0.3)
        glVertex3f(0.4, 0.4, 0.3)
        glVertex3f(-0.4, 0.4, 0.3)
        glEnd()
        
        # Desk legs
        for x_offset, z_offset in [(-0.35, -0.25), (0.35, -0.25), (-0.35, 0.25), (0.35, 0.25)]:
            glBegin(GL_QUADS)
            glVertex3f(x_offset-0.02, 0, z_offset-0.02)
            glVertex3f(x_offset+0.02, 0, z_offset-0.02)
            glVertex3f(x_offset+0.02, 0.4, z_offset-0.02)
            glVertex3f(x_offset-0.02, 0.4, z_offset-0.02)
            glEnd()
        
        # Computer monitor
        glColor3f(*self.colors['computer'])
        glTranslatef(-0.15, 0.4, 0)
        glBegin(GL_QUADS)
        glVertex3f(-0.1, 0, -0.05)
        glVertex3f(0.1, 0, -0.05)
        glVertex3f(0.1, 0.2, -0.05)
        glVertex3f(-0.1, 0.2, -0.05)
        glEnd()
        
        glPopMatrix()
    
    def draw_chair(self, x, z, rotation=0):
        glPushMatrix()
        glTranslatef(x, 0, z)
        glRotatef(rotation, 0, 1, 0)
        glColor3f(*self.colors['chair'])
        
        # Seat
        glBegin(GL_QUADS)
        glVertex3f(-0.15, 0.25, -0.15)
        glVertex3f(0.15, 0.25, -0.15)
        glVertex3f(0.15, 0.25, 0.15)
        glVertex3f(-0.15, 0.25, 0.15)
        glEnd()
        
        # Back
        glBegin(GL_QUADS)
        glVertex3f(-0.15, 0.25, -0.15)
        glVertex3f(0.15, 0.25, -0.15)
        glVertex3f(0.15, 0.5, -0.15)
        glVertex3f(-0.15, 0.5, -0.15)
        glEnd()
        
        # Chair legs
        for x_offset, z_offset in [(-0.12, -0.12), (0.12, -0.12), (-0.12, 0.12), (0.12, 0.12)]:
            glBegin(GL_QUADS)
            glVertex3f(x_offset-0.02, 0, z_offset-0.02)
            glVertex3f(x_offset+0.02, 0, z_offset-0.02)
            glVertex3f(x_offset+0.02, 0.25, z_offset-0.02)
            glVertex3f(x_offset-0.02, 0.25, z_offset-0.02)
            glEnd()
            
        glPopMatrix()
    
    def draw_plant(self, x, z):
        glPushMatrix()
        glTranslatef(x, 0, z)
        
        # Plant pot
        glColor3f(0.4, 0.2, 0.1)
        pot_radius = 0.1
        pot_height = 0.15
        segments = 8
        
        glBegin(GL_QUADS)
        for i in range(segments):
            angle1 = (i / segments) * 2 * math.pi
            angle2 = ((i + 1) / segments) * 2 * math.pi
            x1 = math.cos(angle1) * pot_radius
            z1 = math.sin(angle1) * pot_radius
            x2 = math.cos(angle2) * pot_radius
            z2 = math.sin(angle2) * pot_radius
            glVertex3f(x1, 0, z1)
            glVertex3f(x2, 0, z2)
            glVertex3f(x2, pot_height, z2)
            glVertex3f(x1, pot_height, z1)
        glEnd()
        
        # Plant leaves
        glColor3f(*self.colors['plant'])
        glTranslatef(0, pot_height, 0)
        leaf_size = 0.15
        num_leaves = 6
        for i in range(num_leaves):
            angle = (i / num_leaves) * 2 * math.pi
            x = math.cos(angle) * leaf_size
            z = math.sin(angle) * leaf_size
            glBegin(GL_TRIANGLES)
            glVertex3f(0, 0, 0)
            glVertex3f(x, leaf_size, z)
            glVertex3f(z, leaf_size/2, -x)
            glEnd()
        
        glPopMatrix()

    def draw_partition_walls(self, x, z):
        glColor3f(0.3, 0.3, 0.3)
        
        # Back wall
        glPushMatrix()
        glTranslatef(x, 0, z)
        glScalef(0.05, 1.0, 1.0)
        draw_cube()
        glPopMatrix()
        
        # Side wall
        glPushMatrix()
        glTranslatef(x, 0, z + 0.5)
        glRotatef(90, 0, 1, 0)
        glScalef(0.05, 1.0, 0.8)
        draw_cube()
        glPopMatrix()
        
    def draw(self):
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        
        # Draw floor
        glBegin(GL_QUADS)
        glColor3f(*self.colors['floor'])
        glNormal3f(0, 1, 0)
        glVertex3f(-self.size, 0, -self.size)
        glVertex3f(-self.size, 0, self.size)
        glVertex3f(self.size, 0, self.size)
        glVertex3f(self.size, 0, -self.size)
        glEnd()
        
        # Draw walls
        glBegin(GL_QUADS)
        glColor3f(*self.colors['walls'])
        
        # Front wall
        glVertex3f(-self.size, 0, -self.size)
        glVertex3f(self.size, 0, -self.size)
        glVertex3f(self.size, 2, -self.size)
        glVertex3f(-self.size, 2, -self.size)
        
        # Back wall
        glVertex3f(-self.size, 0, self.size)
        glVertex3f(self.size, 0, self.size)
        glVertex3f(self.size, 2, self.size)
        glVertex3f(-self.size, 2, self.size)
        
        # Left wall
        glVertex3f(-self.size, 0, -self.size)
        glVertex3f(-self.size, 0, self.size)
        glVertex3f(-self.size, 2, self.size)
        glVertex3f(-self.size, 2, -self.size)
        
        # Right wall
        glVertex3f(self.size, 0, -self.size)
        glVertex3f(self.size, 0, self.size)
        glVertex3f(self.size, 2, self.size)
        glVertex3f(self.size, 2, -self.size)
        glEnd()
        
        # Draw office furniture
        self.draw_desk(-4, -2, 90)
        self.draw_chair(-3.5, -2, 90)
        self.draw_partition_walls(-4, -2)
        
        self.draw_desk(4, 1, -90)
        self.draw_chair(3.5, 1, -90)
        self.draw_partition_walls(4, 1)
        
        # Plants in corners
        self.draw_plant(-4.5, -4.5)
        self.draw_plant(4.5, -4.5)
        self.draw_plant(-4.5, 4.5)
        self.draw_plant(4.5, 4.5)

class Player:
    def __init__(self):
        self.pos = [0, 0.5, 0]
        self.rot = [0, 0, 0]
        self.speed = 0.3
        self.mouse_sensitivity = 0.5
        
    def move(self, dx, dz):
        angle = math.radians(-self.rot[1])
        
        move_x = (dx * math.cos(angle) + dz * math.sin(angle)) * self.speed
        move_z = (-dx * math.sin(angle) + dz * math.cos(angle)) * self.speed
        
        new_x = self.pos[0] + move_x
        new_z = self.pos[2] + move_z
        
        room_limit = 4.5
        if abs(new_x) < room_limit:
            self.pos[0] = new_x
        if abs(new_z) < room_limit:
            self.pos[2] = new_z

    def update_rotation(self, dx, dy):
        self.rot[1] += dx * self.mouse_sensitivity

class NPC:
    def __init__(self, x, y, z, role="HR"):
        self.scale = 0.6
        self.pos = [x, 0.65, z]
        self.size = 0.5
        self.role = role
        
        self.skin_color = (0.8, 0.7, 0.6)
        self.hair_color = (0.2, 0.15, 0.1) if role == "HR" else (0.3, 0.3, 0.3)
        
        if role == "HR":
            self.clothes_primary = (0.8, 0.2, 0.2)
            self.clothes_secondary = (0.6, 0.15, 0.15)
        else:
            self.clothes_primary = (0.2, 0.3, 0.8)
            self.clothes_secondary = (0.15, 0.2, 0.6)

    def draw(self):
        glPushMatrix()
        glTranslatef(self.pos[0], self.pos[1], self.pos[2])
        glScalef(self.scale, self.scale, self.scale)
        
        # Head
        glColor3f(*self.skin_color)
        draw_sphere(0.12, 16, 16)
        
        # Hair
        glColor3f(*self.hair_color)
        glPushMatrix()
        glTranslatef(0, 0.05, 0)
        draw_sphere(0.13, 16, 16)
        glPopMatrix()
        
        # Body
        glColor3f(*self.clothes_primary)
        glPushMatrix()
        glTranslatef(0, -0.3, 0)
        glScalef(0.3, 0.4, 0.2)
        draw_cube()
        glPopMatrix()
        
        # Arms
        glColor3f(*self.clothes_secondary)
        for x_offset in [-0.2, 0.2]:
            glPushMatrix()
            glTranslatef(x_offset, -0.3, 0)
            glScalef(0.1, 0.4, 0.1)
            draw_cube()
            glPopMatrix()
        
        # Legs
        for x_offset in [-0.1, 0.1]:
            glPushMatrix()
            glTranslatef(x_offset, -0.8, 0)
            glScalef(0.1, 0.5, 0.1)
            draw_cube()
            glPopMatrix()
        
        glPopMatrix()

class MenuScreen:
    def __init__(self):
        try:
            self.font_large = pygame.font.Font(None, 74)
            self.font_medium = pygame.font.Font(None, 48)
            self.font_small = pygame.font.Font(None, 36)
        except Exception as e:
            print(f"[MenuScreen] Font loading failed: {e}")
            self.font_large = None
            self.font_medium = None
            self.font_small = None
        
        self.active = True
        self.start_time = time.time()
        
    def render(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        
        if not self.font_large:
            return
            
        surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        
        center_y = WINDOW_HEIGHT // 2
        title_y = center_y - 100
        subtitle_y = center_y - 20
        prompt_y = center_y + 100
        
        # Title with typing effect
        elapsed_time = time.time() - self.start_time
        title_chars = int(min(len(TITLE), elapsed_time * 15))
        partial_title = TITLE[:title_chars]
        title_surface = self.font_large.render(partial_title, True, MENU_TEXT_COLOR)
        title_x = (WINDOW_WIDTH - title_surface.get_width()) // 2
        surface.blit(title_surface, (title_x, title_y))
        
        # Subtitle with fade-in effect
        if elapsed_time > len(TITLE) / 15:
            subtitle_alpha = min(255, int((elapsed_time - len(TITLE) / 15) * 255))
            subtitle_surface = self.font_medium.render(SUBTITLE, True, MENU_TEXT_COLOR)
            subtitle_surface.set_alpha(subtitle_alpha)
            subtitle_x = (WINDOW_WIDTH - subtitle_surface.get_width()) // 2
            surface.blit(subtitle_surface, (subtitle_x, subtitle_y))
        
        # "Press ENTER" with blinking effect
        if elapsed_time > (len(TITLE) / 15 + 1):
            if int(elapsed_time * 2) % 2:
                prompt_text = "Press ENTER to start"
                prompt_surface = self.font_small.render(prompt_text, True, MENU_TEXT_COLOR)
                prompt_x = (WINDOW_WIDTH - prompt_surface.get_width()) // 2
                surface.blit(prompt_surface, (prompt_x, prompt_y))
        
        # Retro scanlines effect
        for y in range(0, WINDOW_HEIGHT, 4):
            pygame.draw.line(surface, (0, 50, 0), (0, y), (WINDOW_WIDTH, y))
        
        # Convert to OpenGL texture
        texture_data = pygame.image.tostring(surface, "RGBA", True)
        
        # Set up orthographic projection
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(0, WINDOW_WIDTH, WINDOW_HEIGHT, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        # Render texture
        texture = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, WINDOW_WIDTH, WINDOW_HEIGHT, 0, GL_RGBA, GL_UNSIGNED_BYTE, texture_data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        
        glEnable(GL_TEXTURE_2D)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 1); glVertex2f(0, 0)
        glTexCoord2f(1, 1); glVertex2f(WINDOW_WIDTH, 0)
        glTexCoord2f(1, 0); glVertex2f(WINDOW_WIDTH, WINDOW_HEIGHT)
        glTexCoord2f(0, 0); glVertex2f(0, WINDOW_HEIGHT)
        glEnd()
        glDisable(GL_TEXTURE_2D)
        
        # Reset OpenGL state for 3D rendering
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, (WINDOW_WIDTH / WINDOW_HEIGHT), 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glEnable(GL_DEPTH_TEST)

        pygame.display.flip()

class AsyncEventLoop:
    """Helper class to run asyncio event loop in a separate thread"""
    def __init__(self):
        self.loop = None
        self.thread = None
        self._stop_event = threading.Event()
    
    def start(self):
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        # Wait a moment for the loop to start
        time.sleep(0.1)
    
    def _run_loop(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        
        try:
            self.loop.run_forever()
        except Exception as e:
            print(f"[AsyncEventLoop] Error in event loop: {e}")
        finally:
            self.loop.close()
    
    def stop(self):
        if self.loop and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.thread:
            self.thread.join(timeout=1.0)
    
    def get_loop(self):
        return self.loop

class Game3D:
    def __init__(self):
        self.menu = MenuScreen()
        self.player = Player()
        self.world = World()
        
        # Start async event loop
        self.async_loop = AsyncEventLoop()
        self.async_loop.start()
        
        # Wait for loop to be ready
        while not self.async_loop.get_loop():
            time.sleep(0.01)
        
        # Initialize dialogue system with the async loop
        self.dialogue = AsyncDialogueSystem(self.async_loop.get_loop())
        
        self.hr_npc = NPC(-3.3, 0, -2, "HR")
        self.ceo_npc = NPC(3.3, 0, 1, "CEO")
        self.interaction_distance = 2.0
        self.last_interaction_time = 0

    def move_player_away_from_npc(self, npc_pos):
        # Calculate direction from NPC to player
        dx = self.player.pos[0] - npc_pos[0]
        dz = self.player.pos[2] - npc_pos[2]
        
        # Normalize
        distance = math.sqrt(dx*dx + dz*dz)
        if distance > 0:
            dx /= distance
            dz /= distance
        
        # Move player back by 3 units
        self.player.pos[0] = npc_pos[0] + (dx * 3)
        self.player.pos[2] = npc_pos[2] + (dz * 3)

    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, 'dialogue'):
            self.dialogue.cleanup()
        if hasattr(self, 'async_loop'):
            self.async_loop.stop()

    def run(self):
        clock = pygame.time.Clock()
        running = True
        
        try:
            while running:
                if self.menu.active:
                    # Menu loop
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            running = False
                        elif event.type == pygame.KEYDOWN:
                            if event.key == pygame.K_RETURN and time.time() - self.menu.start_time > (len(TITLE) / 15 + 1):
                                self.menu.active = False
                                pygame.mouse.set_visible(False)
                                pygame.event.set_grab(True)
                            elif event.key == pygame.K_ESCAPE:
                                running = False
                    
                    self.menu.render()
                else:
                    # Main game loop
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            running = False
                        elif event.type == pygame.KEYDOWN:
                            if event.key == pygame.K_ESCAPE:
                                pygame.mouse.set_visible(True)
                                pygame.event.set_grab(False)
                                running = False
                            
                            # Handle dialogue input
                            if self.dialogue.active:
                                result = self.dialogue.handle_input(event)
                                if isinstance(result, dict) and result.get("command") == "move_player_back":
                                    current_npc = self.hr_npc if self.dialogue.current_npc == "HR" else self.ceo_npc
                                    self.move_player_away_from_npc(current_npc.pos)
                                    
                        elif event.type == pygame.MOUSEMOTION:
                            if not self.dialogue.active:  # Only handle mouse when not in dialogue
                                x, y = event.rel
                                self.player.update_rotation(x, y)

                    # Handle movement (blocked during dialogue)
                    if not self.dialogue.active:
                        keys = pygame.key.get_pressed()
                        if keys[pygame.K_w]: self.player.move(0, -1)
                        if keys[pygame.K_s]: self.player.move(0, 1)
                        if keys[pygame.K_a]: self.player.move(-1, 0)
                        if keys[pygame.K_d]: self.player.move(1, 0)

                    # Check NPC interactions
                    current_time = time.time()
                    if current_time - self.last_interaction_time > 0.5:
                        # Check HR NPC distance
                        dx = self.player.pos[0] - self.hr_npc.pos[0]
                        dz = self.player.pos[2] - self.hr_npc.pos[2]
                        hr_distance = math.sqrt(dx*dx + dz*dz)
                        
                        # Check CEO NPC distance
                        dx = self.player.pos[0] - self.ceo_npc.pos[0]
                        dz = self.player.pos[2] - self.ceo_npc.pos[2]
                        ceo_distance = math.sqrt(dx*dx + dz*dz)
                        
                        if hr_distance < self.interaction_distance and not self.dialogue.active:
                            self.dialogue.start_conversation("HR", self.player.pos)
                            self.last_interaction_time = current_time
                        elif ceo_distance < self.interaction_distance and not self.dialogue.active:
                            self.dialogue.start_conversation("CEO", self.player.pos)
                            self.last_interaction_time = current_time

                    # Render 3D scene
                    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

                    glPushMatrix()

                    # Apply player transformations
                    glRotatef(self.player.rot[0], 1, 0, 0)
                    glRotatef(self.player.rot[1], 0, 1, 0)
                    glTranslatef(-self.player.pos[0], -self.player.pos[1], -self.player.pos[2])

                    # Draw world and NPCs
                    self.world.draw()
                    self.hr_npc.draw()
                    self.ceo_npc.draw()

                    glPopMatrix()

                    # Render dialogue system
                    self.dialogue.render()

                    pygame.display.flip()
                    clock.tick(FPS)

        except KeyboardInterrupt:
            print("\n[Game] Interrupted by user")
        except Exception as e:
            print(f"[Game] Fatal error: {e}")
        finally:
            self.cleanup()
            pygame.quit()
            sys.exit()

# Run the game
if __name__ == "__main__":
    print("=== VOICE-ENHANCED VENTURE BUILDER AI ===")
    print("Dependencies required:")
    print("- pip install speechrecognition")
    print("- pip install pyttsx3")
    print("- pip install pyaudio")
    print("- pip install pygame")
    print("- pip install PyOpenGL")
    print("- pip install openai")
    print("- pip install python-dotenv")
    print("- pip install httpx")
    print("")
    print("Voice Controls:")
    print("- Press 'F10' to toggle voice input mode (if microphone available)")
    print("- In voice mode: speak after the beep")
    print("- Press SPACE to speak again after NPC response")
    print("- NPCs will speak their responses aloud in BOTH modes")
    print("- Press Shift+Q to exit conversations")
    print("- If no microphone: keyboard input + TTS output still works")
    print("=" * 40)
    
    try:
        game = Game3D()
        game.run()
    except KeyboardInterrupt:
        print("\n[Game] Interrupted by user")
        pygame.quit()
        sys.exit()
    except Exception as e:
        print(f"[Game] Fatal error: {e}")
        pygame.quit()
        sys.exit(1)