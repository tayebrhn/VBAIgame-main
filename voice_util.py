import queue
import time
import speech_recognition as sr
from threading import Thread, Event
from typing import Optional, List

class VoiceRecognitionSystem:
    """Enhanced speech recognition system with robust error handling and performance optimizations"""
    
    def __init__(self, preferred_device_index: Optional[int] = None, 
                 sample_rate: int = 16000, chunk_size: int = 1024):
        """
        Initialize voice recognition system.
        
        Args:
            preferred_device_index: Specific microphone device index to use
            sample_rate: Audio sample rate in Hz (default 16000)
            chunk_size: Audio chunk size in bytes (default 1024)
        """
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 4000  # Better default for ambient noise
        self.microphone = None
        self.is_listening = False
        self.recognition_thread = None
        self.audio_queue = queue.Queue(maxsize=100)  # Prevent memory issues
        self.stop_listening = Event()
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        
        self._initialize_microphone(preferred_device_index)
    
    def _initialize_microphone(self, preferred_device_index: Optional[int]) -> None:
        """Initialize microphone with comprehensive error handling"""
        try:
            # Check if PyAudio is available
            try:
                import pyaudio
                print(f"[VoiceRecognition] PyAudio version: {pyaudio.get_version_text()}")
            except ImportError as e:
                print(f"[VoiceRecognition] PyAudio not available: {e}")
                self.microphone = None
                return
            
            available_mics = sr.Microphone.list_microphone_names()
            if not available_mics:
                print("[VoiceRecognition] No microphone devices found")
                self.microphone = None
                return
                
            print(f"[VoiceRecognition] Found {len(available_mics)} microphone(s)")
            for i, name in enumerate(available_mics):
                print(f"[VoiceRecognition] Mic {i}: {name}")
            
            device_index = self._select_microphone(available_mics, preferred_device_index)
            if device_index is None:
                print("[VoiceRecognition] No working microphone found")
                self.microphone = None
                return
                
            try:
                # Create microphone with working parameters found during testing
                self.microphone = sr.Microphone(
                    device_index=device_index,
                    sample_rate=self.sample_rate,
                    chunk_size=self.chunk_size
                )
                # Final test with the actual microphone object
                self._test_microphone()
                print(f"[VoiceRecognition] Successfully initialized microphone {device_index}")
                
            except Exception as e:
                print(f"[VoiceRecognition] Failed to initialize microphone {device_index}: {e}")
                self.microphone = None
                return
                
        except Exception as e:
            print(f"[VoiceRecognition] Microphone detection failed: {e}")
            self.microphone = None
            return
    
    def _test_microphone(self) -> None:
        """Test and calibrate microphone"""
        if self.microphone is None:
            print("[VoiceRecognition] Cannot test - no microphone available")
            raise ValueError("No microphone available for testing")
            
        try:
            print("[VoiceRecognition] Calibrating microphone...")
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1.0)
            print("[VoiceRecognition] Microphone calibrated successfully")
            
        except Exception as e:
            print(f"[VoiceRecognition] Microphone calibration failed: {e}")
            # Set microphone to None since it failed calibration
            self.microphone = None
            raise  # Re-raise the exception to be caught by the caller

    def _select_microphone(self, available_mics: List[str], preferred_index: Optional[int]) -> Optional[int]:
        """Select the appropriate microphone device"""
        if preferred_index is not None and 0 <= preferred_index < len(available_mics):
            print(f"[VoiceRecognition] Trying preferred microphone {preferred_index}")
            return preferred_index
            
        # Try default microphone (index 0) first
        print("[VoiceRecognition] Testing default microphone (index 0)")
        if self._test_microphone_index(0):
            return 0
            
        # Try to find any working microphone
        print("[VoiceRecognition] Testing other available microphones...")
        for i in range(1, len(available_mics)):  # Start from 1 since we already tested 0
            if self._test_microphone_index(i):
                return i
                
        print("[VoiceRecognition] No working microphone found")
        return None
    
    def _test_microphone_index(self, index: int) -> bool:
        """Test if a specific microphone index works"""
        # First try with default parameters
        try:
            test_mic = sr.Microphone(device_index=index)
            with test_mic as source:
                sr.Recognizer().adjust_for_ambient_noise(source, duration=0.5)
            print(f"[VoiceRecognition] Microphone {index} test successful (default params)")
            return True
        except Exception as e:
            print(f"[VoiceRecognition] Microphone {index} test failed with default params: {e}")
        
        # Try with custom sample rate and chunk size
        try:
            test_mic = sr.Microphone(
                device_index=index,
                sample_rate=self.sample_rate,
                chunk_size=self.chunk_size
            )
            with test_mic as source:
                sr.Recognizer().adjust_for_ambient_noise(source, duration=0.3)
            print(f"[VoiceRecognition] Microphone {index} test successful (custom params)")
            return True
        except Exception as e:
            print(f"[VoiceRecognition] Microphone {index} test failed with custom params: {e}")
        
        # Try with common alternative sample rates
        for alt_rate in [44100, 48000, 22050, 8000]:
            try:
                test_mic = sr.Microphone(
                    device_index=index,
                    sample_rate=alt_rate,
                    chunk_size=1024
                )
                with test_mic as source:
                    sr.Recognizer().adjust_for_ambient_noise(source, duration=0.3)
                print(f"[VoiceRecognition] Microphone {index} works with sample rate {alt_rate}")
                # Update our settings to the working values
                self.sample_rate = alt_rate
                self.chunk_size = 1024
                return True
            except Exception:
                continue
        
        return False
    
    def start_listening(self) -> bool:
        """Start continuous listening in background thread"""
        if self.microphone is None:
            print("[VoiceRecognition] Cannot start - no microphone available")
            return False
            
        if self.is_listening:
            print("[VoiceRecognition] Already listening")
            return True
            
        self.is_listening = True
        self.stop_listening.clear()
        self.recognition_thread = Thread(
            target=self._listen_continuously, 
            daemon=True,
            name="VoiceRecognitionThread"
        )
        self.recognition_thread.start()
        print("[VoiceRecognition] Started listening...")
        return True
    
    def stop_listening(self) -> None:
        """Stop listening gracefully"""
        if not self.is_listening:
            return
            
        self.is_listening = False
        self.stop_listening.set()
        
        if self.recognition_thread and self.recognition_thread.is_alive():
            try:
                self.recognition_thread.join(timeout=2.0)
                if self.recognition_thread.is_alive():
                    print("[VoiceRecognition] Warning: Thread didn't stop gracefully")
            except Exception as e:
                print(f"[VoiceRecognition] Error stopping thread: {e}")
        
        print("[VoiceRecognition] Stopped listening")
    
    def _listen_continuously(self) -> None:
        """Background thread for continuous speech recognition"""
        while self.is_listening and not self.stop_listening.is_set():
            try:
                with self.microphone as source:
                    audio = self.recognizer.listen(
                        source, 
                        timeout=1.0, 
                        phrase_time_limit=5.0
                    )
                
                self._process_audio(audio)
                
            except sr.WaitTimeoutError:
                continue  # Normal operation, no speech detected
            except sr.RequestError as e:
                print(f"[VoiceRecognition] API error: {e}")
                time.sleep(2)  # Backoff on service errors
            except Exception as e:
                print(f"[VoiceRecognition] Unexpected error in listening loop: {e}")
                time.sleep(1)
    
    def _process_audio(self, audio: sr.AudioData) -> None:
        """Process captured audio and recognize speech"""
        try:
            text = self.recognizer.recognize_google(
                audio, 
                language='en-US',
                show_all=False  # Faster response
            ).strip()
            
            if text:
                self.audio_queue.put(text)
                print(f"[VoiceRecognition] Recognized: {text}")
                
        except sr.UnknownValueError:
            pass  # No speech detected
        except Exception as e:
            print(f"[VoiceRecognition] Recognition error: {e}")
    
    def get_recognized_text(self, block: bool = False, timeout: Optional[float] = None) -> Optional[str]:
        """
        Get recognized text from queue
        
        Args:
            block: Whether to block until text is available
            timeout: Maximum time to wait if blocking
            
        Returns:
            Recognized text or None if no text available
        """
        try:
            return self.audio_queue.get(block=block, timeout=timeout) if block else self.audio_queue.get_nowait()
        except queue.Empty:
            return None
    
    def clear_queue(self) -> None:
        """Clear any pending recognized text"""
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
    
    def is_microphone_available(self) -> bool:
        """Check if microphone is available and working"""
        return self.microphone is not None
    
    def __del__(self):
        """Destructor to ensure clean shutdown"""
        self.stop_listening()