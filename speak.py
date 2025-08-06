import sys
import pyttsx3

def say(text, voice_type="female"):
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    if voices:
        # Try to use a female voice for HR, male for CEO
        voices = {
            'HR': voices[1] if len(voices) > 1 else voices[0],  # Usually female
            'CEO': voices[0] if len(voices) > 0 else None       # Usually male
        }
    else:
        voices = {'HR': None, 'CEO': None}
    engine.setProperty('voice', voices[voice_type].id)
    engine.setProperty('rate', 180)  # Words per minute
    engine.setProperty('volume', 0.9) 
    engine.say(text)
    engine.runAndWait()

if __name__ == "__main__":
    text = sys.argv[1]
    print("TTS_VOICE:",sys.argv)
    voice_type = sys.argv[2]
    say(text, voice_type)
