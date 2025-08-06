import speech_recognition as sr

try:
    # List all microphones
    mics = sr.Microphone.list_microphone_names()
    print(f"Available microphones: {len(mics)}")
    for i, name in enumerate(mics):
        print(f"{i}: {name}")
    
    # Test default microphone
    with sr.Microphone() as source:
        print("Testing default microphone...")
        sr.Recognizer().adjust_for_ambient_noise(source, duration=1)
        print("Success!")
        
except Exception as e:
    print(f"Error: {e}")