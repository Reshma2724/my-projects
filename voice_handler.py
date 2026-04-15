# ============================================================
#  College Chatbot v2 - voice_handler.py
#  Voice Input (SpeechRecognition) + Voice Output (pyttsx3)
# ============================================================

import pyttsx3
import speech_recognition as sr
import threading

# ── TTS Engine Setup ─────────────────────────────────────────
engine = pyttsx3.init()

def configure_voice(rate=175, volume=1.0, voice_index=1):
    """
    Configure TTS voice properties.
    voice_index: 0 = male, 1 = female (system dependent)
    """
    engine.setProperty('rate',   rate)
    engine.setProperty('volume', volume)
    voices = engine.getProperty('voices')
    if len(voices) > voice_index:
        engine.setProperty('voice', voices[voice_index].id)
    elif voices:
        engine.setProperty('voice', voices[0].id)

configure_voice()

def speak(text, blocking=True):
    """Convert text to speech."""
    try:
        engine.say(text)
        if blocking:
            engine.runAndWait()
        else:
            t = threading.Thread(target=engine.runAndWait)
            t.daemon = True
            t.start()
    except Exception as e:
        print(f"[TTS Error] {e}")

def stop_speaking():
    try:
        engine.stop()
    except:
        pass


# ── Speech Recognition ───────────────────────────────────────
recognizer = sr.Recognizer()
recognizer.pause_threshold    = 0.8   # seconds of silence before considering done
recognizer.energy_threshold   = 300   # microphone sensitivity
recognizer.dynamic_energy_threshold = True

def listen_from_microphone(timeout=5, phrase_limit=10):
    """
    Listen from microphone and return transcribed text.
    Returns: (text, error_message)
    """
    with sr.Microphone() as source:
        print("[Voice] Adjusting for ambient noise...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        print("[Voice] Listening...")
        try:
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_limit)
        except sr.WaitTimeoutError:
            return None, "Listening timed out. Please try again."

    try:
        text = recognizer.recognize_google(audio)
        print(f"[Voice] Recognized: {text}")
        return text, None
    except sr.UnknownValueError:
        return None, "Could not understand audio. Please speak clearly."
    except sr.RequestError as e:
        return None, f"Speech service error: {e}"


def listen_from_audio_data(audio_bytes):
    """
    Transcribe audio sent from the browser (WAV bytes).
    Returns: (text, error_message)
    """
    try:
        audio = sr.AudioData(audio_bytes, sample_rate=44100, sample_width=2)
        text  = recognizer.recognize_google(audio)
        return text, None
    except sr.UnknownValueError:
        return None, "Could not understand audio."
    except sr.RequestError as e:
        return None, f"Speech service error: {e}"
