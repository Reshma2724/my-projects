# ============================================================
#  College Chatbot v2 - app.py
#  Flask Web Application — Text + Voice + Context API
# ============================================================

from flask import Flask, render_template, request, jsonify
from chatbot_core import chat, reset_context, get_conversation_history
from voice_handler import speak, listen_from_audio_data
import base64
import threading

app = Flask(__name__)

# ── Routes ───────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat_route():
    """Handle text message from the UI."""
    data    = request.get_json()
    message = data.get("message", "").strip()
    tts     = data.get("tts", False)   # whether to speak the response

    if not message:
        return jsonify({"error": "Empty message"}), 400

    reply, intent, confidence = chat(message)

    # Speak in background if TTS is enabled
    if tts:
        t = threading.Thread(target=speak, args=(reply,))
        t.daemon = True
        t.start()

    return jsonify({
        "reply":      reply,
        "intent":     intent,
        "confidence": round(confidence * 100, 1)
    })


@app.route("/voice-input", methods=["POST"])
def voice_input_route():
    """
    Receive raw audio from the browser (base64 WAV),
    transcribe it, then return the chatbot reply.
    """
    data       = request.get_json()
    audio_b64  = data.get("audio", "")
    tts        = data.get("tts", False)

    try:
        audio_bytes = base64.b64decode(audio_b64)
    except Exception:
        return jsonify({"error": "Invalid audio data"}), 400

    text, err = listen_from_audio_data(audio_bytes)
    if err:
        return jsonify({"error": err, "transcript": ""}), 422

    reply, intent, confidence = chat(text)

    if tts:
        t = threading.Thread(target=speak, args=(reply,))
        t.daemon = True
        t.start()

    return jsonify({
        "transcript": text,
        "reply":      reply,
        "intent":     intent,
        "confidence": round(confidence * 100, 1)
    })


@app.route("/history", methods=["GET"])
def history_route():
    """Return conversation history for the sidebar."""
    return jsonify({"history": get_conversation_history()})


@app.route("/reset", methods=["POST"])
def reset_route():
    """Reset conversation context."""
    reset_context()
    return jsonify({"status": "Context cleared"})


# ── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 College Chatbot v2 starting...")
    print("🌐 Open http://127.0.0.1:5000")
    app.run(debug=True, threaded=True)
