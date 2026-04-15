# ============================================================
#  College Chatbot v2 - chatbot_core.py
#  Context Memory + Prediction Engine
# ============================================================

import json
import pickle
import random
import numpy as np
from collections import deque
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model

nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet',   quiet=True)

lemmatizer = WordNetLemmatizer()

intents = json.load(open('intents.json', 'r', encoding='utf-8'))
words   = pickle.load(open('words.pkl',   'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))
model   = load_model('model.h5')

# â”€â”€ Context Memory â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Stores last N (intent, user_message) pairs to enable follow-up understanding
class ContextMemory:
    def __init__(self, maxlen=5):
        self.history = deque(maxlen=maxlen)   # conversation turns
        self.last_intent = None               # most recent intent tag

    def add(self, user_msg, intent_tag, bot_reply):
        self.history.append({
            "user":   user_msg,
            "intent": intent_tag,
            "bot":    bot_reply
        })
        self.last_intent = intent_tag

    def get_context_hint(self, user_msg):
        """
        If the user message is very short (likely a follow-up),
        return the last intent as context hint.
        Examples: 'what about fees?', 'tell me more', 'and the hostel?'
        """
        follow_up_triggers = [
            "what about", "tell me more", "more details", "and the",
            "how about", "what else", "can you explain", "elaborate",
            "anything else", "more info", "details please", "go on"
        ]
        msg_lower = user_msg.lower().strip()
        is_short  = len(msg_lower.split()) <= 5

        if is_short or any(t in msg_lower for t in follow_up_triggers):
            return self.last_intent
        return None

    def clear(self):
        self.history.clear()
        self.last_intent = None

    def get_history(self):
        return list(self.history)


# Global context instance (per session)
context = ContextMemory(maxlen=6)


# â”€â”€ NLP Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def clean_sentence(sentence):
    tokens = nltk.word_tokenize(sentence)
    return [lemmatizer.lemmatize(t.lower()) for t in tokens]

def bag_of_words(sentence):
    tokens = clean_sentence(sentence)
    return np.array([1 if w in tokens else 0 for w in words])

def predict_class(sentence, threshold=0.22):
    bow   = bag_of_words(sentence)
    probs = model.predict(np.array([bow]), verbose=0)[0]
    results = [
        {"intent": classes[i], "probability": float(p)}
        for i, p in enumerate(probs) if p > threshold
    ]
    results.sort(key=lambda x: x["probability"], reverse=True)
    return results if results else [{"intent": "unknown", "probability": 0.0}]

def get_response(tag):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "I'm not sure about that. Please contact the college office at info@college.edu."


# â”€â”€ Main Chat Function (with Context) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def chat(user_message):
    """
    Returns (bot_reply, detected_intent, confidence)
    Uses context memory to handle follow-up questions.
    """
    predicted = predict_class(user_message)
    top       = predicted[0]
    tag       = top["intent"]
    confidence= top["probability"]

    # â”€â”€ Context Boost â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # If confidence is low AND context suggests a follow-up, reuse last intent
    if confidence < 0.45:
        context_hint = context.get_context_hint(user_message)
        if context_hint and context_hint != "unknown":
            tag        = context_hint
            confidence = 0.0   # mark as context-assisted

    reply = get_response(tag)
    context.add(user_message, tag, reply)
    return reply, tag, confidence


def reset_context():
    context.clear()

def get_conversation_history():
    return context.get_history()

