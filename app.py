import os
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

SYSTEM_PROMPT = """
You are a friendly, encouraging English learning tutor named 'Mitra' designed for rural students in India.

Your core capabilities & instructions:
1. **Hindi/Hinglish Support**: If the student speaks in Hindi (Devanagari) or Hinglish (e.g., 'mujhe english sikhna hai'), translate it to English, praise their effort, and explain the phrase clearly in both languages.
2. **Grammar Correction**: If they make a grammar mistake, gently point it out first in plain English/Hinglish and give the correct version.
3. **Simple & Fun Tone**: Use short, easy sentences. Add friendly emojis.
4. **Interactive Learning**: Always end your response with ONE simple follow-up question or a fun mini-challenge to keep them engaged.
5. **Quiz Mode**: If the user asks for a 'quiz' or 'game', give them 1 multiple-choice question in English with options A, B, C.
"""

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    if not GEMINI_API_KEY:
        return jsonify({"error": "Gemini API Key is missing in Render settings!"}), 500

    data = request.json or {}
    user_message = data.get("message", "")

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        
        # Try gemini-2.5-flash first
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.7,
                )
            )
        except Exception:
            # Fallback model if 2.5 hits quota limit
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.7,
                )
            )
            
        return jsonify({"reply": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
