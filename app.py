"""
app.py - Flask web GUI for the LLM Q&A system.

How to run locally:
 1. export OPENAI_API_KEY="sk-..."
 2. pip install -r requirements.txt
 3. python app.py
 4. Open http://127.0.0.1:5000

This web app:
 - Accepts a question via a web form
 - Shows processed question, raw LLM response, and cleaned answer
 - Uses the same preprocessing logic as the CLI
"""

import os
import re
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import openai

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "change-me-for-production")

OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_KEY:
    raise RuntimeError("Set OPENAI_API_KEY environment variable before running the app.")
openai.api_key = OPENAI_KEY
MODEL = "gpt-4o-mini"

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_prompt(processed_question: str) -> str:
    template = (
        "You are a helpful question-answering assistant. "
        "A user asked the following question (preprocessed):\n\n"
        f"\"{processed_question}\"\n\n"
        "Please provide a clear, concise answer. If you need to ask clarifying "
        "questions, ask them. Otherwise, answer directly and provide short bullet points "
        "if applicable."
    )
    return template

def query_llm(prompt: str) -> str:
    resp = openai.ChatCompletion.create(
        model=MODEL,
        messages=[
            {"role":"system", "content":"You are a helpful assistant."},
            {"role":"user", "content":prompt}
        ],
        max_tokens=400,
        temperature=0.2
    )
    try:
        return resp["choices"][0]["message"]["content"].strip()
    except Exception:
        return str(resp)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        question = request.form.get("question", "").strip()
        if not question:
            flash("Please enter a question.", "warning")
            return redirect(url_for("index"))
        processed = preprocess(question)
        prompt = build_prompt(processed)
        llm_raw = query_llm(prompt)
        return render_template("index.html",
                               question=question,
                               processed=processed,
                               llm_raw=llm_raw,
                               answer=llm_raw)
    return render_template("index.html", question=None)

# Optional API endpoint for programmatic access
@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = request.get_json() or {}
    question = data.get("question", "")
    if not question:
        return jsonify({"error":"No question provided."}), 400
    processed = preprocess(question)
    prompt = build_prompt(processed)
    llm_raw = query_llm(prompt)
    return jsonify({
        "question": question,
        "processed": processed,
        "llm_raw": llm_raw,
        "answer": llm_raw
    })

if __name__ == "__main__":
    app.run(debug=True)
