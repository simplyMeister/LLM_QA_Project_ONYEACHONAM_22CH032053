"""
LLM_QA_CLI.py
Simple Python CLI app that:
 - accepts a natural-language question
 - does basic preprocessing (lowercase, tokenization, punctuation removal)
 - constructs a prompt and calls the OpenAI API (expects OPENAI_API_KEY env var)
 - displays the final answer

Requirements:
 pip install openai
"""

import os
import re
import sys
import json
import openai

# Configure model & key (expects OPENAI_API_KEY in env)
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_KEY:
    print("Error: Please set the OPENAI_API_KEY environment variable.")
    sys.exit(1)
openai.api_key = OPENAI_KEY

MODEL = "gpt-4o-mini"  # change to an available model if needed

def preprocess(text: str) -> str:
    """Lowercase, remove punctuation, simple tokenization (spaces)."""
    text = text.lower()
    # remove punctuation (keep letters, numbers, spaces)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    # collapse multi-space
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
    # extract text safely
    try:
        return resp["choices"][0]["message"]["content"].strip()
    except Exception:
        return json.dumps(resp, indent=2)

def main():
    print("=== LLM Q&A CLI ===")
    while True:
        question = input("\nEnter your question (or type 'exit' to quit): ").strip()
        if question.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        processed = preprocess(question)
        print(f"\n[Processed question]: {processed}")
        prompt = build_prompt(processed)
        print("\n[Sending to LLM...]\n")
        answer = query_llm(prompt)
        print("\n[LLM Answer]\n")
        print(answer)
        # short separation
        print("\n" + "="*40)

if __name__ == "__main__":
    main()
