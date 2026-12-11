import json
import urllib.request


def generate_answer(question, context):

    prompt = f"""
You are an AI assistant answering questions from uploaded documents.

Context:
{context}

Question:
{question}

Instructions:
1. Answer using only the provided context.
2. If the context does not contain the answer, say so.
3. Do not invent facts.
4. Give a clear and concise answer.
"""

    data = {
        "model": "qwen2.5:1.5b",
        "prompt": prompt,
        "stream": False
    }

    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result["response"]