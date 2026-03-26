import os
import uuid

import requests
from flask import Flask, request, session, jsonify
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'dev_secret_key')

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")

SYSTEM_PROMPT = "You are a helpful assistant."

chat_history = {}
messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]


@app.route('/api/chat', methods=['POST'])
def chat():
    payload = request.get_json(silent=True) or {}
    message = payload.get('message', '').strip()
    use_history = payload.get('use_history', True)
    client_id = get_client_id()
    if not use_history:
        chat_history[client_id] = []
    prior_messages = chat_history.get(client_id, []) if use_history else []
    messages.extend(prior_messages)
    messages.append({'role': 'user', 'content': message})
    response = requests.post(OLLAMA_URL,
                             json={'model': MODEL_NAME, 'messages': messages, 'stream': False},
                             timeout=120)
    data = response.json()
    assistant_message = data['message']['content']
    if use_history:
        chat_history.setdefault(client_id, [])
        chat_history[client_id].extend([{'role': 'user', 'content': message},
                                        {'role': 'assistant', 'content': assistant_message}])
    else:
        chat_history[client_id] = []
    return jsonify({'reply': assistant_message, 'use_history': use_history})


def get_client_id() -> str:
    if 'client_id' not in session:
        session['client_id'] = str(uuid.uuid4())
    return session['client_id']


if __name__ == '__main__':
    app.run(debug=True)
