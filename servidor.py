import joblib
import json
import numpy as np
import re
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from pyngrok import ngrok
import math

# Configurações
NUM_WORDS = 3000 

app = FastAPI()

print("Carregando modelos e vocabulário")

# Carrega os arquivos gerados pelo treinar.py
hmm_pos = joblib.load("modelo_pos.pkl")
hmm_neg = joblib.load("modelo_neg.pkl")

with open("vocabulario.json", "r") as f:
    word_index = json.load(f)

print("Sistema pronto!")

class ReviewRequest(BaseModel):
    text: str

def safe_number(x):
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return None  # ou 0, ou "inf", você escolhe
    return x


def preprocess_input(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    sequence = []
    
    for word in words:
        if word in word_index:
            idx = word_index[word]

            if idx > 0 and idx < NUM_WORDS: 
                sequence.append(idx)
    return np.array(sequence)

@app.post("/predict")
def predict(req: ReviewRequest):
    print(f"\n recebido: '{req.text}'")
    
    seq = preprocess_input(req.text)
    
    if len(seq) == 0:
        return {
            "sentiment": "Neutro (Vazio)",
            "pos_log_prob": None,
            "neg_log_prob": None
        }
        
    seq_reshaped = seq.reshape(-1, 1)
    
    try:
        score_pos = hmm_pos.score(seq_reshaped)
    except:
        score_pos = -float('inf')
        
    try:
        score_neg = hmm_neg.score(seq_reshaped)
    except:
        score_neg = -float('inf')

    winner = "Positivo" if score_pos > score_neg else "Negativo"
    
    
    response_payload = {
        "sentiment": winner,
        "pos_log_prob": safe_number(score_pos),
        "neg_log_prob": safe_number(score_neg),
        "words_count": len(seq)
    }

    print(f" enviado {response_payload}")
    return response_payload

# Se rodar este arquivo direto, inicia o servidor
if __name__ == "__main__": 

    # Inicia o servidor
    uvicorn.run(app, host="127.0.0.1", port=8000)