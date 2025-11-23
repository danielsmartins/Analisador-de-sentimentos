# ARQUIVO: avaliar.py
import joblib
import numpy as np
import json
import requests
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


NUM_WORDS = 3000
INDEX_FROM = 3
N_AMOSTRAS_POR_CLASSE = 5000

print("--- INICIANDO SCRIPT DE AVALIAÇÃO ---")

#  Carregar Modelos Treinados
print("1. Carregando modelos do disco...")
if not os.path.exists("modelo_pos.pkl") or not os.path.exists("modelo_neg.pkl"):
    raise FileNotFoundError("ERRO: Modelos não encontrados. Rode 'python treinar.py' primeiro!")

hmm_pos = joblib.load("modelo_pos.pkl")
hmm_neg = joblib.load("modelo_neg.pkl")
print("   -> Modelos carregados com sucesso.")

# baixar dados 
def download_imdb_manual():
    path_npz = "imdb.npz"
    if not os.path.exists(path_npz):
        print("   -> Baixando dataset IMDB...")
        url_data = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz"
        r = requests.get(url_data)
        with open(path_npz, "wb") as f:
            f.write(r.content)
            
    with np.load(path_npz, allow_pickle=True) as f:
        x_train, y_train = f['x_train'], f['y_train']
        x_test, y_test = f['x_test'], f['y_test']

    # Ajuste de índices (Simulando Keras)
    x_train_new = [[i + INDEX_FROM for i in seq] for seq in x_train]
    x_test_new = [[i + INDEX_FROM for i in seq] for seq in x_test]
        
    return (np.array(x_train_new, dtype=object), y_train), (np.array(x_test_new, dtype=object), y_test)

print("2. Carregando dados brutos...")
(x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = download_imdb_manual()


def preprocess_for_hmm(sequences, index_from=3):
    processed_sequences = []
    original_indices = [] 
    
    for i, seq in enumerate(sequences):
        np_seq = np.array(seq)
        # Filtra índices reservados e limita ao vocabulário
        filtered_seq = np_seq[(np_seq >= index_from) & (np_seq < NUM_WORDS)]
        normalized_seq = filtered_seq - index_from
        
        if len(normalized_seq) > 0:
            processed_sequences.append(normalized_seq)
            original_indices.append(i)
            
    return processed_sequences, original_indices

print("3. Processando e dividindo dados ")


x_train_proc, idx_train = preprocess_for_hmm(x_train_raw, INDEX_FROM)
y_train_proc = y_train_raw[idx_train]


x_test_proc, idx_test = preprocess_for_hmm(x_test_raw, INDEX_FROM)
y_test_proc = y_test_raw[idx_test]


x_train_final, x_val, y_train_final, y_val = train_test_split(
    x_train_proc,
    y_train_proc,
    test_size=0.2,
    random_state=42
)


x_train_final_np = np.array(x_train_final, dtype=object)
y_train_final_np = np.array(y_train_final)

# Filtra Positivos (os primeiros 5000)
x_pos = x_train_final_np[y_train_final_np == 1][:N_AMOSTRAS_POR_CLASSE]
# Filtra Negativos (os primeiros 5000)
x_neg = x_train_final_np[y_train_final_np == 0][:N_AMOSTRAS_POR_CLASSE]

# Junta para avaliação
x_eval_train = np.concatenate((x_pos, x_neg))
y_eval_train = np.concatenate((np.ones(len(x_pos)), np.zeros(len(x_neg))))

print(f"   -> Dados de Treino (Usados no Fit): {len(x_eval_train)} amostras")
print(f"   -> Dados de Validação: {len(x_val)} amostras")
print(f"   -> Dados de Teste: {len(x_test_proc)} amostras")

# 4. Função de Avaliação 
def evaluate_model(hmm_pos, hmm_neg, x_data, y_data, description=""):
    print(f"\n--- Iniciando avaliação no conjunto: {description} ---")
    predicoes = []

    for i, review in enumerate(x_data):
        if i % 1000 == 0 and i > 0:
            print(f"   Processado {i}/{len(x_data)}...")

        if len(review) == 0:
            predicoes.append(0)
            continue

        review_flat = review.reshape(-1, 1)

        try:
            log_prob_pos = hmm_pos.score(review_flat)
        except:
            log_prob_pos = -float('inf')

        try:
            log_prob_neg = hmm_neg.score(review_flat)
        except:
            log_prob_neg = -float('inf')

        if log_prob_pos > log_prob_neg:
            predicoes.append(1)
        else:
            predicoes.append(0)

    print(f"Avaliação do conjunto '{description}' concluída.")

    acuracia = accuracy_score(y_data, predicoes)
    print(f"\n--- Resultados para: {description} ---")
    print(f"Acurácia Global: {acuracia * 100:.2f}%")
    print("-----------------------------------")
    
    target_names = ['Classe 0 (Negativo)', 'Classe 1 (Positivo)']
    print(classification_report(y_data, predicoes, target_names=target_names))

    return acuracia



#  Treino
evaluate_model(hmm_pos, hmm_neg, x_eval_train, y_eval_train, description="TREINO (Subset usado no fit)")

#  Validação
evaluate_model(hmm_pos, hmm_neg, x_val, y_val, description="VALIDAÇÃO")

#  Teste Final
evaluate_model(hmm_pos, hmm_neg, x_test_proc, y_test_proc, description="TESTE (Final)")