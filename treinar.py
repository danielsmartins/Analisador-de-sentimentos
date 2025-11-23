import numpy as np
from tensorflow.keras.datasets import imdb
from hmmlearn import hmm
import joblib
import json
import warnings

warnings.filterwarnings("ignore")

# CONFIGURAÇÕES  
NUM_WORDS = 3000
INDEX_FROM = 3
N_ESTADOS = 4
N_AMOSTRAS_POR_CLASSE = 5000

print("1. Baixando/Carregando dados do IMDB...")
# Carrega dados para treino
(x_train, y_train), _ = imdb.load_data(num_words=NUM_WORDS, index_from=INDEX_FROM)

# Pega o dicionário de palavras para salvar (para o servidor usar depois sem precisar do Keras)
word_index = imdb.get_word_index()

def preprocess_for_hmm(sequences, index_from=3):
    processed_sequences = []
    for seq in sequences:
        np_seq = np.array(seq)
        filtered_seq = np_seq[np_seq >= index_from]
        normalized_seq = filtered_seq - index_from
        if len(normalized_seq) > 0:
            processed_sequences.append(normalized_seq)
    return processed_sequences

print("2. Processando dados...")
x_train_processed = preprocess_for_hmm(x_train, INDEX_FROM)
# Sincroniza labels
y_train_processed = y_train[[len(s) > 0 for s in preprocess_for_hmm(x_train, INDEX_FROM)]]

# Separa as classes
x_train_np = np.array(x_train_processed, dtype=object)

# Pega amostras Positivas
x_train_pos = x_train_np[y_train_processed == 1][:N_AMOSTRAS_POR_CLASSE]
lengths_pos = [len(seq) for seq in x_train_pos]
x_train_pos_flat = np.concatenate(x_train_pos).reshape(-1, 1)

# Pega amostras Negativas
x_train_neg = x_train_np[y_train_processed == 0][:N_AMOSTRAS_POR_CLASSE]
lengths_neg = [len(seq) for seq in x_train_neg]
x_train_neg_flat = np.concatenate(x_train_neg).reshape(-1, 1)

print(f"3. Treinando HMMs com {N_AMOSTRAS_POR_CLASSE} amostras cada...")

# Treina Positivo
hmm_pos = hmm.CategoricalHMM(n_components=N_ESTADOS, n_iter=50, random_state=42, init_params='ste', params='ste')
hmm_pos.n_features = NUM_WORDS
hmm_pos.fit(x_train_pos_flat, lengths_pos)
print("   - HMM Positivo OK.")

# Treina Negativo
hmm_neg = hmm.CategoricalHMM(n_components=N_ESTADOS, n_iter=50, random_state=42, init_params='ste', params='ste')
hmm_neg.n_features = NUM_WORDS
hmm_neg.fit(x_train_neg_flat, lengths_neg)
print("   - HMM Negativo OK.")

print("4. Salvando arquivos para o servidor...")
joblib.dump(hmm_pos, "modelo_pos.pkl")
joblib.dump(hmm_neg, "modelo_neg.pkl")

# Salva o dicionário de palavras em JSON puro
with open("vocabulario.json", "w") as f:
    json.dump(word_index, f)

print("✅ CONCLUÍDO! Agora você pode rodar o 'servidor.py'.")