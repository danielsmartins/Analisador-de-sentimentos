# HMM Sentiment Analysis Server

Este projeto implementa um sistema de Análise de Sentimento utilizando **Hidden Markov Models (HMM)** treinado no dataset IMDB. O sistema funciona através de uma arquitetura Cliente-Servidor, onde uma API em Python processa as requisições e retorna se o texto é **Positivo** ou **Negativo**.

## 📂 Estrutura dos Arquivos

* **`treinar.py`**: Script responsável por baixar o dataset, treinar os modelos HMM e gerar os arquivos `.pkl`
* **`servidor.py`**: API (FastAPI) que carrega os modelos treinados e abre um endpoint local para receber textos
* **`avaliar.py`**: Script para medir a acurácia do modelo no conjunto de teste
* **`modelo_pos.pkl` / `modelo_neg.pkl`**: Os "cérebros" do modelo já treinados e salvos
* **`vocabulario.json`**: Mapeamento de palavras para índices numéricos (essencial para o servidor)
* **`imdb.npz`**: Cache do dataset baixado (para não precisar baixar da internet toda vez)

---

## 🛠️ Instalação e Requisitos

É necessário ter o **Python 3.10 ou 3.11** instalado.

1. Abra o terminal na pasta do projeto
2. Instale as dependências necessárias executando o comando abaixo:

```bash
pip install numpy hmmlearn fastapi uvicorn joblib requests scikit-learn
``` 
## 🚀 Como Rodar
Como os arquivos de modelo (.pkl) já estão na pasta, você não precisa treinar novamente. Basta iniciar o servidor.

1. Iniciar o Servidor
No terminal, execute:

```bash
python servidor.py
``` 
Você verá a mensagem:
Uvicorn running on http://127.0.0.1:8000

## 2. Consumir a API (Navegador)
O servidor estará escutando requisições POST no endereço local.

URL da API: http://127.0.0.1:8000/predict

Formato do JSON (Body):

```json
{
  "text": "this movie is absolutely amazing"
}
```

Ou abra o http://127.0.0.1:8000/docs, vá na rota predics e em "Try it out"
