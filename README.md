# CineBot
CineBot est un assistant IA capable de répondre à des questions sur les films et séries et propose des recommandations basées sur vos préférences .
Fonctionnalités :
- 💬 **Chatbot intelligent** : Posez des questions sur les films et séries, l'Assistant IA répond de manière conversationnelle et détaillée.
- 🎯 **Recommandations personnalisées** : En plus de répondre aux questions, l'Assistant IA propose des suggestions de films et séries similaires basées sur vos intérêts.
- 🔍 **Recherche contextuelle** : Grâce à un moteur de recherche vectoriel (RAG + embeddings), le chatbot récupère les informations les plus pertinentes à partir d’une base de données de films/séries.

## Structure du projet
```bash
├── src
│ ├── app.py                   # Point d’entrée pour lancer l’application Streamlit.
│ ├── data_preprocessing.py    # Scripts de prétraitement des données.
│ ├── embedding_storage.py     # Gestion du stockage des embeddings.
│ └── rag_pipeline.py          # Pipeline RAG pour les questions/réponses.
└──  requirements.txt
 ```

## Technologies
- Python 3.11
- Streamlit
- LangChain
- HuggingFace Embeddings
- ChromaDB
- Google Gemini (via API)


##  Installation
#### 1.Cloner le repository 
#### 2.Créer un environnement virtuel et installer les dépendances :
 ```bash
python -m venv venv
source venv/bin/activate  # sur Windows: venv\Scripts\activate
pip install -r requirements.txt
 ```
#### 3.Ajouter les clés API dans .env :
```bash
GEMINI_API_KEY=VOTRE_CLE_GEMINI
HUGGINGFACE_API_KEY=VOTRE_CLE_HUGGINGFACE
 ```
#### 6.Créer le vectorstore à partir du CSV (si nécessaire) :
```bash
python embedding_store.py
 ```
#### 5.Lancer Streamlit :
```bash
streamlit run app.py
 ```
