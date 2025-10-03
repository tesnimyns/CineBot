# app.py
import streamlit as st
from rag_pipeline import RAGPipeline
import os
from datetime import datetime
from dotenv import load_dotenv

# Charger les variables d'environnement
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Configuration de la page
st.set_page_config(
    page_title="🎬 Assistant Films & Séries",
    page_icon="🎬",
    layout="wide"
)

# CSS pour l'interface
st.markdown("""
<style>
.main-header { font-size: 3rem; font-weight: bold; text-align: center; color: #FF6B6B; margin-bottom: 1rem; }
.sub-header { text-align: center; color: #666; margin-bottom: 2rem; }
.stChatMessage { background-color: #f0f2f6; border-radius: 10px; padding: 10px; margin: 5px 0; }
.source-box { background-color: #e8f4f8; border-left: 4px solid #4CAF50; padding: 10px; margin: 10px 0; border-radius: 5px; }
</style>
""", unsafe_allow_html=True)

# Initialisation session state
if 'rag_pipeline' not in st.session_state:
    st.session_state.rag_pipeline = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'initialized' not in st.session_state:
    st.session_state.initialized = False

# Fonction d'initialisation
def initialize_rag():
    try:
        with st.spinner("🔄 Chargement du modèle et de la base de données..."):
            rag = RAGPipeline(gemini_api_key=GEMINI_API_KEY)
            rag.load_or_create_vectorstore()
            rag.setup_qa_chain(k=5)
            st.session_state.rag_pipeline = rag
            st.session_state.initialized = True
    except Exception as e:
        st.error(f"❌ Erreur lors de l'initialisation: {str(e)}")

# Affichage des messages
def display_message(role, content, timestamp=None):
    with st.chat_message(role):
        st.markdown(content)
        if timestamp:
            st.caption(f"🕐 {timestamp}")

# Affichage des sources
def display_sources(sources):
    with st.expander("📚 Sources utilisées", expanded=False):
        for i, source in enumerate(sources, 1):
            st.markdown(f"""
            <div class="source-box">
                <strong>Source {i}: {source['title']}</strong><br>
                <small>{source['content'][:200]}...</small>
            </div>
            """, unsafe_allow_html=True)

# Initialisation automatique
if not st.session_state.initialized and GEMINI_API_KEY:
    initialize_rag()

# Interface principale
st.markdown('<div class="main-header">🎬 Assistant Films & Séries TV</div>', unsafe_allow_html=True)


if not st.session_state.initialized:
    st.warning("⚠️ Impossible d'initialiser l'assistant. Vérifiez votre clé GEMINI_API_KEY dans le fichier .env")
else:
    # Afficher l'historique
    for msg in st.session_state.chat_history:
        display_message(msg["role"], msg["content"], msg.get("timestamp"))
        if "sources" in msg:
            display_sources(msg["sources"])

    # Zone de saisie
    user_input = st.chat_input("💬 Posez votre question sur les films et séries...")
    if user_input:
        timestamp = datetime.now().strftime("%H:%M:%S")
        st.session_state.chat_history.append({"role": "user", "content": user_input, "timestamp": timestamp})
        display_message("user", user_input, timestamp)

        with st.chat_message("assistant"):
            with st.spinner("🤔 Recherche en cours..."):
                try:
                    # 1️⃣ Récupérer la réponse LLM + RAG
                    result = st.session_state.rag_pipeline.query(user_input, return_sources=True)
                    answer = result["answer"]
                    sources = result.get("sources", [])

                    # 2️⃣ Afficher la réponse principale
                    st.markdown(answer)
                    st.caption(f"🕐 {datetime.now().strftime('%H:%M:%S')}")
                    if sources:
                        display_sources(sources)

                    # 3️⃣ Ajouter à l'historique
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "sources": sources
                    })

                    # 4️⃣ Récupérer les recommandations basées sur la similarité
                    recs = st.session_state.RAGPipeline.get_recommendations(user_input, k=5)

                    if recs:
                        st.subheader("✨ Suggestions de films/séries similaires :")
                        for i, r in enumerate(recs, 1):
                            st.markdown(f"**{i}. {r['title']}** — Similarité: {r['similarity_score']:.2f}")
                            st.write(r["content"][:300] + "…")  # Affiche un extrait

                except Exception as e:
                    error_msg = f"❌ Erreur: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_msg,
                        "timestamp": datetime.now().strftime("%H:%M:%S")
                    })
