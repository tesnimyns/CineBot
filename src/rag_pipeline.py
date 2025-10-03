
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from embedding_store import EmbeddingStore
import os
from dotenv import load_dotenv

# Charger les variables d'environnement depuis .env
load_dotenv()

# Récupérer les clés
hugging_face_api_key = os.getenv("HUGGINGFACE_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")


class RAGPipeline:
    def __init__(self, gemini_api_key, model_name="gemini-2.5-pro"):
        """
        Initialise le pipeline RAG
        
        Args:
            gemini_api_key: Clé API Google Gemini
            model_name: Modèle Gemini à utiliser (gemini-1.5-flash ou gemini-1.5-pro)
        """
        self.gemini_api_key = gemini_api_key
        
        
        # Initialiser le modèle Gemini
        print(f"Initialisation du modèle Gemini: {model_name}")
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.7,
            google_api_key=gemini_api_key,
            convert_system_message_to_human=True
        )
        
        # Initialiser le store d'embeddings
        self.embedding_store = EmbeddingStore()
        self.vectorstore = None
        
        # Template de prompt personnalisé
        self.prompt_template = """Tu es un assistant IA expert en films et séries TV. 
Tu dois répondre aux questions des utilisateurs en te basant sur les informations fournies.

Contexte (informations sur les films/séries):
{context}

Question de l'utilisateur: {question}

Instructions:
- Réponds de manière conversationnelle et amicale
- ne Base-toi uniquement sur les informations du contexte fourni
- Donne des recommandations pertinentes quand c'est approprié
- Mentionne le titre, l'année, les genres et la note quand c'est pertinent
- Si plusieurs films correspondent, présente-les de manière organisée

Réponse:"""
        
        self.qa_chain = None
    
    def load_or_create_vectorstore(self, csv_path=None):
        """
        Charge ou crée le vectorstore
        """
        try:
            self.vectorstore = self.embedding_store.load_vectorstore()
            print("✅ Vectorstore chargé")
        except FileNotFoundError:
            if csv_path is None:
                raise ValueError("Le vectorstore n'existe pas. Fournir csv_path pour le créer.")
            print("Création du vectorstore...")
            self.vectorstore = self.embedding_store.create_vectorstore_from_csv(csv_path)
        
        return self.vectorstore
    
    def setup_qa_chain(self, k=5):
        """
        Configure la chaîne de questions-réponses
        
        Args:
            k: Nombre de documents à récupérer
        """
        if self.vectorstore is None:
            self.load_or_create_vectorstore()
        
        # Créer le prompt
        prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "question"]
        )
        
        # Créer la chaîne RAG
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": k}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
        
        print("✅ Chaîne QA configurée")
        return self.qa_chain
    
    def query(self, question, return_sources=True):
        """
        Pose une question au système RAG
        
        Args:
            question: Question de l'utilisateur
            return_sources: Si True, retourne aussi les documents sources
        
        Returns:
            Dict avec 'answer' et optionnellement 'sources'
        """
        if self.qa_chain is None:
            self.setup_qa_chain()
        
        print(f"\n🔍 Question: {question}")
        result = self.qa_chain.invoke({"query": question})
        
        response = {
            "answer": result["result"]
        }
        
        
        
        return response
    
    def chat(self, question):
        """
        Version simplifiée pour le chat (sans sources détaillées)
        """
        result = self.query(question, return_sources=False)
        return result["answer"]
    
    def get_recommendations(self, query, k=5):
        """
        Obtient des recommandations basées sur une requête
        """
        if self.vectorstore is None:
            self.load_or_create_vectorstore()
        
        # Recherche de similarité
        results = self.embedding_store.search_with_score(query, k=k)
        
        recommendations = []
        for doc, score in results:
            recommendations.append({
                "title": doc.metadata.get("title", "Unknown"),
                "content": doc.page_content,
                "similarity_score": float(score)
            })
        
        return recommendations


# Fonction helper pour tester
def test_rag_pipeline(api_key):
    """
    Fonction de test du pipeline
    """
    print("="*60)
    print("TEST DU PIPELINE RAG")
    print("="*60)
    
    # Initialiser le pipeline
    rag = RAGPipeline(gemini_api_key=api_key)
    rag.load_or_create_vectorstore()
    rag.setup_qa_chain()
    
    # Questions de test
    test_questions = [
        "Recommande-moi des films d'action avec de bonnes notes",
        "Quels sont les meilleurs films de science-fiction?",
        "Je cherche une comédie romantique"
    ]
    
    for question in test_questions:
        print(f"\n{'='*60}")
        result = rag.query(question)
        print(f"Q: {question}")
        print(f"R: {result['answer']}")
        
        if 'sources' in result:
            print(f"\n📚 Sources utilisées:")
            for i, source in enumerate(result['sources'][:3], 1):
                print(f"  {i}. {source['title']}")


if __name__ == "__main__":
    # Exemple d'utilisation
    # Remplacer par votre vraie clé API
    API_KEY = os.getenv("GEMINI_API_KEY")
    
    test_rag_pipeline(API_KEY)