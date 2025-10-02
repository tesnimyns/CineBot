
import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
import os
from tqdm import tqdm

class EmbeddingStore:
    def __init__(self, persist_directory="./chroma_db", model_name="sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialise le store d'embeddings
        
        Args:
            persist_directory: Dossier où sauvegarder ChromaDB
            model_name: Modèle HuggingFace pour les embeddings
        """
        self.persist_directory = persist_directory
        self.model_name = model_name
        
        # Initialiser le modèle d'embeddings HuggingFace
        print(f"Chargement du modèle d'embeddings: {model_name}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},  # Changer en 'cuda' si GPU disponible
            encode_kwargs={'normalize_embeddings': True}
        )
        
        self.vectorstore = None
    
    def create_vectorstore_from_csv(self, csv_path="./content/movies_prepared.csv", batch_size=100):
        """
        Crée le vectorstore à partir du CSV préparé
        
        Args:
            csv_path: Chemin vers le CSV des films
            batch_size: Taille des batches pour l'insertion
        """
        print(f"Lecture du fichier: {csv_path}")
        df = pd.read_csv(csv_path)
        
        # Créer des documents Langchain
        documents = []
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Création des documents"):
            doc = Document(
                page_content=row['document'],
                metadata={
                    'title': row['title'],
                    'source': 'kaggle_movies',
                    'doc_id': idx
                }
            )
            documents.append(doc)
        
        print(f"Création du vectorstore avec {len(documents)} documents...")
        
        # Créer ChromaDB en batch pour éviter les problèmes de mémoire
        if os.path.exists(self.persist_directory):
            print(f"Suppression de l'ancien vectorstore...")
            import shutil
            shutil.rmtree(self.persist_directory)
        
        # Créer le vectorstore par batches
        for i in tqdm(range(0, len(documents), batch_size), desc="Insertion dans ChromaDB"):
            batch = documents[i:i + batch_size]
            
            if i == 0:
                # Première batch: créer le vectorstore
                self.vectorstore = Chroma.from_documents(
                    documents=batch,
                    embedding=self.embeddings,
                    persist_directory=self.persist_directory
                )
            else:
                # Batches suivantes: ajouter au vectorstore existant
                self.vectorstore.add_documents(batch)
        
        print(f"✅ Vectorstore créé avec succès dans: {self.persist_directory}")
        return self.vectorstore
    
    def load_vectorstore(self):
        """
        Charge un vectorstore existant
        """
        if not os.path.exists(self.persist_directory):
            raise FileNotFoundError(f"Le vectorstore n'existe pas: {self.persist_directory}")
        
        print(f"Chargement du vectorstore depuis: {self.persist_directory}")
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        print("✅ Vectorstore chargé avec succès")
        return self.vectorstore
    
    def search(self, query, k=5):
        """
        Recherche dans le vectorstore
        
        Args:
            query: Question de l'utilisateur
            k: Nombre de résultats à retourner
        """
        if self.vectorstore is None:
            self.load_vectorstore()
        
        results = self.vectorstore.similarity_search(query, k=k)
        return results
    
    def search_with_score(self, query, k=5):
        """
        Recherche avec scores de similarité
        """
        if self.vectorstore is None:
            self.load_vectorstore()
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results


if __name__ == "__main__":
    # Script de création du vectorstore
    store = EmbeddingStore()
    
    # Créer le vectorstore (à exécuter une seule fois)
    store.create_vectorstore_from_csv()
    
    # Test de recherche
    print("\n" + "="*50)
    print("Test de recherche")
    print("="*50)
    results = store.search("action movies with high ratings", k=3)
    
    for i, doc in enumerate(results, 1):
        print(f"\n--- Résultat {i} ---")
        print(doc.page_content[:200] + "...")