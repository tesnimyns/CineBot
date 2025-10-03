
import pandas as pd
import os

# ---------------------------
# 1. Charger les datasets
# ---------------------------

# IMDb datasets (TSV)
print("Chargement des fichiers IMDb...")
basics = pd.read_csv("./data/title.basics.tsv", sep="\t", low_memory=False)
ratings = pd.read_csv("./data/title.ratings.tsv", sep="\t")

# Kaggle dataset (CSV)
print("Chargement du dataset Kaggle...")
movies_kaggle = pd.read_csv("./data/movies_metadata.csv", low_memory=False)

# ---------------------------
# 2. Nettoyer et filtrer
# ---------------------------

# Garder uniquement films et séries dans IMDb
basics = basics[basics["titleType"].isin(["movie", "tvSeries"])]

# Joindre les notes IMDb
imdb = basics.merge(ratings, on="tconst", how="left")

# Nettoyer Kaggle : supprimer lignes sans overview
movies_kaggle = movies_kaggle[movies_kaggle["overview"].notna()]

# Garder uniquement colonnes utiles
movies_kaggle = movies_kaggle[
    ["title", "release_date", "genres", "overview", "vote_average"]
]

# Supprimer doublons
movies_kaggle = movies_kaggle.drop_duplicates(subset="title")

# ---------------------------
# 3. Créer les documents textuels
# ---------------------------

documents = []
titles = []

print("Création des documents textuels...")

for idx, row in movies_kaggle.iterrows():
    try:
        title = str(row["title"])
        year = str(row["release_date"]).split("-")[0] if pd.notna(row["release_date"]) else "Unknown"
        genres = str(row["genres"])
        summary = str(row["overview"])
        rating = str(row["vote_average"])

        doc_text = f"""
        Title: {title}
        Year: {year}
        Genres: {genres}
        Summary: {summary}
        Rating: {rating}
        """

        documents.append(doc_text.strip())
        titles.append(title)

    except Exception as e:
        print(f"Erreur ligne {idx}: {e}")

print(f"{len(documents)} documents créés.")

# ---------------------------
# 4. Sauvegarder les résultats
# ---------------------------

# Sauvegarde en CSV pour vérifier
output_file = "./content/movies_prepared.csv"
pd.DataFrame({"title": titles, "document": documents}).to_csv(output_file, index=False)

print(f"✅ Fichier prêt : {output_file}")
print("Ces documents peuvent maintenant être utilisés pour créer les embeddings RAG.")

