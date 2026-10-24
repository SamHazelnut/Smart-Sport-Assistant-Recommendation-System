# src/recommender.py
import re
import os
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

class SmartSportRecommender:
    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads pre-trained vectorizer, tfidf matrix, and preprocessed dataframe."""
        vec_path = os.path.join(self.model_dir, "tfidf_vectorizer.pkl")
        matrix_path = os.path.join(self.model_dir, "tfidf_matrix.pkl")
        df_path = os.path.join(self.model_dir, "preprocessed_df.pkl")

        if not (os.path.exists(vec_path) and os.path.exists(matrix_path) and os.path.exists(df_path)):
            raise FileNotFoundError("Model artifacts not found. Run 'python src/train.py' first.")

        self.vectorizer = joblib.load(vec_path)
        self.tfidf_matrix = joblib.load(matrix_path)
        self.df = joblib.load(df_path)

    def _clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        tokens = text.split()
        cleaned = [self.lemmatizer.lemmatize(word) for word in tokens if word not in self.stop_words]
        return " ".join(cleaned)

    def recommend(self, fitness_goal: str, equipment: str, difficulty_level: str, target_body_part: str, top_n: int = 10):
        """Inference phase: transforms query and calculates similarity scores."""
        user_query_raw = f"{fitness_goal} {target_body_part} {equipment} {difficulty_level}"
        user_query_clean = self._clean_text(user_query_raw)
        
        # Transform user query using pre-trained vectorizer
        user_vector = self.vectorizer.transform([user_query_clean])
        
        # Compute Cosine Similarity
        similarity_scores = cosine_similarity(user_vector, self.tfidf_matrix).flatten()
        
        results_df = self.df.copy()
        results_df['similarity_score'] = similarity_scores
        results_df['match_percentage'] = (results_df['similarity_score'] * 100).round().astype(int)
        
        ranked_df = results_df.sort_values(by='similarity_score', ascending=False).head(top_n)
        return ranked_df[['Title', 'Type', 'BodyPart', 'Equipment', 'Level', 'Desc', 'match_percentage', 'similarity_score']]