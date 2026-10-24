# src/train.py
import re
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    tokens = text.split()
    cleaned = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(cleaned)

def combine_features(row):
    title = clean_text(row['Title'])
    desc = clean_text(row['Desc'])
    e_type = clean_text(row['Type'])
    body_part = clean_text(row['BodyPart'])
    equipment = clean_text(row['Equipment'])
    level = clean_text(row['Level'])
    
    # Weighting categorical terms
    return f"{title} {desc} {e_type} {e_type} {body_part} {body_part} {equipment} {equipment} {level}"

def train_and_save(dataset_path: str = "data/workout_dataset.csv", output_dir: str = "models"):
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading and preprocessing dataset...")
    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=['Title', 'Desc']).reset_index(drop=True)
    
    for col in ['Type', 'BodyPart', 'Equipment', 'Level']:
        if col in df.columns:
            df[col] = df[col].fillna('').astype(str).str.strip()

    df['exercise_text'] = df.apply(combine_features, axis=1)

    print("Building TF-IDF Vector Space...")
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(df['exercise_text'])

    # Save artifacts
    print("Saving vectorizer, matrix, and dataframe...")
    joblib.dump(vectorizer, os.path.join(output_dir, "tfidf_vectorizer.pkl"))
    joblib.dump(tfidf_matrix, os.path.join(output_dir, "tfidf_matrix.pkl"))
    joblib.dump(df, os.path.join(output_dir, "preprocessed_df.pkl"))
    print("Training complete! Model artifacts saved to 'models/' directory.")

if __name__ == "__main__":
    train_and_save()