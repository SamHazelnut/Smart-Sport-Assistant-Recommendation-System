# src/recommender.py
import re
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from translator import translate_query

# Conversational filler words that should not distort TF-IDF query weights
CONVERSATIONAL_STOPWORDS = {
    "want", "need", "like", "give", "show", "do", "doing", "would", "get", "got",
    "good", "best", "workout", "workouts", "exercise", "exercises", "please",
    "routine", "day", "target", "focus", "feel", "looking", "look", "try"
}

# Anatomical hierarchy and natural language synonym dictionary
BODY_HIERARCHY = {
    "Lower Body": ["Quadriceps", "Hamstrings", "Calves", "Glutes", "Abductors", "Adductors"],
    "Upper Body": ["Chest", "Shoulders", "Biceps", "Triceps", "Forearms", "Lats", "Middle Back", "Traps"],
    "Core": ["Abdominals", "Lower Back"]
}

BODY_PART_SYNONYMS = {
    # Lower Body / Legs
    "lower body": ["Quadriceps", "Hamstrings", "Calves", "Glutes", "Abductors", "Adductors"],
    "leg": ["Quadriceps", "Hamstrings", "Calves", "Glutes", "Abductors", "Adductors"],
    "legs": ["Quadriceps", "Hamstrings", "Calves", "Glutes", "Abductors", "Adductors"],
    "quad": ["Quadriceps"],
    "quads": ["Quadriceps"],
    "quadriceps": ["Quadriceps"],
    "thigh": ["Quadriceps", "Hamstrings"],
    "thighs": ["Quadriceps", "Hamstrings"],
    "hamstring": ["Hamstrings"],
    "hamstrings": ["Hamstrings"],
    "hammies": ["Hamstrings"],
    "calf": ["Calves"],
    "calves": ["Calves"],
    "glute": ["Glutes"],
    "glutes": ["Glutes"],
    "butt": ["Glutes"],
    "buttocks": ["Glutes"],
    "hip": ["Glutes", "Abductors", "Adductors"],
    "hips": ["Glutes", "Abductors", "Adductors"],
    "groin": ["Adductors"],
    "adductor": ["Adductors"],
    "adductors": ["Adductors"],
    "abductor": ["Abductors"],
    "abductors": ["Abductors"],

    # Upper Body - Arms & Hands
    "arm": ["Biceps", "Triceps", "Forearms"],
    "arms": ["Biceps", "Triceps", "Forearms"],
    "hand": ["Forearms", "Biceps", "Triceps"],
    "hands": ["Forearms", "Biceps", "Triceps"],
    "bicep": ["Biceps"],
    "biceps": ["Biceps"],
    "tricep": ["Triceps"],
    "triceps": ["Triceps"],
    "forearm": ["Forearms"],
    "forearms": ["Forearms"],
    "wrist": ["Forearms"],
    "wrists": ["Forearms"],
    "grip": ["Forearms"],

    # Upper Body - Chest
    "chest": ["Chest"],
    "pec": ["Chest"],
    "pecs": ["Chest"],
    "pectoral": ["Chest"],
    "pectorals": ["Chest"],

    # Upper Body - Shoulders & Traps
    "shoulder": ["Shoulders"],
    "shoulders": ["Shoulders"],
    "delt": ["Shoulders"],
    "delts": ["Shoulders"],
    "deltoid": ["Shoulders"],
    "deltoids": ["Shoulders"],
    "trap": ["Traps"],
    "traps": ["Traps"],
    "trapezius": ["Traps"],

    # Upper Body - Back (Specific regions ordered before generic 'back')
    "lower back": ["Lower Back"],
    "lumbar": ["Lower Back"],
    "middle back": ["Middle Back"],
    "mid back": ["Middle Back"],
    "upper back": ["Lats", "Middle Back", "Traps"],
    "lat": ["Lats"],
    "lats": ["Lats"],
    "latissimus": ["Lats"],
    "back": ["Lats", "Middle Back", "Lower Back"],

    # Core & Abs
    "sixpack": ["Abdominals"],
    "six pack": ["Abdominals"],
    "ab": ["Abdominals"],
    "abs": ["Abdominals"],
    "abdominal": ["Abdominals"],
    "abdominals": ["Abdominals"],
    "core": ["Abdominals", "Lower Back"],
    "stomach": ["Abdominals"],
    "belly": ["Abdominals"],
    "oblique": ["Abdominals"],
    "obliques": ["Abdominals"],

    # Upper Body General
    "upper body": ["Chest", "Shoulders", "Biceps", "Triceps", "Forearms", "Lats", "Middle Back", "Traps"]
}

class SmartSportRecommender:
    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.lemmatizer = WordNetLemmatizer()
        self.base_stop_words = set(stopwords.words('english'))
        self.stop_words = self.base_stop_words | CONVERSATIONAL_STOPWORDS
        self.last_translation = {}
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
        """Preprocesses query text through normalization, regex cleaning, and lemmatization."""
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        tokens = text.split()
        cleaned = [self.lemmatizer.lemmatize(word) for word in tokens if word not in self.stop_words]
        return " ".join(cleaned)

    def detect_body_parts_from_text(self, text: str) -> list[str]:
        """
        Detects anatomical body part targets from free-text using synonym taxonomy.
        Consumes longer phrases first to prevent sub-string conflicts.
        """
        if not text:
            return []
            
        working_text = text.lower()
        detected = set()
        
        # Sort keys by length descending to match composite phrases first
        for key in sorted(BODY_PART_SYNONYMS.keys(), key=lambda x: -len(x)):
            pattern = r'\b' + re.escape(key) + r'\b'
            if re.search(pattern, working_text):
                for part in BODY_PART_SYNONYMS[key]:
                    detected.add(part)
                # Mask out matched phrase so smaller substrings don't create false positives
                working_text = re.sub(pattern, ' ', working_text)
                
        return list(detected)

    def resolve_body_parts(self, target_input: str) -> list[str]:
        """Maps user selection (e.g. 'Lower Body / Legs', 'Arms & Hands') to dataset body parts."""
        if not target_input or target_input.startswith("Any"):
            return []
            
        target_lower = target_input.lower()
        
        # High-level regional groupings
        if "lower body" in target_lower or "legs" in target_lower:
            return BODY_HIERARCHY["Lower Body"]
        elif "upper body" in target_lower:
            return BODY_HIERARCHY["Upper Body"]
        elif "arms" in target_lower or "hands" in target_lower:
            return ["Biceps", "Triceps", "Forearms"]
        elif "lower back" in target_lower:
            return ["Lower Back"]
        elif "middle back" in target_lower:
            return ["Middle Back"]
        elif "back" in target_lower:
            return ["Lats", "Middle Back", "Lower Back"]
        elif "core" in target_lower or "abdominals" in target_lower or "abs" in target_lower:
            return BODY_HIERARCHY["Core"]
        elif "shoulders" in target_lower:
            return ["Shoulders", "Traps"]
        elif "chest" in target_lower:
            return ["Chest"]
            
        # Check direct dataset match
        for part in self.df['BodyPart'].dropna().unique():
            if part.lower() == target_lower or part.lower() in target_lower:
                return [part]
                
        return []

    def recommend(
        self,
        fitness_goal: str = "Any",
        equipment: str = "Any",
        difficulty_level: str = "Any",
        target_body_part: str = "Any",
        free_text: str = "",
        filter_mode: str = "Smart Hybrid",
        top_n: int = 10
    ):
        """
        Generates exercise recommendations by fusing structured selections,
        an anatomical body dictionary, Malay-to-English translation, and free-text intent.
        """
        results_df = self.df.copy()

        # 0. Malay to English Translation Pipeline
        translated_free_text, was_translated, trans_source = translate_query(free_text)
        self.last_translation = {
            "original": free_text,
            "translated": translated_free_text,
            "was_translated": was_translated,
            "source": trans_source
        }

        # 1. Resolve body parts from structured dropdown and translated free-text
        selected_body_parts = self.resolve_body_parts(target_body_part)
        detected_free_text_body_parts = self.detect_body_parts_from_text(translated_free_text)

        # Active target body parts (selection takes precedence, otherwise free-text detected)
        if selected_body_parts:
            target_body_parts = selected_body_parts
        elif detected_free_text_body_parts:
            target_body_parts = detected_free_text_body_parts
        else:
            target_body_parts = []

        # 2. Extract active structured constraints
        active_filters = {}
        structured_tokens = []

        if fitness_goal and fitness_goal not in ["Any", "All", ""]:
            active_filters['Type'] = fitness_goal
            structured_tokens.extend([fitness_goal, fitness_goal])

        if equipment and equipment not in ["Any", "All", ""]:
            active_filters['Equipment'] = equipment
            structured_tokens.extend([equipment, equipment])

        if difficulty_level and difficulty_level not in ["Any", "All", ""]:
            active_filters['Level'] = difficulty_level
            structured_tokens.append(difficulty_level)

        if target_body_parts:
            # Query expansion: add target body parts into TF-IDF query space
            for bp in target_body_parts:
                structured_tokens.append(bp.lower())

        cleaned_free_text = self._clean_text(translated_free_text)
        cleaned_structured = self._clean_text(" ".join(structured_tokens))

        if cleaned_structured and cleaned_free_text:
            combined_query = f"{cleaned_structured} {cleaned_free_text}"
        elif cleaned_free_text:
            combined_query = cleaned_free_text
        elif cleaned_structured:
            combined_query = cleaned_structured
        else:
            combined_query = ""

        # Handle empty query case
        if not combined_query and not target_body_parts:
            results_df['similarity_score'] = 0.0
            results_df['match_percentage'] = 0
            results_df['matched_criteria_count'] = 0
            results_df.attrs['translation'] = self.last_translation
            return results_df.head(top_n)[['Title', 'Type', 'BodyPart', 'Equipment', 'Level', 'Desc', 'match_percentage', 'similarity_score', 'matched_criteria_count']]

        # 3. TF-IDF Semantic Content Similarity
        query_vector = self.vectorizer.transform([combined_query])
        text_sim = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        # 4. Body Part Alignment Score
        if target_body_parts:
            body_part_match = results_df['BodyPart'].isin(target_body_parts).astype(float).to_numpy()
        else:
            body_part_match = np.ones(len(results_df)) * 0.5  # Neutral if no body part specified

        # 5. Other Categorical Matches (Type, Equipment, Level)
        cat_matches = pd.Series(0, index=results_df.index)
        total_criteria = len(active_filters) + (1 if target_body_parts else 0)

        for col, val in active_filters.items():
            is_match = (results_df[col].str.lower() == val.lower())
            cat_matches += is_match.astype(int)

        if target_body_parts:
            cat_matches += results_df['BodyPart'].isin(target_body_parts).astype(int)

        cat_ratio = (cat_matches / max(total_criteria, 1)).to_numpy()

        # 6. Scoring and Fusion
        if filter_mode == "Strict Filter":
            strict_mask = pd.Series(True, index=results_df.index)
            for col, val in active_filters.items():
                strict_mask = strict_mask & (results_df[col].str.lower() == val.lower())
            if target_body_parts:
                strict_mask = strict_mask & (results_df['BodyPart'].isin(target_body_parts))
            
            if strict_mask.sum() > 0:
                results_df = results_df[strict_mask].copy()
                text_sim = text_sim[strict_mask.to_numpy()]
                cat_matches = cat_matches[strict_mask]
                final_score = text_sim
            else:
                # Fallback to smart hybrid if strict returns no match
                final_score = 0.40 * cat_ratio + 0.35 * text_sim + 0.25 * body_part_match
        else:
            # Smart Hybrid Fusion
            if target_body_parts and (active_filters or cleaned_free_text):
                # Strong body part alignment: Ensures exercises for conflicting regions cannot rank top
                final_score = 0.35 * cat_ratio + 0.35 * text_sim + 0.30 * body_part_match
            elif target_body_parts:
                # Only body part specified
                final_score = 0.40 * text_sim + 0.60 * body_part_match
            elif active_filters and cleaned_free_text:
                final_score = 0.45 * cat_ratio + 0.55 * text_sim
            elif active_filters:
                final_score = 0.40 * cat_ratio + 0.60 * text_sim
            else:
                final_score = text_sim

        results_df['similarity_score'] = final_score
        results_df['matched_criteria_count'] = cat_matches

        # Calculate calibrated match percentage
        if not active_filters and not target_body_parts and cleaned_free_text:
            max_sim = text_sim.max()
            if max_sim > 0:
                calibrated = np.clip(text_sim / max(max_sim, 0.5), 0.0, 1.0)
                results_df['match_percentage'] = (calibrated * 100).round().astype(int)
            else:
                results_df['match_percentage'] = 0
        else:
            results_df['match_percentage'] = (np.clip(final_score, 0.0, 1.0) * 100).round().astype(int)

        results_df.attrs['translation'] = self.last_translation
        ranked_df = results_df.sort_values(by=['similarity_score', 'matched_criteria_count'], ascending=[False, False]).head(top_n)
        return ranked_df[['Title', 'Type', 'BodyPart', 'Equipment', 'Level', 'Desc', 'match_percentage', 'similarity_score', 'matched_criteria_count']]
