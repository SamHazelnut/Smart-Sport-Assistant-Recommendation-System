# src/recommender.py
"""Content-Based Filtering engine using Feature Fusion (TF-IDF + One-Hot) and Rule-Based Safety."""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics.pairwise import cosine_similarity

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_cleaning import clean_text, get_text_processors, resolve_project_path
from translator import translate_query

# Conversational filler words excluded from TF-IDF user query vectors
CONVERSATIONAL_STOPWORDS: set[str] = {
    "want", "need", "like", "give", "show", "do", "doing", "would", "get", "got",
    "good", "best", "workout", "workouts", "exercise", "exercises", "please",
    "routine", "day", "target", "focus", "feel", "looking", "look", "try",
}

# Anatomical hierarchy and natural-language synonym dictionary
BODY_HIERARCHY: dict[str, list[str]] = {
    "Lower Body": ["Quadriceps", "Hamstrings", "Calves", "Glutes", "Abductors", "Adductors"],
    "Upper Body": ["Chest", "Shoulders", "Biceps", "Triceps", "Forearms", "Lats", "Middle Back", "Traps"],
    "Core": ["Abdominals", "Lower Back"],
}

BODY_PART_SYNONYMS: dict[str, list[str]] = {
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
    "upper body": ["Chest", "Shoulders", "Biceps", "Triceps", "Forearms", "Lats", "Middle Back", "Traps"],
}

# Rule-Based Safety Constants
HIGH_BODY_WEIGHT_KG: float = 85.0
TRUE_POSITIVE_THRESHOLD: float = 0.50

JOINT_FRIENDLY_EQUIPMENT: frozenset[str] = frozenset(
    {"Machine", "Cable", "Body Only", "Bands", "Exercise Ball", "Foam Roll"}
)
HIGH_KNEE_IMPACT_KEYWORDS: tuple[str, ...] = (
    "squat", "lunge", "jump", "plyo", "burpee", "step-up", "high knee", "sprint", "hop",
)
HIGH_SPINE_LOAD_KEYWORDS: tuple[str, ...] = ("deadlift", "good morning", "squat", "bent-over", "bent over")
OVERHEAD_SHOULDER_KEYWORDS: tuple[str, ...] = ("press", "snatch", "jerk", "dip", "upright row")

INJURY_CUE_PATTERNS: dict[str, tuple[str, ...]] = {
    "knee_pain": (
        r"\bknee pain\b",
        r"\bsore knee\b",
        r"\bbad knee\b",
        r"\bknee injury\b",
        r"\bhurt knee\b",
        r"\bknee friendly\b",
        r"\bweak knee\b",
        r"\bprotect knee\b",
    ),
    "lower_back_pain": (
        r"\blower back pain\b",
        r"\bback pain\b",
        r"\bbad back\b",
        r"\bsore back\b",
        r"\bback injury\b",
        r"\blumbar pain\b",
        r"\bback relief\b",
    ),
    "shoulder_pain": (
        r"\bshoulder pain\b",
        r"\bsore shoulder\b",
        r"\bbad shoulder\b",
        r"\bshoulder injury\b",
        r"\brotator cuff\b",
    ),
}

OUTPUT_COLUMNS: list[str] = [
    "Title",
    "Type",
    "BodyPart",
    "Equipment",
    "Level",
    "Desc",
    "match_percentage",
    "cosine_similarity",
    "rule_adjustment",
    "adjusted_score",
    "safety_badge",
    "safety_explanation",
]


class SmartSportRecommender:
    """Fused TF-IDF + One-Hot Content-Based Recommender with Rule-Based Safety Layer."""

    def __init__(self, model_dir: str = "models") -> None:
        self.model_dir: str = resolve_project_path(model_dir)
        self.lemmatizer, self.stop_words = get_text_processors(
            extra_stopwords=CONVERSATIONAL_STOPWORDS
        )
        self.last_translation: dict[str, Any] = {}
        self.last_query_info: dict[str, Any] = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Loads pre-trained TF-IDF vectorizer, OneHotEncoder, Item Profile Matrix, and dataframe."""
        vec_path = os.path.join(self.model_dir, "tfidf_vectorizer.pkl")
        ohe_path = os.path.join(self.model_dir, "ohe_encoder.pkl")
        matrix_path = os.path.join(self.model_dir, "item_profile_matrix.pkl")
        df_path = os.path.join(self.model_dir, "preprocessed_df.pkl")

        if not (
            os.path.exists(vec_path)
            and os.path.exists(ohe_path)
            and os.path.exists(matrix_path)
            and os.path.exists(df_path)
        ):
            raise FileNotFoundError(
                f"Model artifacts not found in '{self.model_dir}'. Run 'python src/train.py' first."
            )

        self.tfidf_vectorizer = joblib.load(vec_path)
        self.ohe_encoder = joblib.load(ohe_path)
        self.item_profile_matrix = joblib.load(matrix_path)
        self.df = joblib.load(df_path)
        self._ohe_feature_names: list[str] = list(
            self.ohe_encoder.get_feature_names_out()
        )
        self._ohe_index_map: dict[str, int] = {
            name: idx for idx, name in enumerate(self._ohe_feature_names)
        }

    def _clean_text(self, text: str) -> str:
        """Preprocesses user query text using the unified cleaning pipeline."""
        return clean_text(text, lemmatizer=self.lemmatizer, stop_words=self.stop_words)

    def detect_body_parts_from_text(self, text: str) -> list[str]:
        """Detects anatomical body part targets from free text using the synonym taxonomy."""
        if not text:
            return []

        working_text = text.lower()
        detected: list[str] = []
        seen: set[str] = set()

        for key in sorted(BODY_PART_SYNONYMS.keys(), key=lambda x: -len(x)):
            pattern = r"\b" + re.escape(key) + r"\b"
            if re.search(pattern, working_text):
                for part in BODY_PART_SYNONYMS[key]:
                    if part not in seen:
                        seen.add(part)
                        detected.append(part)
                working_text = re.sub(pattern, " ", working_text)

        return detected

    def detect_injury_cues(self, text: str) -> list[str]:
        """Extracts pain or injury safety cues (knee, lower back, shoulder) from text."""
        if not text:
            return []

        text_lower = text.lower()
        cues: list[str] = []
        for cue_name, patterns in INJURY_CUE_PATTERNS.items():
            if any(re.search(pattern, text_lower) for pattern in patterns):
                cues.append(cue_name)
        return cues

    def resolve_body_parts(self, target_input: str) -> list[str]:
        """Maps structured UI selection (regional group or exact muscle) to dataset BodyPart values."""
        if not target_input or target_input.startswith("Any") or target_input.startswith("---"):
            return []

        target_clean = target_input.strip()
        target_lower = target_clean.lower()

        # Check exact dataset BodyPart match first so specific selections stay exact
        for part in self.df["BodyPart"].dropna().unique():
            if part.lower() == target_lower:
                return [part]

        # Regional group mappings
        if "lower body" in target_lower or "legs" in target_lower:
            return list(BODY_HIERARCHY["Lower Body"])
        if "upper body" in target_lower:
            return list(BODY_HIERARCHY["Upper Body"])
        if "arms" in target_lower or "hands" in target_lower:
            return ["Biceps", "Triceps", "Forearms"]
        if "lower back" in target_lower:
            return ["Lower Back"]
        if "middle back" in target_lower:
            return ["Middle Back"]
        if "back" in target_lower:
            return ["Lats", "Middle Back", "Lower Back"]
        if "core" in target_lower or "abdominals" in target_lower or "abs" in target_lower:
            return list(BODY_HIERARCHY["Core"])
        if "shoulders" in target_lower:
            return ["Shoulders", "Traps"]
        if "chest" in target_lower:
            return ["Chest"]

        return []

    def _build_user_cat_vector(
        self,
        fitness_goal: str,
        target_body_parts: list[str],
        equipment: str,
        difficulty_level: str,
    ) -> csr_matrix:
        """Builds the One-Hot categorical vector for the User Profile Vector."""
        cat_df = pd.DataFrame(
            [
                {
                    "Type": fitness_goal if fitness_goal != "Any" else "",
                    "BodyPart": "",
                    "Equipment": equipment if equipment != "Any" else "",
                    "Level": difficulty_level if difficulty_level != "Any" else "",
                }
            ]
        )

        base_vec = self.ohe_encoder.transform(cat_df).toarray()

        if target_body_parts:
            weight_per_part = 1.0 / len(target_body_parts)
            for bp in target_body_parts:
                feature_idx = self._ohe_index_map.get(f"BodyPart_{bp}")
                if feature_idx is not None:
                    base_vec[0, feature_idx] = weight_per_part

        return csr_matrix(base_vec)

    def _apply_safety_rules(
        self,
        row: pd.Series,
        raw_score: float,
        gender: str,
        body_weight: float,
        target_body_parts: list[str],
        injury_cues: list[str],
    ) -> tuple[float, list[str], list[str]]:
        """
        Applies bounded post-similarity Rule-Based Safety & Physiological adjustments.

        Returns:
            (bounded_score, badges, explanation_reasons)
        """
        score = float(raw_score)
        badges: list[str] = []
        reasons: list[str] = []

        title_lower = str(row["Title"]).lower()
        ex_type = str(row["Type"])
        body_part = str(row["BodyPart"])
        equipment = str(row["Equipment"])
        level = str(row["Level"])

        # 1. Body Weight & Joint-Impact Safety Rules
        if body_weight >= HIGH_BODY_WEIGHT_KG:
            is_high_impact = ex_type == "Plyometrics" or any(
                kw in title_lower for kw in ("jump", "burpee", "plyo")
            )
            if is_high_impact:
                score *= 0.75
                badges.append("⚠️ Joint Caution (High Body Weight)")
                reasons.append(f"Body weight ≥ {HIGH_BODY_WEIGHT_KG:.0f}kg: -25% penalty on high-impact movement")
            elif equipment in JOINT_FRIENDLY_EQUIPMENT:
                score += 0.03
                badges.append("🛡️ Joint-Friendly")
                reasons.append(f"Body weight ≥ {HIGH_BODY_WEIGHT_KG:.0f}kg: +0.03 boost for controlled equipment ({equipment})")

        # 2. Gender Physiological & Ergonomic Alignment Rules
        if gender == "Female":
            if ex_type == "Strongman" and level in ("Intermediate", "Expert"):
                score *= 0.80
                badges.append("⚠️ Heavy Load Caution")
                reasons.append("Female profile: -20% safety scaling on heavy Strongman lifts")
            elif body_part in ("Glutes", "Hamstrings", "Abdominals"):
                score += 0.03
                badges.append("✨ Core & Stability Boost")
                reasons.append(f"Female profile: +0.03 alignment boost for {body_part}")
        elif gender == "Male":
            if body_part in ("Chest", "Shoulders", "Lats", "Biceps", "Triceps") and ex_type == "Strength":
                score += 0.03
                badges.append("💪 Upper Body Compound Boost")
                reasons.append(f"Male profile: +0.03 alignment boost for {body_part} Strength")

        # 3. Pain / Injury Keyword Rules
        if "knee_pain" in injury_cues:
            if ex_type == "Plyometrics" or any(kw in title_lower for kw in HIGH_KNEE_IMPACT_KEYWORDS):
                score *= 0.70
                badges.append("⚠️ Knee-Impact Caution")
                reasons.append("Knee cue detected: -30% penalty on knee-loading movement")
            elif ex_type == "Stretching" or equipment in ("Foam Roll", "Bands"):
                score += 0.08
                badges.append("🩹 Knee-Safe Option")
                reasons.append("Knee cue detected: +0.08 boost for low-impact/mobility work")

        if "lower_back_pain" in injury_cues:
            if equipment == "Barbell" and any(kw in title_lower for kw in HIGH_SPINE_LOAD_KEYWORDS):
                score *= 0.70
                badges.append("⚠️ Spine-Load Caution")
                reasons.append("Back pain cue detected: -30% penalty on heavy barbell spine load")
            elif (
                ex_type == "Stretching"
                or (
                    equipment in ("Body Only", "Foam Roll", "Exercise Ball")
                    and body_part in ("Lower Back", "Abdominals", "Glutes", "Hamstrings")
                )
            ):
                score += 0.05
                badges.append("🩹 Back-Friendly / Mobility")
                reasons.append("Back pain cue detected: +0.05 boost for gentle mobility/core support")

        if "shoulder_pain" in injury_cues:
            if body_part in ("Shoulders", "Chest") and any(
                kw in title_lower for kw in OVERHEAD_SHOULDER_KEYWORDS
            ):
                score *= 0.75
                badges.append("⚠️ Overhead Shoulder Caution")
                reasons.append("Shoulder cue detected: -25% penalty on pressing/overhead stress")
            elif ex_type == "Stretching" or equipment in ("Bands", "Foam Roll"):
                score += 0.04
                badges.append("🩹 Shoulder-Safe Option")
                reasons.append("Shoulder cue detected: +0.04 boost for low-stress mobility/band work")

        # 4. Anatomical Target Reinforcement
        if target_body_parts and body_part in target_body_parts:
            score += 0.04
            reasons.append(f"Anatomical match (+0.04 for {body_part})")

        bounded_score = float(np.clip(score, 0.0, 1.0))
        return bounded_score, badges, reasons

    def recommend(
        self,
        fitness_goal: str = "Any",
        equipment: str = "Any",
        difficulty_level: str = "Any",
        target_body_part: str = "Any",
        free_text: str = "",
        gender: str = "Any",
        body_weight: float = 70.0,
        filter_mode: str = "Smart Hybrid",
        top_n: int = 10,
        allow_online_translation: bool = True,
    ) -> pd.DataFrame:
        """
        Generates Top-N exercise recommendations using:
        1. Bilingual Malay-to-English query translation
        2. Feature Fusion (TF-IDF + One-Hot Encoding)
        3. Cosine Similarity ranking
        4. Bounded Rule-Based Safety Layer (body weight, gender, injury cues)
        """
        if top_n < 1:
            raise ValueError("top_n must be at least 1.")
        if body_weight <= 0:
            raise ValueError("body_weight must be positive.")

        results_df = self.df.copy()

        # Step 0: Malay-to-English translation
        translated_free_text, was_translated, trans_source = translate_query(
            free_text, allow_online=allow_online_translation
        )
        self.last_translation = {
            "original": free_text,
            "translated": translated_free_text,
            "was_translated": was_translated,
            "source": trans_source,
        }

        # Step 1: Resolve body parts and injury safety cues
        selected_body_parts = self.resolve_body_parts(target_body_part)
        detected_free_text_body_parts = self.detect_body_parts_from_text(translated_free_text)
        target_body_parts = (
            selected_body_parts if selected_body_parts else detected_free_text_body_parts
        )
        injury_cues = self.detect_injury_cues(translated_free_text)

        # Build TF-IDF query string
        query_tokens: list[str] = []
        if fitness_goal != "Any":
            query_tokens.append(fitness_goal)
        if equipment != "Any":
            query_tokens.append(equipment)
        if difficulty_level != "Any":
            query_tokens.append(difficulty_level)
        if target_body_parts:
            query_tokens.extend(bp.lower() for bp in target_body_parts)
        if translated_free_text:
            query_tokens.append(translated_free_text)

        combined_text_query = " ".join(query_tokens).strip()
        cleaned_text = self._clean_text(combined_text_query)

        # Handle completely empty preference input
        if not combined_text_query and not target_body_parts:
            empty_df = results_df.head(0).copy()
            for col in ("match_percentage", "cosine_similarity", "rule_adjustment", "adjusted_score", "safety_badge", "safety_explanation"):
                empty_df[col] = pd.Series(dtype="object")
            self.last_query_info = {
                "empty_input": True,
                "strict_filter_applied": False,
                "strict_no_matches": False,
                "target_body_parts": [],
                "injury_cues": [],
            }
            empty_df.attrs["translation"] = self.last_translation
            empty_df.attrs["query_info"] = self.last_query_info
            return empty_df[OUTPUT_COLUMNS]

        # Step 2: Feature Fusion (User Profile Vector)
        user_text_vec = self.tfidf_vectorizer.transform([cleaned_text])
        user_cat_vec = self._build_user_cat_vector(
            fitness_goal=fitness_goal,
            target_body_parts=target_body_parts,
            equipment=equipment,
            difficulty_level=difficulty_level,
        )
        user_profile_vec = hstack([user_text_vec, user_cat_vec]).tocsr()

        # Step 3: Cosine Similarity Calculation
        raw_cosine_sim = cosine_similarity(
            user_profile_vec, self.item_profile_matrix
        ).flatten()
        results_df["cosine_similarity"] = raw_cosine_sim

        # Step 4: Optional Strict Filter
        strict_no_matches = False
        strict_applied = filter_mode == "Strict Filter"
        if strict_applied:
            strict_mask = pd.Series(True, index=results_df.index)
            if fitness_goal != "Any":
                strict_mask &= results_df["Type"].str.lower() == fitness_goal.lower()
            if equipment != "Any":
                strict_mask &= results_df["Equipment"].str.lower() == equipment.lower()
            if difficulty_level != "Any":
                strict_mask &= results_df["Level"].str.lower() == difficulty_level.lower()
            if target_body_parts:
                strict_mask &= results_df["BodyPart"].isin(target_body_parts)

            results_df = results_df[strict_mask].copy()
            if results_df.empty:
                strict_no_matches = True
                for col in ("match_percentage", "rule_adjustment", "adjusted_score", "safety_badge", "safety_explanation"):
                    results_df[col] = pd.Series(dtype="object")
                self.last_query_info = {
                    "empty_input": False,
                    "strict_filter_applied": True,
                    "strict_no_matches": True,
                    "target_body_parts": target_body_parts,
                    "injury_cues": injury_cues,
                }
                results_df.attrs["translation"] = self.last_translation
                results_df.attrs["query_info"] = self.last_query_info
                return results_df[OUTPUT_COLUMNS]

        # Step 5: Rule-Based Safety & Physiological Scoring Layer
        adjusted_scores: list[float] = []
        rule_adjustments: list[float] = []
        safety_badges: list[str] = []
        safety_explanations: list[str] = []

        for _, row in results_df.iterrows():
            raw_score = float(row["cosine_similarity"])
            bounded_score, badges, reasons = self._apply_safety_rules(
                row=row,
                raw_score=raw_score,
                gender=gender,
                body_weight=float(body_weight),
                target_body_parts=target_body_parts,
                injury_cues=injury_cues,
            )
            adjusted_scores.append(bounded_score)
            rule_adjustments.append(round(bounded_score - raw_score, 4))
            safety_badges.append("; ".join(badges))
            safety_explanations.append("; ".join(reasons) if reasons else "No rule adjustment")

        results_df["adjusted_score"] = adjusted_scores
        results_df["rule_adjustment"] = rule_adjustments
        results_df["safety_badge"] = safety_badges
        results_df["safety_explanation"] = safety_explanations
        results_df["match_percentage"] = (
            np.clip(results_df["adjusted_score"], 0.0, 1.0) * 100
        ).round().astype(int)

        self.last_query_info = {
            "empty_input": False,
            "strict_filter_applied": strict_applied,
            "strict_no_matches": strict_no_matches,
            "target_body_parts": target_body_parts,
            "injury_cues": injury_cues,
            "true_positive_threshold": TRUE_POSITIVE_THRESHOLD,
        }
        results_df.attrs["translation"] = self.last_translation
        results_df.attrs["query_info"] = self.last_query_info

        ranked_df = results_df.sort_values(
            by=["adjusted_score", "cosine_similarity"], ascending=[False, False]
        ).head(top_n)
        return ranked_df[OUTPUT_COLUMNS]
