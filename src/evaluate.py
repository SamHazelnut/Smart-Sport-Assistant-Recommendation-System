# src/evaluate.py
"""Reproducible evaluation suite for Chapter 4 verification of Smart Sport Assistant."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_cleaning import get_project_root
from recommender import TRUE_POSITIVE_THRESHOLD, SmartSportRecommender


def build_benchmark_profiles() -> list[dict[str, Any]]:
    """Defines 10 representative user profiles aligned with Section 3.2.4.1 evaluation."""
    return [
        {
            "profile_id": "P1",
            "label": "Beginner Male | Chest + Dumbbell + Incline Press",
            "params": {
                "fitness_goal": "Strength",
                "equipment": "Dumbbell",
                "difficulty_level": "Beginner",
                "target_body_part": "Chest",
                "free_text": "upper chest incline press",
                "gender": "Male",
                "body_weight": 72.0,
            },
            "expected_body_parts": {"Chest"},
        },
        {
            "profile_id": "P2",
            "label": "Intermediate Female | Lower Body + Body Only",
            "params": {
                "fitness_goal": "Strength",
                "equipment": "Body Only",
                "difficulty_level": "Intermediate",
                "target_body_part": "🦵 Lower Body / Legs (All Legs, Quads, Hamstrings, Glutes, Calves)",
                "free_text": "glute and hamstring toning",
                "gender": "Female",
                "body_weight": 58.0,
            },
            "expected_body_parts": {"Quadriceps", "Hamstrings", "Calves", "Glutes", "Abductors", "Adductors"},
        },
        {
            "profile_id": "P3",
            "label": "Heavy Male (96kg) | Plyometrics Joint Safety",
            "params": {
                "fitness_goal": "Plyometrics",
                "equipment": "Any",
                "difficulty_level": "Any",
                "target_body_part": "Any",
                "free_text": "explosive jumping workout",
                "gender": "Male",
                "body_weight": 96.0,
            },
            "expected_body_parts": None,
        },
        {
            "profile_id": "P4",
            "label": "Malay Query | Lower Back Pain Stretching",
            "params": {
                "fitness_goal": "Stretching",
                "equipment": "Any",
                "difficulty_level": "Beginner",
                "target_body_part": "Lower Back",
                "free_text": "regangan untuk sakit pinggang",
                "gender": "Any",
                "body_weight": 68.0,
            },
            "expected_body_parts": {"Lower Back"},
        },
        {
            "profile_id": "P5",
            "label": "Malay Free-Text Only | Legs ('saya nak buat senaman kaki')",
            "params": {
                "fitness_goal": "Any",
                "equipment": "Any",
                "difficulty_level": "Any",
                "target_body_part": "Any",
                "free_text": "saya nak buat senaman kaki",
                "gender": "Male",
                "body_weight": 75.0,
            },
            "expected_body_parts": {"Quadriceps", "Hamstrings", "Calves", "Glutes", "Abductors", "Adductors"},
        },
        {
            "profile_id": "P6",
            "label": "Malay Free-Text | Arms & Hands with Dumbbell",
            "params": {
                "fitness_goal": "Any",
                "equipment": "Dumbbell",
                "difficulty_level": "Any",
                "target_body_part": "Any",
                "free_text": "senaman lengan dan tangan guna dumbbell",
                "gender": "Female",
                "body_weight": 62.0,
            },
            "expected_body_parts": {"Biceps", "Triceps", "Forearms"},
        },
        {
            "profile_id": "P7",
            "label": "Bilingual Mixed (88kg) | Knee Pain Safety",
            "params": {
                "fitness_goal": "Any",
                "equipment": "Any",
                "difficulty_level": "Beginner",
                "target_body_part": "Any",
                "free_text": "sakit lutut lower body stretching",
                "gender": "Any",
                "body_weight": 88.0,
            },
            "expected_body_parts": {"Quadriceps", "Hamstrings", "Calves", "Glutes", "Abductors", "Adductors"},
        },
        {
            "profile_id": "P8",
            "label": "Intermediate Male | Upper Body + Barbell",
            "params": {
                "fitness_goal": "Strength",
                "equipment": "Barbell",
                "difficulty_level": "Intermediate",
                "target_body_part": "💪 Upper Body (All Upper Body, Chest, Back, Arms, Shoulders)",
                "free_text": "compound chest and back press row",
                "gender": "Male",
                "body_weight": 78.0,
            },
            "expected_body_parts": {"Chest", "Shoulders", "Biceps", "Triceps", "Forearms", "Lats", "Middle Back", "Traps"},
        },
        {
            "profile_id": "P9",
            "label": "Beginner Cardio | Body Only Jump Rope / Conditioning",
            "params": {
                "fitness_goal": "Cardio",
                "equipment": "Body Only",
                "difficulty_level": "Beginner",
                "target_body_part": "Any",
                "free_text": "cardio fat burn conditioning",
                "gender": "Any",
                "body_weight": 65.0,
            },
            "expected_body_parts": None,
        },
        {
            "profile_id": "P10",
            "label": "Shoulder Pain Cue | Shoulders + Bands",
            "params": {
                "fitness_goal": "Strength",
                "equipment": "Bands",
                "difficulty_level": "Intermediate",
                "target_body_part": "Shoulders",
                "free_text": "shoulder pain safe mobility",
                "gender": "Female",
                "body_weight": 64.0,
            },
            "expected_body_parts": {"Shoulders"},
        },
    ]


def verify_safety_rules(rec: SmartSportRecommender) -> dict[str, Any]:
    """Verifies that body weight, gender, and injury rules trigger expected score adjustments."""
    checks: dict[str, Any] = {}

    # 1. Body Weight Joint Safety Rule: 70kg vs 95kg on Plyometrics
    normal_plyo = rec.recommend(
        fitness_goal="Plyometrics",
        free_text="jumping drills",
        body_weight=70.0,
        top_n=5,
        allow_online_translation=False,
    )
    heavy_plyo = rec.recommend(
        fitness_goal="Plyometrics",
        free_text="jumping drills",
        body_weight=95.0,
        top_n=5,
        allow_online_translation=False,
    )
    heavy_top_adj = float(heavy_plyo.iloc[0]["rule_adjustment"])
    heavy_badges = str(heavy_plyo.iloc[0]["safety_badge"])
    checks["high_weight_plyo_penalty"] = {
        "passed": heavy_top_adj < 0 and "Joint Caution" in heavy_badges,
        "normal_weight_top_score": round(float(normal_plyo.iloc[0]["adjusted_score"]), 4),
        "heavy_weight_top_score": round(float(heavy_plyo.iloc[0]["adjusted_score"]), 4),
        "heavy_weight_rule_delta": heavy_top_adj,
        "badge": heavy_badges,
    }

    # 2. Gender Alignment Rule: Female Glutes vs Male Chest Strength
    female_glutes = rec.recommend(
        target_body_part="Glutes",
        gender="Female",
        body_weight=60.0,
        top_n=3,
        allow_online_translation=False,
    )
    male_chest = rec.recommend(
        fitness_goal="Strength",
        target_body_part="Chest",
        gender="Male",
        body_weight=75.0,
        top_n=3,
        allow_online_translation=False,
    )
    checks["gender_alignment_rules"] = {
        "passed": (
            "Core & Stability Boost" in str(female_glutes.iloc[0]["safety_badge"])
            and "Upper Body Compound Boost" in str(male_chest.iloc[0]["safety_badge"])
        ),
        "female_top": str(female_glutes.iloc[0]["Title"]),
        "female_badge": str(female_glutes.iloc[0]["safety_badge"]),
        "male_top": str(male_chest.iloc[0]["Title"]),
        "male_badge": str(male_chest.iloc[0]["safety_badge"]),
    }

    # 3. Injury Cue Rule: Knee pain & Lower back pain
    knee_res = rec.recommend(
        free_text="sakit lutut stretching",
        top_n=5,
        allow_online_translation=False,
    )
    back_res = rec.recommend(
        free_text="regangan untuk sakit pinggang",
        top_n=5,
        allow_online_translation=False,
    )
    checks["injury_cue_rules"] = {
        "passed": (
            "Knee-Safe Option" in str(knee_res.iloc[0]["safety_badge"])
            and "Back-Friendly" in str(back_res.iloc[0]["safety_badge"])
        ),
        "knee_top": str(knee_res.iloc[0]["Title"]),
        "knee_badge": str(knee_res.iloc[0]["safety_badge"]),
        "back_top": str(back_res.iloc[0]["Title"]),
        "back_badge": str(back_res.iloc[0]["safety_badge"]),
    }

    # 4. Strict Filter Verification (valid subset + empty impossible combo)
    strict_valid = rec.recommend(
        fitness_goal="Strength",
        equipment="Barbell",
        target_body_part="Chest",
        filter_mode="Strict Filter",
        top_n=5,
        allow_online_translation=False,
    )
    strict_empty = rec.recommend(
        fitness_goal="Stretching",
        equipment="Barbell",
        target_body_part="Calves",
        filter_mode="Strict Filter",
        top_n=5,
        allow_online_translation=False,
    )
    checks["strict_filter_behavior"] = {
        "passed": (
            not strict_valid.empty
            and all(strict_valid["BodyPart"] == "Chest")
            and all(strict_valid["Equipment"] == "Barbell")
            and strict_empty.empty
            and rec.last_query_info.get("strict_no_matches", False)
        ),
        "strict_valid_count": len(strict_valid),
        "strict_empty_count": len(strict_empty),
    }

    return checks


def run_evaluation(save_report: bool = True) -> dict[str, Any]:
    """Runs complete artifact, profile benchmark, and safety rule evaluation."""
    rec = SmartSportRecommender(model_dir="models")

    # 1. Dataset & Artifact Summary
    artifact_summary = {
        "dataset_rows": int(len(rec.df)),
        "tfidf_vocab_size": int(len(rec.tfidf_vectorizer.vocabulary_)),
        "ohe_feature_count": int(len(rec.ohe_encoder.get_feature_names_out())),
        "fused_matrix_shape": list(rec.item_profile_matrix.shape),
        "true_positive_cosine_threshold": TRUE_POSITIVE_THRESHOLD,
    }

    # 2. Run 10-Profile Benchmark (Top-10 each = 100 recommendations)
    profiles = build_benchmark_profiles()
    profile_results: list[dict[str, Any]] = []
    total_recs = 0
    total_cos_tp = 0
    total_bodypart_aligned = 0
    total_bodypart_checked = 0
    all_cos_scores: list[float] = []
    all_adj_scores: list[float] = []

    for profile in profiles:
        recs = rec.recommend(
            **profile["params"],
            filter_mode="Smart Hybrid",
            top_n=10,
            allow_online_translation=False,
        )
        cos_scores = [float(x) for x in recs["cosine_similarity"]]
        adj_scores = [float(x) for x in recs["adjusted_score"]]
        tp_count = sum(1 for s in cos_scores if s >= TRUE_POSITIVE_THRESHOLD)

        expected_bp = profile["expected_body_parts"]
        bp_hits = None
        if expected_bp is not None:
            bp_hits = sum(1 for bp in recs["BodyPart"] if bp in expected_bp)
            total_bodypart_aligned += bp_hits
            total_bodypart_checked += len(recs)

        total_recs += len(recs)
        total_cos_tp += tp_count
        all_cos_scores.extend(cos_scores)
        all_adj_scores.extend(adj_scores)

        profile_results.append(
            {
                "profile_id": profile["profile_id"],
                "label": profile["label"],
                "was_translated": bool(rec.last_translation.get("was_translated", False)),
                "translated_query": rec.last_translation.get("translated", ""),
                "top_3_titles": list(recs["Title"].head(3)),
                "mean_cosine": round(sum(cos_scores) / len(cos_scores), 4),
                "max_cosine": round(max(cos_scores), 4),
                "mean_adjusted": round(sum(adj_scores) / len(adj_scores), 4),
                "cos_ge_0_50_count": tp_count,
                "bodypart_match_count": bp_hits,
            }
        )

    # 3. Verify Rule-Based Safety Layer
    safety_checks = verify_safety_rules(rec)

    aggregate_metrics = {
        "total_profiles": len(profiles),
        "total_recommendations_evaluated": total_recs,
        "cosine_ge_0_50_rate": round(total_cos_tp / total_recs, 4) if total_recs else 0.0,
        "cosine_ge_0_50_count": total_cos_tp,
        "overall_mean_cosine": round(sum(all_cos_scores) / len(all_cos_scores), 4),
        "overall_mean_adjusted_score": round(sum(all_adj_scores) / len(all_adj_scores), 4),
        "bodypart_alignment_rate": (
            round(total_bodypart_aligned / total_bodypart_checked, 4)
            if total_bodypart_checked
            else None
        ),
        "all_safety_checks_passed": all(v["passed"] for v in safety_checks.values()),
    }

    report = {
        "artifact_summary": artifact_summary,
        "aggregate_metrics": aggregate_metrics,
        "profile_results": profile_results,
        "safety_checks": safety_checks,
    }

    # Print formatted report
    print("=== SMART SPORT ASSISTANT EVALUATION SUMMARY ===")
    print(f"Dataset Rows        : {artifact_summary['dataset_rows']}")
    print(f"TF-IDF Vocabulary   : {artifact_summary['tfidf_vocab_size']}")
    print(f"One-Hot Features    : {artifact_summary['ohe_feature_count']}")
    print(f"Fused Matrix Shape  : {tuple(artifact_summary['fused_matrix_shape'])}")
    print(f"Cos >= {TRUE_POSITIVE_THRESHOLD:.2f} Rate   : {aggregate_metrics['cosine_ge_0_50_count']}/{total_recs} ({aggregate_metrics['cosine_ge_0_50_rate'] * 100:.1f}%)")
    print(f"Mean Cosine Sim     : {aggregate_metrics['overall_mean_cosine']:.4f}")
    print(f"Mean Adjusted Score : {aggregate_metrics['overall_mean_adjusted_score']:.4f}")
    if aggregate_metrics["bodypart_alignment_rate"] is not None:
        print(f"Body-Part Alignment : {total_bodypart_aligned}/{total_bodypart_checked} ({aggregate_metrics['bodypart_alignment_rate'] * 100:.1f}%)")
    print(f"Safety Checks Passed: {aggregate_metrics['all_safety_checks_passed']}")

    print("\n--- 10-Profile Breakdown (Top-10 Each) ---")
    for item in profile_results:
        bp_str = f" | BP={item['bodypart_match_count']}/10" if item["bodypart_match_count"] is not None else ""
        trans_str = f" | Trans='{item['translated_query']}'" if item["was_translated"] else ""
        print(
            f"{item['profile_id']} ({item['label']}): "
            f"MeanCos={item['mean_cosine']:.4f}, MaxCos={item['max_cosine']:.4f}, "
            f"Cos>=0.50={item['cos_ge_0_50_count']}/10{bp_str}{trans_str}"
        )
        print(f"    Top-3: {item['top_3_titles']}")

    print("\n--- Safety & Filter Rule Verification ---")
    for name, check in safety_checks.items():
        print(f"  {name}: passed={check['passed']} -> {check}")

    if save_report:
        reports_dir = os.path.join(get_project_root(), "reports")
        os.makedirs(reports_dir, exist_ok=True)
        report_path = os.path.join(reports_dir, "evaluation_summary.json")
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nSaved JSON evaluation summary to: {report_path}")

    return report


if __name__ == "__main__":
    run_evaluation(save_report=True)
