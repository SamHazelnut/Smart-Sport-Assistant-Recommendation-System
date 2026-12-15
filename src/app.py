# src/app.py
"""Streamlit presentation layer for Smart Sport Assistant Recommendation System."""

from __future__ import annotations

import html
import os
import sys

# Ensure src directory is in sys.path so local modules import reliably
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Suppress harmless Windows asyncio WinError 10054 on Python 3.13 during browser disconnect/reload
if sys.platform == "win32":
    try:
        from asyncio.proactor_events import _ProactorBasePipeTransport

        _orig_call_connection_lost = _ProactorBasePipeTransport._call_connection_lost

        def _silenced_call_connection_lost(self, exc):
            try:
                _orig_call_connection_lost(self, exc)
            except (ConnectionResetError, OSError):
                pass

        _ProactorBasePipeTransport._call_connection_lost = _silenced_call_connection_lost
    except Exception:
        pass

import streamlit as st

# Automatic handler for running bare "python src/app.py"
if not st.runtime.exists():
    from streamlit.web import cli as stcli

    print("\n" + "=" * 65)
    print("Launching Streamlit Server for Smart Sport Assistant...")
    print("=" * 65 + "\n")
    sys.argv = ["streamlit", "run", __file__]
    sys.exit(stcli.main())

from recommender import TRUE_POSITIVE_THRESHOLD, SmartSportRecommender

st.set_page_config(page_title="Smart Sport Assistant", page_icon="🏋️‍♂️", layout="wide")


@st.cache_resource
def load_engine() -> SmartSportRecommender:
    """Initializes and caches the fused recommendation engine."""
    return SmartSportRecommender(model_dir="models")


def clean_choice(val: str) -> str:
    """Normalizes 'Any (No Preference)' dropdown selections to 'Any'."""
    if val.startswith("Any"):
        return "Any"
    return val


try:
    recommender = load_engine()
except FileNotFoundError as err:
    st.error(f"Model initialization error: {err}")
    st.stop()

st.title("🏋️‍♂️ Smart Sport Assistant")
st.caption(
    "Content-Based Filtering Recommender with Feature Fusion (TF-IDF + One-Hot) "
    "& Rule-Based Safety Layer (Supports English & Bahasa Melayu)"
)

# Presentation Layer Form (Section 3.2.2.3a / Figure 3.3)
with st.form("preference_form"):
    st.subheader("1️⃣ Workout Preferences (Categorical Metadata)")
    col1, col2 = st.columns(2)

    with col1:
        fitness_goal = st.selectbox(
            "💪 Fitness Goal (Type)",
            [
                "Any (No Preference)",
                "Strength",
                "Cardio",
                "Plyometrics",
                "Stretching",
                "Powerlifting",
                "Olympic Weightlifting",
                "Strongman",
            ],
        )
        difficulty_level = st.selectbox(
            "📊 Difficulty Level",
            ["Any (No Preference)", "Beginner", "Intermediate", "Expert"],
        )

    with col2:
        equipment = st.selectbox(
            "🛠️ Preferred Equipment",
            [
                "Any (No Preference)",
                "Body Only",
                "Barbell",
                "Dumbbell",
                "Bands",
                "Cable",
                "Kettlebells",
                "Machine",
                "E-Z Curl Bar",
                "Exercise Ball",
                "Foam Roll",
                "Medicine Ball",
                "Other",
            ],
        )
        target_body_part = st.selectbox(
            "🎯 Target Body Part / Region",
            [
                "Any (No Preference)",
                "🦵 Lower Body / Legs (All Legs, Quads, Hamstrings, Glutes, Calves)",
                "💪 Upper Body (All Upper Body, Chest, Back, Arms, Shoulders)",
                "💪 Arms & Hands (Biceps, Triceps, Forearms)",
                "🏋️ Chest / Push (Pecs)",
                "🔙 Back / Pull (Lats, Upper & Lower Back)",
                "🎯 Shoulders & Traps (Deltoids)",
                "🧘 Core & Abdominals (Abs & Obliques)",
                "--- Specific Body Parts ---",
                "Abdominals",
                "Abductors",
                "Adductors",
                "Biceps",
                "Calves",
                "Chest",
                "Forearms",
                "Glutes",
                "Hamstrings",
                "Lats",
                "Lower Back",
                "Middle Back",
                "Quadriceps",
                "Shoulders",
                "Traps",
                "Triceps",
            ],
        )

    st.subheader("2️⃣ Physiological Profile & Safety Filter (Gender & Body Weight)")
    col_gender, col_weight = st.columns(2)
    with col_gender:
        gender = st.selectbox(
            "👤 Gender",
            ["Any (No Preference)", "Male", "Female"],
            help="Used by the Rule-Based Safety Layer for ergonomic adjustments and alignment.",
        )
    with col_weight:
        body_weight = st.number_input(
            "⚖️ Body Weight (kg)",
            min_value=30.0,
            max_value=200.0,
            value=70.0,
            step=1.0,
            help="Body weight ≥ 85 kg applies a joint-impact safety penalty to high-impact plyometrics.",
        )

    st.subheader("3️⃣ Free-Text Workout Goals & Details")
    free_text = st.text_area(
        "💬 Describe what you want to achieve or specific movements (Free text / Teks Bebas)",
        placeholder=(
            "e.g., Saya nak buat senaman kaki, build upper chest with dumbbell press, "
            "regangan untuk sakit pinggang, knee friendly workout..."
        ),
        max_chars=300,
        height=85,
        help="Sokongan Bahasa Melayu & English: Anda boleh taip senaman dalam Bahasa Melayu atau Bahasa Inggeris.",
    )
    st.caption(
        "🌐 **Bilingual / Dwibahasa:** Input Bahasa Melayu akan diterjemahkan secara automatik "
        "ke Bahasa Inggeris sebelum pemprosesan vektor TF-IDF."
    )

    with st.expander("⚙️ Recommendation Tuning & Strategy (Optional)"):
        col_mode, col_count = st.columns([2, 1])
        with col_mode:
            filter_mode = st.radio(
                "Combination Strategy",
                options=["Smart Hybrid", "Strict Filter"],
                format_func=lambda x: (
                    "Smart Hybrid (Recommended: Blends fused vector similarity with rule-based scoring)"
                    if x == "Smart Hybrid"
                    else "Strict Filter (Strictly restricts results to chosen dropdowns, ranked by similarity)"
                ),
                horizontal=True,
            )
        with col_count:
            top_n = st.slider("Top N Exercises", min_value=5, max_value=20, value=10, step=1)

    submit_btn = st.form_submit_button("⚡ Generate Recommendations", use_container_width=True)

# Recommendation Results Screen (Section 3.2.2.3b / Figure 3.4)
if submit_btn:
    norm_goal = clean_choice(fitness_goal)
    norm_equip = clean_choice(equipment)
    norm_diff = clean_choice(difficulty_level)
    norm_gender = clean_choice(gender)

    if target_body_part.startswith("---"):
        st.warning("⚠️ Please choose a valid body part or region instead of the separator line.")
        st.stop()

    norm_bp = clean_choice(target_body_part)
    clean_text_input = free_text.strip()

    if (
        norm_goal == "Any"
        and norm_equip == "Any"
        and norm_diff == "Any"
        and norm_bp == "Any"
        and not clean_text_input
    ):
        st.warning(
            "⚠️ Please provide at least one preference selection or enter a free-text workout description."
        )
    else:
        with st.spinner(
            "Calculating fused similarity vectors and applying rule-based safety adjustments..."
        ):
            recommendations = recommender.recommend(
                fitness_goal=norm_goal,
                equipment=norm_equip,
                difficulty_level=norm_diff,
                target_body_part=norm_bp,
                free_text=clean_text_input,
                gender=norm_gender,
                body_weight=float(body_weight),
                filter_mode=filter_mode,
                top_n=top_n,
            )

        trans_info = getattr(recommender, "last_translation", {})
        query_info = getattr(recommender, "last_query_info", {})

        if trans_info.get("was_translated"):
            st.info(
                f"🌐 **Diterjemah / Translated ({trans_info.get('source', 'dictionary')}):** "
                f"\"{trans_info['original']}\" ➔ *\"{trans_info['translated']}\"*"
            )

        active_tags = []
        if norm_gender != "Any":
            active_tags.append(f"**Gender:** {norm_gender}")
        active_tags.append(f"**Weight:** {body_weight:.0f}kg")
        if norm_goal != "Any":
            active_tags.append(f"**Goal:** {norm_goal}")
        if norm_bp != "Any":
            active_tags.append(f"**Target:** {norm_bp}")
        if norm_equip != "Any":
            active_tags.append(f"**Equipment:** {norm_equip}")
        if norm_diff != "Any":
            active_tags.append(f"**Level:** {norm_diff}")
        if clean_text_input:
            active_tags.append(f"**Query:** \"{trans_info.get('translated', clean_text_input)}\"")

        st.subheader("Recommended Exercises (Ranked by Relevance)")
        st.caption(
            "🎯 **Applied Criteria:** "
            + " | ".join(active_tags)
            + f" &nbsp; *(Strategy: {filter_mode})*"
        )

        injury_cues = query_info.get("injury_cues", [])
        if injury_cues:
            cue_labels = ", ".join(cue.replace("_", " ").title() for cue in injury_cues)
            st.info(f"🩹 **Safety Cues Active:** {cue_labels} — high-risk movements are penalized and safer alternatives are prioritized.")

        if recommendations.empty:
            st.warning(
                "No exercises matched all strict filter criteria simultaneously. "
                "Try switching to **Smart Hybrid** mode or setting one or more dropdowns to **Any (No Preference)**."
            )
        else:
            for idx, row in recommendations.reset_index(drop=True).iterrows():
                with st.container():
                    col_rank, col_details, col_match = st.columns([1, 7, 2])

                    with col_rank:
                        st.markdown(f"### #{idx + 1}")

                    with col_details:
                        level_val = str(row["Level"])
                        if level_val == "Beginner":
                            badge_style = "background-color:#dcfce7;color:#166534;"
                        elif level_val == "Intermediate":
                            badge_style = "background-color:#e0f2fe;color:#0369a1;"
                        else:
                            badge_style = "background-color:#fce7f3;color:#9d174d;"

                        level_badge = (
                            f"<span style='{badge_style}padding:3px 10px;border-radius:12px;"
                            f"font-size:0.85em;font-weight:600;'>{html.escape(level_val)}</span>"
                        )
                        st.markdown(
                            f"**{html.escape(str(row['Title']))}** &nbsp; {level_badge}",
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            f"📍 **Body Part:** {row['BodyPart']} &nbsp;|&nbsp; "
                            f"🛠️ **Equipment:** {row['Equipment']} &nbsp;|&nbsp; "
                            f"🏷️ **Type:** {row['Type']}"
                        )
                        st.write(row["Desc"])

                        safety_note = str(row.get("safety_badge", "") or "")
                        if safety_note:
                            badges = [b.strip() for b in safety_note.split(";") if b.strip()]
                            badge_html = " ".join(
                                (
                                    f"<span style='background-color:#fef3c7;color:#92400e;padding:2px 8px;"
                                    f"border-radius:6px;font-size:0.8em;font-weight:500;margin-right:6px;'>"
                                    f"{html.escape(b)}</span>"
                                    if "⚠️" in b
                                    else f"<span style='background-color:#ecfdf5;color:#065f46;padding:2px 8px;"
                                    f"border-radius:6px;font-size:0.8em;font-weight:500;margin-right:6px;'>"
                                    f"{html.escape(b)}</span>"
                                )
                                for b in badges
                            )
                            st.markdown(badge_html, unsafe_allow_html=True)

                        safety_explanation = str(row.get("safety_explanation", "") or "")
                        if safety_explanation and safety_explanation != "No rule adjustment":
                            st.caption(f"ℹ️ *Rule breakdown:* {safety_explanation}")

                    with col_match:
                        match_pct = int(row["match_percentage"])
                        cos_sim = float(row.get("cosine_similarity", 0.0))
                        rule_adj = float(row.get("rule_adjustment", 0.0))
                        st.metric(
                            label="Relevance Match",
                            value=f"{match_pct}%",
                            delta=f"Cos: {cos_sim:.2f} | Rule: {rule_adj:+.2f}",
                        )
                        st.progress(float(min(max(match_pct, 0), 100) / 100.0))
                        if cos_sim >= TRUE_POSITIVE_THRESHOLD:
                            st.caption(f"✅ **True Positive** *(Cos ≥ {TRUE_POSITIVE_THRESHOLD:.2f})*")

                    st.divider()
