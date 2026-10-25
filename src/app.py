# src/app.py
import sys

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
import numpy as np
from recommender import SmartSportRecommender

st.set_page_config(page_title="Smart Sport Assistant", page_icon="🏋️‍♂️", layout="wide")

@st.cache_resource
def load_engine():
    return SmartSportRecommender(model_dir="models")

recommender = load_engine()

st.title("🏋️‍♂️ Smart Sport Assistant")
st.caption("Get personalised exercise recommendations combining structured preferences, body dictionary, and free-text workout goals (Supports English & Bahasa Melayu)")

# Helper to normalize 'Any' options
def clean_choice(val: str) -> str:
    if val.startswith("Any"):
        return "Any"
    return val

# Presentation Layer Form (Section 3.2.2.3a / Figure 3.3)
with st.form("preference_form"):
    st.subheader("1️⃣ Select Structured Preferences (Optional)")
    col1, col2 = st.columns(2)
    
    with col1:
        fitness_goal = st.selectbox(
            "💪 Fitness Goal", 
            ["Any (No Preference)", "Strength", "Cardio", "Plyometrics", "Stretching", "Powerlifting", "Olympic Weightlifting", "Strongman"]
        )
        difficulty_level = st.selectbox(
            "📊 Difficulty Level", 
            ["Any (No Preference)", "Beginner", "Intermediate", "Expert"]
        )
        
    with col2:
        equipment = st.selectbox(
            "🛠️ Preferred Equipment", 
            ["Any (No Preference)", "Body Only", "Barbell", "Dumbbell", "Bands", "Cable", "Kettlebells", "Machine", "E-Z Curl Bar", "Exercise Ball", "Foam Roll", "Medicine Ball", "Other"]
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
                "Triceps"
            ]
        )

    st.subheader("2️⃣ Free-Text Workout Goals & Details")
    free_text = st.text_area(
        "💬 Describe what you want to achieve or specific movements (Free text / Teks Bebas)", 
        placeholder="e.g., Saya nak buat senaman kaki, build upper chest with dumbbell press, senaman lengan dan tangan, regangan untuk sakit pinggang...",
        height=85,
        help="Sokongan Bahasa Melayu & English: Anda boleh taip senaman dalam Bahasa Melayu atau Bahasa Inggeris."
    )
    st.caption("🌐 **Bilingual / Dwibahasa:** Input Bahasa Melayu akan diterjemahkan secara automatik ke Bahasa Inggeris sebelum diproses. *(Malay inputs are automatically translated into English fitness terms).*")

    with st.expander("⚙️ Recommendation Tuning & Strategy (Optional)"):
        col_mode, col_count = st.columns([2, 1])
        with col_mode:
            filter_mode = st.radio(
                "Combination Strategy",
                options=["Smart Hybrid", "Strict Filter"],
                format_func=lambda x: "Smart Hybrid (Recommended: Blends semantic free-text with categorical boost)" if x == "Smart Hybrid" else "Strict Filter (Strictly restricts results to chosen dropdowns, ranked by free-text)",
                horizontal=True
            )
        with col_count:
            top_n = st.slider("Top N Exercises", min_value=5, max_value=20, value=10, step=1)
        
    submit_btn = st.form_submit_button("⚡ Generate Recommendations", use_container_width=True)

# Recommendation Results Screen (Section 3.2.2.3b / Figure 3.4)
if submit_btn:
    norm_goal = clean_choice(fitness_goal)
    norm_equip = clean_choice(equipment)
    norm_diff = clean_choice(difficulty_level)
    
    # Handle separator selection
    if target_body_part.startswith("---") or target_body_part.startswith("Any"):
        norm_bp = "Any"
    else:
        norm_bp = target_body_part

    clean_text_input = free_text.strip()

    # Input validation: check if at least one parameter or free text was provided
    if norm_goal == "Any" and norm_equip == "Any" and norm_diff == "Any" and norm_bp == "Any" and not clean_text_input:
        st.warning("⚠️ Please provide at least one preference selection or enter a free-text workout description.")
    else:
        with st.spinner("Finding the best exercise matches..."):
            recommendations = recommender.recommend(
                fitness_goal=norm_goal,
                equipment=norm_equip,
                difficulty_level=norm_diff,
                target_body_part=norm_bp,
                free_text=clean_text_input,
                filter_mode=filter_mode,
                top_n=top_n
            )

        # Show translation notice if Malay was detected and translated
        trans_info = getattr(recommender, 'last_translation', {})
        if trans_info.get("was_translated"):
            st.info(f"🌐 **Diterjemah / Translated:** \"{trans_info['original']}\" ➔ *\"{trans_info['translated']}\"*")

        # Display active criteria summary
        active_tags = []
        if norm_goal != "Any": active_tags.append(f"**Goal:** {norm_goal}")
        if norm_bp != "Any": active_tags.append(f"**Target:** {norm_bp}")
        if norm_equip != "Any": active_tags.append(f"**Equipment:** {norm_equip}")
        if norm_diff != "Any": active_tags.append(f"**Level:** {norm_diff}")
        if clean_text_input: 
            active_tags.append(f"**Query:** \"{trans_info.get('translated', clean_text_input)}\"")

        st.subheader("Recommended Exercises (Ranked by Relevance)")
        st.caption("🎯 **Applied Criteria:** " + " | ".join(active_tags) + f" &nbsp; *(Strategy: {filter_mode})*")

        if recommendations.empty:
            st.warning("No exercises matched the strict filter criteria. Try choosing 'Smart Hybrid' mode or selecting 'Any' for some options.")
        else:
            for idx, row in recommendations.reset_index(drop=True).iterrows():
                with st.container():
                    col_rank, col_details, col_match = st.columns([1, 7, 2])
                    
                    with col_rank:
                        st.markdown(f"### #{idx + 1}")
                        
                    with col_details:
                        level_val = row['Level']
                        if level_val == "Beginner":
                            level_badge = "<span style='background-color:#dcfce7;color:#166534;padding:3px 10px;border-radius:12px;font-size:0.85em;font-weight:600;'>Beginner</span>"
                        elif level_val == "Intermediate":
                            level_badge = "<span style='background-color:#e0f2fe;color:#0369a1;padding:3px 10px;border-radius:12px;font-size:0.85em;font-weight:600;'>Intermediate</span>"
                        else:
                            level_badge = "<span style='background-color:#fce7f3;color:#9d174d;padding:3px 10px;border-radius:12px;font-size:0.85em;font-weight:600;'>Expert</span>"

                        st.markdown(f"**{row['Title']}** &nbsp; {level_badge}", unsafe_allow_html=True)
                        st.caption(f"📍 **Body Part:** {row['BodyPart']} &nbsp;|&nbsp; 🛠️ **Equipment:** {row['Equipment']} &nbsp;|&nbsp; 🏷️ **Type:** {row['Type']}")
                        st.write(row['Desc'])
                        
                    with col_match:
                        match_pct = row['match_percentage']
                        st.metric(label="Relevance Match", value=f"{match_pct}%")
                        st.progress(float(min(match_pct, 100) / 100.0))
                        
                    st.divider()
