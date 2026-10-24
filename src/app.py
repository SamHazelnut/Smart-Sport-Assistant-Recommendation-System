import streamlit as st
from recommender import SmartSportRecommender

st.set_page_config(page_title="Smart Sport Assistant", page_icon="🏋️‍♂️️", layout="wide")

@st.cache_resource
def load_engine():
    return SmartSportRecommender(model_dir="models")

recommender = load_engine()

st.title("🏋️‍♂️ Smart Sport Assistant")
st.caption("Get personalised exercise recommendations based on your fitness preferences")

# Presentation Layer Form (Section 3.2.2.3a / Figure 3.3)
with st.form("preference_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        fitness_goal = st.selectbox(
            "💪 Fitness Goal", 
            ["Strength", "Cardio", "Plyometrics", "Stretching", "Powerlifting", "Olympic Weightlifting", "Strongman"]
        )
        difficulty_level = st.selectbox(
            "📊 Difficulty Level", 
            ["Beginner", "Intermediate", "Expert"]
        )
        
    with col2:
        equipment = st.selectbox(
            "🛠️ Preferred Equipment", 
            ["Body Only", "Barbell", "Dumbbell", "Bands", "Cable", "Kettlebells", "Machine", "E-Z Curl Bar", "Exercise Ball", "Foam Roll", "Medicine Ball", "Other"]
        )
        target_body_part = st.selectbox(
            "🎯 Target Body Part", 
            ["Abdominals", "Biceps", "Chest", "Forearms", "Glutes", "Hamstrings", "Lats", "Lower Back", "Middle Back", "Quadriceps", "Shoulders", "Traps", "Triceps", "Calves"]
        )
        
    submit_btn = st.form_submit_button("⚡ Generate Recommendations")

# Recommendation Results Screen (Section 3.2.2.3b / Figure 3.4)
if submit_btn:
    st.subheader("Recommended Exercises (Ranked by Relevance)")
    recommendations = recommender.recommend(
        fitness_goal=fitness_goal,
        equipment=equipment,
        difficulty_level=difficulty_level,
        target_body_part=target_body_part,
        top_n=10
    )
    
    for idx, row in recommendations.reset_index(drop=True).iterrows():
        with st.container():
            col_rank, col_details, col_match = st.columns([1, 7, 2])
            
            with col_rank:
                st.markdown(f"### #{idx + 1}")
                
            with col_details:
                st.markdown(f"**{row['Title']}** &nbsp; `<span style='background-color:#e0f2fe;padding:2px 8px;border-radius:4px;'>{row['Level']}</span>`", unsafe_allow_html=True)
                st.caption(f"📍 **Body Part:** {row['BodyPart']} | 🛠️ **Equipment:** {row['Equipment']} | 🏷️ **Type:** {row['Type']}")
                st.write(row['Desc'])
                
            with col_match:
                st.metric(label="Match", value=f"{row['match_percentage']}%")
                
            st.divider()