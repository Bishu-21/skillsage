import streamlit as st
import os
import tempfile
import plotly.express as px
from backend import SkillSageBackend

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="SkillSage AI",
    page_icon="🧠",
    layout="wide"
)

# 2. SESSION STATE INITIALIZATION
if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialize Chart Data (Default empty state)
if "chart_data" not in st.session_state:
    st.session_state.chart_data = {
        "Skill": ["Upload Resume"],
        "Score": [0]
    }

# Force fresh backend reload
if "backend_v4" not in st.session_state:
    st.session_state.backend_v4 = SkillSageBackend()

# 3. SIDEBAR (CONTROLS)
with st.sidebar:
    st.title("📚 Knowledge Hub")
    st.caption(f"System: RTX 4050 | Model: Gemma 3")

    tab1, tab2 = st.tabs(["📄 Resume", "🌍 Market"])

    # TAB 1: PDF UPLOADER
    with tab1:
        st.write("Upload your Resume.")
        uploaded_pdf = st.file_uploader("Choose PDF", type=["pdf"])
        
        if uploaded_pdf:
            with st.spinner("Processing & Extracting Skills..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_pdf.read())
                    path = tmp.name
                
                # 1. Ingest PDF
                msg = st.session_state.backend_v4.ingest_pdf(path)
                st.success(msg)
                
                # 2. NEW: Extract Skills for Dynamic Chart
                extracted_data = st.session_state.backend_v4.analyze_resume_skills()
                if extracted_data and "Skill" in extracted_data:
                    st.session_state.chart_data = extracted_data
                    st.toast("✅ Skills extracted for Visualization!")
                
                os.remove(path)

    # TAB 2: GOOGLE MARKET SCANNER
    with tab2:
        st.write("Scan real-time job trends.")
        target_role = st.text_input("Target Role", placeholder="e.g. AI Intern")
        
        if st.button("🚀 Scan Google"):
            if target_role:
                with st.spinner(f"Analyzing market for {target_role}..."):
                    msg = st.session_state.backend_v4.ingest_job_market(target_role)
                    st.success(msg)
            else:
                st.warning("Please enter a role first.")

    st.divider()

    user_profile = st.text_area("Your Profile", value="Computer Science student interested in AI and Data Engineering.", height=70)
    
    st.divider()
    
    # VISUALIZATION (DYNAMIC)
    st.subheader("📊 Skill Confidence")
    # Uses the data stored in Session State
    fig = px.line_polar(
        st.session_state.chart_data, 
        r="Score", 
        theta="Skill", 
        line_close=True, 
        template="plotly_dark",
        range_r=[0, 10] # Fixed scale 0-10
    )
    fig.update_traces(fill='toself')
    st.plotly_chart(fig, key="radar_chart")

# 4. MAIN CHAT INTERFACE
st.header("🧠 SkillSage AI")
st.caption("Your Personal AI Career Navigator")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask about your career path..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_stream = st.session_state.backend_v4.get_response(prompt, user_profile)
        full_response = st.write_stream(response_stream)

    st.session_state.messages.append({"role": "assistant", "content": full_response})