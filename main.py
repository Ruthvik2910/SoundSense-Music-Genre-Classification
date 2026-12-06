import streamlit as st
import tensorflow as tf
import numpy as np
import librosa
import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import time
from tensorflow.image import resize

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Music Gen AI | Soft Computing Project",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= INITIALIZE STATE =================
if 'page' not in st.session_state:
    st.session_state.page = "Music Predictor"

# ================= CUSTOM CSS =================
st.markdown("""
<style>
/* Global Styles */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
}

.stApp {
    background: #0b0f19;
    color: #f8fafc;
}

/* Typography & Hero */
.hero-title {
    font-size: 5rem;
    font-weight: 800;
    margin-bottom: 0px;
    background: linear-gradient(135deg, #60a5fa 0%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}

.hero-subtitle {
    font-size: 1.1rem;
    color: #4b5563;
    letter-spacing: 4px;
    text-transform: uppercase;
    font-weight: 600;
    margin-bottom: 4rem;
}

/* Section Styling */
.section-header {
    font-size: 1.4rem;
    font-weight: 600;
    color: #f1f5f9;
    border-left: 3px solid #6366f1;
    padding-left: 1.2rem;
    margin-bottom: 2rem;
    margin-top: 1rem;
}

/* Prediction Result Area */
.prediction-result {
    text-align: center;
    padding: 3rem 0;
    animation: fadeIn 0.8s ease;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.result-label {
    font-size: 0.9rem;
    text-transform: uppercase;
    letter-spacing: 4px;
    color: #64748b;
}

.result-genre {
    font-size: 6.5rem;
    font-weight: 800;
    color: #ffffff;
    text-shadow: 0 0 40px rgba(99, 102, 241, 0.4);
}

/* Sidebar Styling Overrides */
[data-testid="stSidebar"] {
    background-color: #0f172a !important;
    border-right: 1px solid rgba(255,255,255,0.05);
}

.nav-button-container {
    padding: 0.5rem 0;
}

/* Custom CSS to target Sidebar Buttons */
section[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    background: transparent !important;
    border: none !important;
    color: #94a3b8 !important;
    text-align: left !important;
    padding: 12px 20px !important;
    font-size: 1rem !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
    margin-bottom: 5px !important;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.05) !important;
    color: #ffffff !important;
    padding-left: 25px !important;
}

/* Main Content Button Styling */
.main-content .stButton > button {
    background: #6366f1;
    color: white;
    border: none;
    padding: 12px 30px;
    border-radius: 50px;
    font-weight: 600;
}

/* Tags */
.info-tag {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 20px;
    background: rgba(99, 102, 241, 0.1);
    color: #818cf8;
    font-size: 0.85rem;
    margin-right: 10px;
    margin-bottom: 10px;
    font-weight: 500;
}

/* Remove default Streamlit top padding */
.block-container {
    padding-top: 4rem !important;
}

</style>
""", unsafe_allow_html=True)

# ================= SIDEBAR NAVIGATION =================
with st.sidebar:
    st.markdown("<br>", unsafe_allow_html=True)
    st.image("https://img.icons8.com/isometric/256/2d3436/musical-notes.png", width=80)
    st.markdown("<h2 style='color:white; margin-bottom: 2rem;'>Music AI</h2>", unsafe_allow_html=True)
    
    st.markdown("<p style='color:#64748b; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 2px; margin-left: 10px;'>Navigation</p>", unsafe_allow_html=True)
    
    # Custom Navigation Buttons
    if st.button("🎵 Music Predictor", key="nav_pred"):
        st.session_state.page = "Music Predictor"
        st.rerun()
        
    if st.button("📘 Documentation", key="nav_doc"):
        st.session_state.page = "Technical Documentation"
        st.rerun()
    
    st.markdown("<div style='margin-top: 15rem;'></div>", unsafe_allow_html=True)
    st.divider()
    st.markdown("<p style='color:#475569; font-size: 0.75rem;'>SOFT COMPUTING LABORATORY<br>© 2026 AI MUSIC SENSE</p>", unsafe_allow_html=True)

# ================= CORE FUNCTIONS =================
@st.cache_resource
def load_model():
    import os
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(BASE_DIR, "Trained_model.keras")
    print("Looking for model at:", model_path)
    print("File exists:", os.path.exists(model_path))
    return tf.keras.models.load_model(model_path)

def save_uploaded_file(uploaded_file):
    os.makedirs("temp_audio", exist_ok=True)
    path = os.path.join("temp_audio", uploaded_file.name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path

def load_and_preprocess_data(file_path, target_shape=(150,150)):
    data = []
    audio_data, sample_rate = librosa.load(file_path, sr=22050)
    chunk_samples = int(4 * sample_rate)
    step = int(2 * sample_rate)

    for start in range(0, len(audio_data) - chunk_samples, step):
        chunk = audio_data[start:start + chunk_samples]
        mel = librosa.feature.melspectrogram(y=chunk, sr=sample_rate, n_mels=128)
        mel = librosa.power_to_db(mel, ref=np.max)
        mel = (mel - mel.min()) / (mel.max() - mel.min() + 1e-6)
        mel = resize(np.expand_dims(mel, -1), target_shape)
        data.append(mel)
    return np.array(data)

def predict_genre(X):
    model = load_model()
    preds = model.predict(X, verbose=0)
    labels = np.argmax(preds, axis=1)
    values, counts = np.unique(labels, return_counts=True)
    return values[np.argmax(counts)]

# ================= PAGE: PREDICTOR =================
if st.session_state.page == "Music Predictor":
    st.markdown('<h1 class="hero-title">AI Music Sense</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Soft Computing System</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        st.markdown('<div class="section-header">Select Audio Source</div>', unsafe_allow_html=True)
        uploaded_audio = st.file_uploader(
            "Upload WAV or MP3 files",
            type=["wav", "mp3"],
            label_visibility="collapsed"
        )
        
        if uploaded_audio:
            st.audio(uploaded_audio)
            filepath = save_uploaded_file(uploaded_audio)
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Start Analysis"):
                with st.spinner("Analyzing spectral patterns..."):
                    X = load_and_preprocess_data(filepath)
                    
                    if len(X) == 0:
                        st.error("Audio segment too short.")
                    else:
                        genre_index = predict_genre(X)
                        genres = ["BLUES","CLASSICAL","COUNTRY","DISCO","HIP HOP","JAZZ","METAL","POP","REGGAE","ROCK"]
                        st.session_state['detected_genre'] = genres[genre_index]
                        st.balloons()
    
    with col2:
        if 'detected_genre' in st.session_state and uploaded_audio:
            st.markdown('<div class="prediction-result">', unsafe_allow_html=True)
            st.markdown('<p class="result-label">Detected Genre</p>', unsafe_allow_html=True)
            st.markdown(f'<div class="result-genre">{st.session_state["detected_genre"]}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="opacity: 0.2; padding-top: 5rem; text-align: center;">
                <img src="https://img.icons8.com/ios/150/ffffff/musical-notes.png">
                <p>Waiting for analysis...</p>
            </div>
            """, unsafe_allow_html=True)

# ================= PAGE: DOCUMENTATION =================
else:
    st.markdown('<h1 class="hero-title">Technical <br>Documentation</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Soft Computing Methodologies</p>', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_a, col_b = st.columns(2, gap="large")
    
    with col_a:
        st.markdown('<div class="section-header">Project Overview</div>', unsafe_allow_html=True)
        st.markdown("""
        This system represents a sophisticated implementation of **Soft Computing** techniques for creative data analysis. 
        Traditional audio classification relies on rigid heuristic rules, whereas our approach leverages the tolerance for imprecision 
        inherent in Neural Networks to classify complex, overlapping musical genres.
        
        Using high-dimensional feature spaces, the model identifies patterns that are often imperceptible to standard Signal Processing algorithms.
        """)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Dataset Architecture</div>', unsafe_allow_html=True)
        st.markdown("""
        Trained on the **GTZAN** benchmark dataset, the system processes:
        - 10 distinct musical genres.
        - High-resolution audio samples at 22,050 Hz.
        - Cross-validated against varied recording qualities to ensure robustness.
        """)

    with col_b:
        st.markdown('<div class="section-header">Deep Learning Pipeline</div>', unsafe_allow_html=True)
        st.markdown("""
        The inference engine operates through a multi-stage pipeline:
        
        1. **Spectrogram Generation**: Converting time-series audio into 2D frequency representations.
        2. **CNN Feature Mapping**: Using convolutional kernels to detect melodic and rhythmic textures.
        3. **Probabilistic Voting**: Aggregating predictions across multiple 4-second windows for final consensus.
        """)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Tech Stack Tags")
        st.markdown("""
        <span class="info-tag">TensorFlow 2.x</span>
        <span class="info-tag">Librosa Audio</span>
        <span class="info-tag">Mel-Spectrograms</span>
        <span class="info-tag">CNN Architecture</span>
        <span class="info-tag">Soft Computing</span>
        """, unsafe_allow_html=True)
