
import streamlit as st
import joblib
import re

# Page configuration
st.set_page_config(
    page_title="Emotion AI | NLP Project",
    page_icon="🧠",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    model = joblib.load("emotion_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

# Emotion labels
emotion_labels = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

emotion_emojis = {
    "Sadness": "😢",
    "Joy": "😊",
    "Love": "❤️",
    "Anger": "😠",
    "Fear": "😨",
    "Surprise": "😲"
}

# Prediction History
if "history" not in st.session_state:
    st.session_state.history = []

# Preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Styling
st.markdown("""
<style>
.stApp {
    background: #F5F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #17365D, #287C83);
    padding: 35px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #E2EEF3;
    font-size: 16px;
}

.result-card {
    background: white;
    border: 1px solid #DCE5EC;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}

.result-emoji {
    font-size: 55px;
}

.result-name {
    font-size: 28px;
    font-weight: 700;
    color: #17365D;
}

.small-note {
    color: #64748B;
    font-size: 13px;
}

.stButton button {
    background-color: #176B70;
    color: white;
    border-radius: 9px;
    border: none;
    height: 48px;
    font-weight: 600;
}

.stButton button:hover {
    background-color: #12575B;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🧠 Emotion AI")
    st.caption("NLP Based Emotion Detection")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Home", "About Project"]
    )

    st.divider()
    st.caption("Machine Learning Project")
    st.caption("TF-IDF + Logistic Regression")

# Home page
if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Understand Emotions Through Text</h1>
        <p>An NLP-based system that analyzes written text
        and predicts the emotion behind it.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Emotion Analysis")
    st.write("Write a sentence below to discover its predicted emotion.")

    with st.container(border=True):
        user_text = st.text_area(
            "Enter your text",
            placeholder="Example: I am feeling very happy today...",
            height=150
        )

        analyze = st.button(
            "Analyze Emotion",
            use_container_width=True
        )

    # Analyze text
    if analyze:

        if not user_text.strip():
            st.warning("Please enter some text.")

        else:
            cleaned_text = clean_text(user_text)

            if not cleaned_text:
                st.warning("Please enter meaningful English text.")

            else:
                features = vectorizer.transform([cleaned_text])
                prediction = model.predict(features)[0]
                probabilities = model.predict_proba(features)[0]

                emotion = emotion_labels[prediction]
                confidence = float(max(probabilities) * 100)

                # Save prediction in history
                st.session_state.history.append({
                    "Text": user_text,
                    "Emotion": emotion,
                    "Confidence": f"{confidence:.2f}%"
                })

                st.divider()
                st.markdown("## Analysis Result")

                col1, col2 = st.columns([1, 2])

                with col1:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-emoji">
                            {emotion_emojis[emotion]}
                        </div>
                        <div class="result-name">{emotion}</div>
                        <p class="small-note">Predicted Emotion</p>
                    </div>
                    """, unsafe_allow_html=True)

                with col2:
                    st.markdown("### Emotion Probability Analysis")

                    for i, probability in enumerate(probabilities):
                        emotion_name = emotion_labels[i]
                        percentage = float(probability * 100)

                        st.write(
                            f"**{emotion_emojis[emotion_name]} {emotion_name}**"
                        )

                        st.progress(float(probability))
                        st.caption(f"{percentage:.2f}%")

    # Prediction History
    st.divider()
    st.markdown("## 📋 Prediction History")

    if st.session_state.history:

        st.write("Your previously analyzed sentences:")

        for index, item in enumerate(
            reversed(st.session_state.history), start=1
        ):

            with st.expander(
                f"{index}. {emotion_emojis[item['Emotion']]} "
                f"{item['Emotion']} - {item['Confidence']}"
            ):

                st.write("**Input Text:**", item["Text"])
                st.write("**Detected Emotion:**", item["Emotion"])
                st.write("**Confidence:**", item["Confidence"])

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No prediction history available yet.")

# About page
elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <h1>About Our Project</h1>
        <p>Natural Language Processing and Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Overview")

    st.write(
        "Emotion Detection System is an NLP-based application "
        "that identifies emotions from written English text."
    )

    st.markdown("### Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.info("Python")
        st.info("Pandas")
        st.info("Scikit-learn")

    with col2:
        st.info("Hugging Face Dataset")
        st.info("TF-IDF Vectorization")
        st.info("Streamlit")

    st.markdown("### Machine Learning Model")
    st.write("Logistic Regression")

    st.markdown("### Supported Emotions")

    for emotion, emoji in emotion_emojis.items():
        st.write(f"{emoji} {emotion}")

# Footer
st.divider()
st.caption(
    "Emotion AI | NLP Academic Project | TF-IDF + Logistic Regression"
)
