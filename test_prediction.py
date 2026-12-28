import joblib
import re

# Load trained model
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Emotion labels
emotion_labels = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Take user input
user_text = input("Enter a sentence: ")

# Preprocess text
cleaned_text = clean_text(user_text)

# Convert text into TF-IDF
text_features = vectorizer.transform([cleaned_text])

# Predict emotion
prediction = model.predict(text_features)[0]

# Confidence
probabilities = model.predict_proba(text_features)[0]
confidence = max(probabilities) * 100

print("\nDetected Emotion:", emotion_labels[prediction])
print("Confidence:", round(confidence, 2), "%")