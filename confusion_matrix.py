
from datasets import load_dataset
import pandas as pd
import re
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, classification_report

# Load dataset
print("Loading dataset...")
dataset = load_dataset("dair-ai/emotion")

df = pd.DataFrame(dataset["train"])

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

X = df["clean_text"]
y = df["label"]

# Same train-test split as model training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model and vectorizer
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Transform test data
X_test_vectors = vectorizer.transform(X_test)

# Predictions
y_pred = model.predict(X_test_vectors)

# Emotion labels
emotion_names = [
    "Sadness", "Joy", "Love",
    "Anger", "Fear", "Surprise"
]

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3, 4, 5]
)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=emotion_names
))

# Plot heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=emotion_names,
    yticklabels=emotion_names
)

plt.title("Emotion Detection - Confusion Matrix")
plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("\nConfusion Matrix completed successfully!")
