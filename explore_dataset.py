
from datasets import load_dataset
import pandas as pd

# Load dataset
dataset = load_dataset("dair-ai/emotion")

# Convert training data into DataFrame
df = pd.DataFrame(dataset["train"])

# Emotion labels
emotion_labels = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

# Convert numbers into emotion names
df["emotion"] = df["label"].map(emotion_labels)

# Display dataset information
print("\nDataset Information:")
print(df.head(10))

# Count each emotion
print("\nEmotion Distribution:")
print(df["emotion"].value_counts())

# Total records
print("\nTotal Training Records:", len(df))
