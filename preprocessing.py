
from datasets import load_dataset
import pandas as pd
import re

# Load dataset
dataset = load_dataset("dair-ai/emotion")

# Convert training data into DataFrame
df = pd.DataFrame(dataset["train"])

# Text cleaning function
def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Apply cleaning to text column
df["clean_text"] = df["text"].apply(clean_text)

# Display original and cleaned text
print("\nOriginal vs Cleaned Text:\n")

for i in range(10):
    print("Original:", df["text"][i])
    print("Cleaned:", df["clean_text"][i])
    print("-" * 50)

print("\nPreprocessing completed successfully!")
