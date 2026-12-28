from datasets import load_dataset

print("Downloading Emotion Dataset...")

dataset = load_dataset("dair-ai/emotion")

print("Dataset downloaded successfully!")

print(dataset)

print("\nFirst 5 training examples:")

for i in range(5):
    print(dataset["train"][i])