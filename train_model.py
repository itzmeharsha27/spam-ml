import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import pickle

# Sample dataset (you can replace with real)
data = {
    "text": [
        "Win money now",
        "Hello how are you",
        "Free offer just click",
        "Meeting at 5pm",
        "Earn cash fast",
        "Project discussion tomorrow"
    ],
    "label": [1, 0, 1, 0, 1, 0]  # 1=spam, 0=not spam
}

df = pd.DataFrame(data)

# Vectorizer
cv = CountVectorizer()
X = cv.fit_transform(df["text"])
y = df["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Save files
pickle.dump(cv, open("models/cv.pkl", "wb"))
pickle.dump(model, open("models/clf.pkl", "wb"))

print("Model files created!")