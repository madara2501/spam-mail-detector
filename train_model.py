import pandas as pd
import pickle
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# -----------------------------------
# Load Dataset
# -----------------------------------

df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only required columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# -----------------------------------
# Add Modern Spam Examples
# -----------------------------------

extra_data = [

("spam","Your account has been credited Rs.10001. Click bit.ly now."),
("spam","UPI KYC expired. Verify immediately."),
("spam","Congratulations! Withdraw your reward now."),
("spam","Win iPhone 16 Pro Max today."),
("spam","Your bank account will be blocked."),
("spam","Update PAN card details immediately."),
("spam","Claim your cashback reward now."),
("spam","Your account has suspicious activity. Verify now."),
("spam","Click this link to receive money."),
("spam","You won ₹50000 cash prize. Claim now."),
("spam","Limited time offer. Verify account immediately."),

("ham","Meeting at 7 PM."),
("ham","Please send me the notes."),
("ham","Dinner is ready."),
("ham","Let's go to college tomorrow."),
("ham","Call me when you are free.")
]

extra_df = pd.DataFrame(extra_data, columns=['label', 'message'])

df = pd.concat([df, extra_df], ignore_index=True)

# -----------------------------------
# Text Cleaning
# -----------------------------------

def clean_text(text):

    text = text.lower()

    # Replace URLs
    text = re.sub(r"http\S+|www\S+|bit\.ly\S+", " link ", text)

    # Replace numbers
    text = re.sub(r"\d+", " number ", text)

    # Remove punctuation
    text = re.sub(r"[^a-zA-Z ]", " ", text)

    return text

df['message'] = df['message'].apply(clean_text)

# -----------------------------------
# Labels
# -----------------------------------

df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

# Features and Target
X = df['message']
y = df['label']

# -----------------------------------
# TF-IDF with Bigrams
# -----------------------------------

vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1, 2),
    max_features=5000
)

X = vectorizer.fit_transform(X)

# -----------------------------------
# Train-Test Split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------------
# Logistic Regression
# -----------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# -----------------------------------
# Evaluation
# -----------------------------------

y_pred = model.predict(X_test)

print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------------
# Save Model
# -----------------------------------

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\nModel Saved Successfully!")