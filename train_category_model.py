import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
import joblib
import os
import re

print("Starting model training with your custom 5-category dataset...")

# --- 1. Loading Custom Dataset ---
FILE_PATH = 'data/support_tickets_5000.csv'

if not os.path.exists(FILE_PATH):
    print(f"Error: Dataset not found at {FILE_PATH}")
    print("Please make sure 'support_tickets_5000.csv' is in your 'data/' folder.")
    exit()

print("Loading your dataset...")
df = pd.read_csv(
    FILE_PATH,
    usecols=['text', 'category']
)

# --- 2. Clean and Prepare the Data ---
df = df.dropna(subset=['text', 'category'])

# Helper function to clean text
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text) # Remove non-letters/punctuation
    text = re.sub(r'\s+', ' ', text).strip() # Remove extra whitespace
    return text

df['text'] = df['text'].apply(clean_text)

# --- 3. Preprocess for Multi-Label ---
# We convert single-label 'category'into a list, so it works with MultiLabelBinarizer.
# This also makes API future-proof if you add multi-label data.
df['tags'] = df['category'].apply(lambda x: [x.strip()])

# Get the 5 master categories from file
MASTER_CATEGORIES = list(df['category'].str.strip().unique())

mlb = MultiLabelBinarizer(classes=MASTER_CATEGORIES)
y = mlb.fit_transform(df['tags'])
X = df['text']

# --- 4. Create TF-IDF Features ---
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_tfidf = vectorizer.fit_transform(X)

print(f"Data preprocessed: {len(df)} samples, {len(mlb.classes_)} classes.")

# --- 5. Train the Multi-Label Model ---
print("Training model... This should be very fast.")
base_classifier = LogisticRegression(solver='liblinear', class_weight='balanced', random_state=42)
model = OneVsRestClassifier(base_classifier, n_jobs=-1)

model.fit(X_tfidf, y)
print("Model training complete.")

# --- 6. Save and Overwrite the Old Models ---
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/category_model.joblib')
joblib.dump(vectorizer, 'models/category_vectorizer.joblib')
joblib.dump(mlb, 'models/category_mlb.joblib')

print(f"New models for your categories saved to 'models/' folder.")
print(f"Classes: {list(mlb.classes_)}")