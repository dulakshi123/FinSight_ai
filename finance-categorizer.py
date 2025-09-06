from pyexpat import model
import pandas as df
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

# Initialize Flask application with CORS support
application = Flask(__name__)
CORS(application)

# Function to create and train the classification model
def create_expense_classifier():
    """
    Loads expense data, trains a text classification model,
    and returns the trained pipeline
    """
    # Load expense data from CSV
    expense_data = df.read_csv("expenses.csv")

    # Prepare training and validation sets
    desc_train, desc_test, cat_train, cat_test = train_test_split(
        expense_data["description"], 
        expense_data["category"], 
        test_size=0.2, 
        random_state=57
    )

    # Build classification pipeline with TF-IDF and Logistic Regression
    classifier_pipeline = Pipeline(
        steps=[
            ("vectorizer", TfidfVectorizer(max_features=5000, stop_words="english")),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    # Fit the model on training data
    classifier_pipeline.fit(desc_train, cat_train)

    # Generate predictions and calculate accuracy
    predictions = classifier_pipeline.predict(desc_test)
    model_accuracy = accuracy_score(cat_test, predictions)
    print(f"Classification Accuracy: {model_accuracy}")

    # Persist the trained model to disk
    joblib.dump(classifier_pipeline, "category-predictor.pkl")
    return classifier_pipeline

# Initialize the classification model
# Attempt to load existing model, otherwise train a new one
try:
    expense_classifier = joblib.load("category-predictor.pkl")
except FileNotFoundError:
    expense_classifier = create_expense_classifier()

# API endpoint for category prediction
@application.route("/predict", methods=["POST"])
def classify_expense():
    """
    Predicts expense category based on description
    """
    request_data = request.get_json()
    expense_description = request_data.get("description", "")

    if not expense_description:
        return jsonify({"error": "Description is required"}), 400
    
    # Generate category prediction
    predicted_cat = expense_classifier.predict([expense_description])[0]
    return jsonify({"category": predicted_cat}), 200

# Launch the Flask application
if __name__ == "__main__":
    application.run(host="127.0.0.1", port=8000)