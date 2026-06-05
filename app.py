from flask import Flask, render_template, request
import pickle
from preprocessing import clean_text

app = Flask(__name__)

# Load trained model + vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
        # Get input from user
    news = request.form['news']

    # Clean text
    cleaned_news = clean_text(news)

    # Convert text to vector
    vector_input = vectorizer.transform([cleaned_news])

    # Predict fake or true
    prediction = model.predict(vector_input)[0]

    # Get prediction confidence percentage
    probability = model.predict_proba(vector_input)[0]
    confidence = round(max(probability) * 100, 2)
    remaining = round(100 - confidence, 2)

    # Map prediction to label
    if prediction == 0:
        result = "FAKE NEWS"
        chart_class = "fake-chart"
    else:
        result = "TRUE NEWS"
        chart_class = "true-chart"

    # Debug output in terminal
    print("INPUT:", news)
    print("CLEANED:", cleaned_news)
    print("PREDICTION:", prediction)
    print("CONFIDENCE:", confidence)

    return render_template(
        'index.html',
        prediction=result,
        confidence=confidence,
        remaining=remaining,
        chart_class=chart_class
    )

if __name__ == "__main__":
    app.run(debug=True)
