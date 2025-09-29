
from flask import Flask, request, jsonify
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import  os

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Load model and vectorizer
model = pickle.load(open("model3.pkl", "rb"))
tfidf = pickle.load(open("vectorizer.pkl", "rb"))

# Initialize stemmer
ps = PorterStemmer()


# Text preprocessing function
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()
    for i in text:
        if i not in stopwords.words("english") and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()
    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


# Initialize Flask app
app = Flask(__name__)


# Define predict route
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if "message" not in data:
        return jsonify({"error": "Missing 'message' in request"}), 400

    input_sms = data["message"]

    # Preprocess the text
    transformed_sms = transform_text(input_sms)

    # Vectorize
    vector_input = tfidf.transform([transformed_sms])

    # Predict
    result = model.predict(vector_input)[0]

    # Response
    label = "Spam ❌" if result == 1 else "Not Spam ✅"
    return jsonify({"result": label})


# Run the app
if __name__ == "__main__":
   app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

