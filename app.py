from flask import Flask, render_template, request, jsonify
import pickle

app = Flask(__name__)

cv = pickle.load(open("models/cv.pkl", "rb"))
clf = pickle.load(open("models/clf.pkl", "rb"))

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Web  prediction
@app.route("/predict", methods=["POST"])
def predict():
    email = request.form.get("content")

    vector = cv.transform([email])
    result = clf.predict(vector)[0]

    return render_template("index.html", prediction=result, email=email)

# API (IMPORTANT)
@app.route("/api/predict", methods=["POST"])
def predict_api():
    data = request.get_json(force=True)

    email = data["content"]
    vector = cv.transform([email])
    result = clf.predict(vector)[0]

    return jsonify({
        "prediction": int(result),
        "email": email
    })

if __name__ == "__main__":
    app.run(debug=True)