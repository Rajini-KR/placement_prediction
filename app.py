from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load trained pipeline
model = pickle.load(open("pipeline.pkl", "rb"))

@app.route("/")
def home():
    return "Student Placement Prediction API is running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json["features"]
        prediction = model.predict([data])
        
        return jsonify({
            "placement": int(prediction[0])
        })
    
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)