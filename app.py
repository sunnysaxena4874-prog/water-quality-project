import os
import joblib
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename

from utils.database import init_db, insert_prediction, get_all_predictions
from utils.feature_extraction import extract_features_from_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR
)

app.secret_key = "super_secret_btech_key"

UPLOAD_FOLDER = os.path.join('static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tiff'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
init_db()

# Load Models Safely
try:
    scaler = joblib.load('models/scaler.pkl')
    classifier = joblib.load('models/classifier.pkl')
    regressor = joblib.load('models/regressor.pkl')
except FileNotFoundError:
    print("Warning: Models not found. Run train_model.py first.")

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

if __name__ == '__main__':
    app.run(debug=True)