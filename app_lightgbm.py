import os
import numpy as np
import cv2
import joblib
import logging
from flask import Flask, request, render_template, redirect, url_for
from skimage.feature import hog
from werkzeug.utils import secure_filename
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Constants
ALLOWED_EXTENSIONS = {'.png', '.jpg', '.jpeg'}
UPLOAD_FOLDER = 'uploads'
IMAGE_SIZE = (128, 128)
CLASSES = ["Normal", "Abnormal", "Myocardial Infarction"]

# Set up logging
logging.basicConfig(level=logging.INFO)

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

#  LightForest Class (Combining LightGBM + Random Forest)
class LightForest:
    def __init__(self, rf_model, lgbm_model, rf_acc, lgbm_acc, scaler):
        self.rf_model = rf_model
        self.lgbm_model = lgbm_model
        self.scaler = scaler  
        total_acc = rf_acc + lgbm_acc
        self.rf_weight = rf_acc / total_acc
        self.lgbm_weight = lgbm_acc / total_acc

    def predict(self, X):
        try:
            if self.scaler:
                X = self.scaler.transform(X)
            rf_preds = self.rf_model.predict_proba(X)
            lgbm_preds = self.lgbm_model.predict_proba(X)
            final_preds = (rf_preds * self.rf_weight + lgbm_preds * self.lgbm_weight)
            return np.argmax(final_preds, axis=1), np.max(final_preds) * 100
        except Exception as e:
            logging.error(f"Prediction error: {str(e)}")
            return None, None

#  Check if file extension is allowed
def allowed_file(filename):
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTENSIONS

#  Extract HOG features from ECG images
def extract_features(image_path):
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Failed to load image. Check image path or format.")

        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
        img = cv2.equalizeHist(img)
        img = img.astype(np.float32) / 255.0

        features = hog(img, orientations=8, pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2), block_norm='L2-Hys', 
                       feature_vector=True)
        
        logging.info(f"Extracted feature length: {len(features)}")
        return np.array(features).reshape(1, -1)

    except Exception as e:
        logging.error(f"Feature extraction error: {str(e)}")
        return None

#  Load Model
try:
    MODEL_PATH = "lightforest_model.pkl"
    model = joblib.load(MODEL_PATH)
    logging.info(f"Loaded model type: {type(model)}")

    if isinstance(model, LightForest):
        logging.info("Loaded LightForest model successfully.")
    elif isinstance(model, LGBMClassifier) or isinstance(model, RandomForestClassifier):
        logging.info("Loaded single model successfully.")
    else:
        raise ValueError(f"Unexpected model type: {type(model)}")
except Exception as e:
    logging.error(f"Error loading model: {str(e)}")
    model = None

#  Flask Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', error='Model not loaded properly')

    if 'file' not in request.files:
        return render_template('index.html', error='No file uploaded')

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', error='No file selected')

    if not allowed_file(file.filename):
        return render_template('index.html', error='Invalid file type. Upload PNG or JPG.')

    try:
        filename = secure_filename(file.filename)
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)
        logging.info(f"File saved at: {file_path}")

        features = extract_features(file_path)
        if features is None:
            return render_template('index.html', error="Feature extraction failed.")

        if isinstance(model, LightForest):
            prediction, confidence = model.predict(features)
        elif isinstance(model, LGBMClassifier) or isinstance(model, RandomForestClassifier):
            prediction = model.predict(features)
            confidence = np.max(model.predict_proba(features)) * 100
        else:
            return render_template('index.html', error="Invalid model type for prediction.")

        if prediction is None:
            return render_template('index.html', error="Prediction failed.")

        result = CLASSES[prediction[0]]
        logging.info(f"Prediction: {result}, Confidence: {confidence:.2f}%")

        os.remove(file_path)  # Cleanup uploaded file after processing

        return render_template('result.html', result=result, confidence=f"{confidence:.2f}%")

    except Exception as e:
        logging.error(f'Error processing image: {str(e)}')
        return render_template('index.html', error=f'Error processing image: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
