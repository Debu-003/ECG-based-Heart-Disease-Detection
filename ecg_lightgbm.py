import os
import numpy as np
import cv2
import joblib
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from concurrent.futures import ThreadPoolExecutor
import warnings
warnings.filterwarnings('ignore')

# Constants
DATASET_PATH = "ecg"
CLASSES = ["Normal", "Abnormal", "Miocardial  Infarction"]
IMAGE_SIZE = (128, 128)

# Feature extraction using HOG
def extract_features(image_path):
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        
        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)  # Faster resizing
        img = cv2.equalizeHist(img)  # Enhances contrast
        img = img.astype(np.float32) / 255.0

        # Extract HOG features (optimized for speed)
        features, _ = hog(img, orientations=8,
                         pixels_per_cell=(16, 16),
                         cells_per_block=(2, 2),
                         block_norm='L2-Hys',
                         feature_vector=True,
                         visualize=True)
        return features
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        return None

# Parallel processing for dataset loading
def process_image(args):
    img_path, label = args
    features = extract_features(img_path)
    return (features, label) if features is not None else None

def load_dataset():
    X, y = [], []
    min_samples = float('inf')
    
    # First pass: Find minimum class size
    print("Analyzing dataset structure...")
    for class_name in CLASSES:
        class_path = os.path.join(DATASET_PATH, class_name)
        if os.path.isdir(class_path):
            count = len([f for f in os.listdir(class_path) if f.endswith(('.jpg', '.png'))])
            min_samples = min(min_samples, count)
            print(f"Found {count} images in class {class_name}")

    print(f"\nBalancing dataset to {min_samples} samples per class...")

    # Second pass: Parallel processing for feature extraction
    with ThreadPoolExecutor(max_workers=6) as executor:  # Increased threads for speed
        for label, class_name in enumerate(CLASSES):
            class_path = os.path.join(DATASET_PATH, class_name)
            if os.path.isdir(class_path):
                image_files = [f for f in os.listdir(class_path) 
                               if f.endswith(('.jpg', '.png'))][:min_samples]
                args = [(os.path.join(class_path, img), label) for img in image_files]
                results = list(executor.map(process_image, args))
                
                valid_results = [r for r in results if r is not None]
                X.extend([f for f, _ in valid_results])
                y.extend([l for _, l in valid_results])
                print(f"Processed {len(valid_results)} images for class {class_name}")

    return shuffle(np.array(X), np.array(y), random_state=42)

print("Loading and preprocessing dataset...")
X, y = load_dataset()

print("\nScaling features...")
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split dataset
print("Splitting dataset into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train LightGBM
print("\nTraining LightGBM classifier...")
lgbm = lgb.LGBMClassifier(
    n_estimators=150,  # Reduced from 200 to speed up training
    learning_rate=0.07,  # Slightly increased for faster convergence
    max_depth=8,  # Reduced for efficiency
    num_leaves=20,  # Reduced to avoid overfitting
    class_weight='balanced',
    random_state=42,
    verbose=-1  # Fix for verbose error
)

lgbm.fit(X_train, y_train, eval_set=[(X_test, y_test)], eval_metric="logloss")

# Evaluate LightGBM
lgbm_preds = lgbm.predict(X_test)
lgbm_acc = accuracy_score(y_test, lgbm_preds)
print(f"LightGBM Accuracy: {lgbm_acc:.2f}")

# Print detailed classification report
print("\nDetailed Classification Report:")
print(classification_report(y_test, lgbm_preds, target_names=CLASSES, zero_division=0))

# Save the model
print("\nSaving model...")
joblib.dump(lgbm, "lightforest_model.pkl")
print("Model saved as 'lightforest_model.pkl'")
