"""
Generate a 5-feature Emotion Classifier (RandomForest)
Matches MediaPipe feature extractor:
[mouth_ratio, left_eye, right_eye, brow_dist, lip_up]
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# SET RANDOM SEED
np.random.seed(42)

# Emotion labels
CLASSES = ["Happy", "Sad", "Angry", "Fear", "Surprise", "Neutral"]

# Number of synthetic samples per emotion
N = 1200

X = []
y = []

# GENERATE SYNTHETIC FEATURES FOR EACH EMOTION
# Each class has a "mean pattern" matching facial geometry
for cls in CLASSES:
    if cls == "Happy":
        mean = [0.10, 0.03, 0.03, 0.14, 0.02]
    elif cls == "Sad":
        mean = [0.05, 0.015, 0.015, 0.09, -0.01]
    elif cls == "Angry":
        mean = [0.04, 0.012, 0.012, 0.07, -0.015]
    elif cls == "Fear":
        mean = [0.12, 0.035, 0.035, 0.16, -0.005]
    elif cls == "Surprise":
        mean = [0.30, 0.06, 0.06, 0.18, -0.02]
    else:  # Neutral
        mean = [0.07, 0.02, 0.02, 0.12, 0.0]

    # Slight variation for realism
    cov = np.diag([0.01, 0.003, 0.003, 0.01, 0.005])

    samples = np.random.multivariate_normal(mean, cov, N)
    X.append(samples)
    y += [cls] * N

X = np.vstack(X)
y = np.array(y)

# RANDOMIZE
idx = np.arange(len(y))
np.random.shuffle(idx)
X = X[idx]
y = y[idx]

# TRAIN TEST SPLIT
X_train, X_test, Y_train, Y_test = train_test_split(X, y, 
                                                    test_size=0.15, 
                                                    random_state=42)

# RANDOM FOREST TRAINING
clf = RandomForestClassifier(n_estimators=250, random_state=42)
clf.fit(X_train, Y_train)

# CHECK ACCURACY
acc = clf.score(X_test, Y_test)
print("Synthetic classifier accuracy:", acc)

# SAVE CLASSIFIER
joblib.dump(clf, "emotion_classifier.pkl")
print("Saved classifier as emotion_classifier.pkl")
