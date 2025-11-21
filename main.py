"""
Smart Mirror - MediaPipe + Emotion Classifier (UI style 1)
- Uses MediaPipe Face Mesh for landmark detection
- Extracts geometric features (mouth, eyebrows, eyes)
- Feeds features to pretrained classifier if exists:
    classifier/emotion_classifier.pkl
- If classifier missing, uses rule-based fallback classifier
- Tkinter GUI shows mirrored camera, emoji, emotion, and advice
"""

import os
import time
import math
import cv2
import numpy as np
import mediapipe as mp
import threading
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

# try to import joblib (scikit-learn serialization)
try:
    import joblib
    HAS_JOBLIB = True
except Exception:
    HAS_JOBLIB = False

# ---------- Config ----------
CLASSIFIER_PATH = "classifier/emotion_classifier.pkl"
CAMERA_INDEX = 0
SMOOTHING_ALPHA = 0.6   # exponential smoothing for stable output
# Emotion set A
EMOTIONS = ["Happy", "Sad", "Angry", "Fear", "Surprise", "Neutral"]

ADVICE_MAP = {
    "Happy": "Nice! Keep that energy :)",
    "Sad": "It's okay to feel sad. Consider a short break or talk to someone.",
    "Angry": "Try a deep breathing exercise — inhale 4s, hold 4s, exhale 6s.",
    "Fear": "Ground yourself. Name 3 things you can see.",
    "Surprise": "Take a moment to process what surprised you.",
    "Neutral": "You're steady. Keep your routine and take care."
}
EMOJI_MAP = {
    "Happy":"😄","Sad":"😢","Angry":"😠","Fear":"😨","Surprise":"😲","Neutral":"😐"
}
# ----------------------------

# ---------- MediaPipe setup ----------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
# ---------- helper functions ----------

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def normalized_landmarks_to_xy(landmarks, w, h):
    # returns list of (x,y) in pixel coords
    return [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

def extract_features(landmarks_xy):
    """
    landmarks_xy: list of (x,y) for 468 points (MediaPipe FaceMesh order)
    Returns feature vector (numpy array).
    We'll compute:
      - mouth_open (ratio)
      - lip_width_to_height
      - left_eye_open, right_eye_open
      - brow_distance (eyebrow inner points)
      - mouth_asymmetry
      - lip_corner_upness
    Indices: using FaceMesh landmark indices (see MediaPipe docs).
    """
    # important indices (MediaPipe FaceMesh)
    # mouth: upper lip 13, lower lip 14 approximate central (use landmarks around 13/14)
    # We'll use more stable indices for lips/eyes:
    # Lips: top=13, bottom=14, left corner=61, right corner=291
    # Eyes: left top=159, left bottom=145, right top=386, right bottom=374
    # Eyebrows: left inner=70, right inner=300
    try:
        # safe-get
        def g(i): return landmarks_xy[i]
        # mouth
        top_lip = g(13); bot_lip = g(14)
        left_corner = g(61); right_corner = g(291)
        mouth_height = dist(top_lip, bot_lip)
        mouth_width = dist(left_corner, right_corner) + 1e-6
        mouth_ratio = mouth_height / mouth_width
        # eyes openness
        l_eye_top = g(159); l_eye_bot = g(145)
        r_eye_top = g(386); r_eye_bot = g(374)
        left_eye_open = dist(l_eye_top, l_eye_bot)
        right_eye_open = dist(r_eye_top, r_eye_bot)
        # normalize by face width (distance between two temples)
        left_temple = g(234); right_temple = g(454)
        face_width = dist(left_temple, right_temple) + 1e-6
        # eyebrow inner distance
        brow_left = g(70); brow_right = g(300)
        brow_distance = dist(brow_left, brow_right) / face_width
        # mouth asymmetry: vertical distance of corners relative to center
        top_center = ((top_lip[0]+bot_lip[0])//2, (top_lip[1]+bot_lip[1])//2)
        asym_left = abs((left_corner[1] - top_center[1]))/face_width
        asym_right = abs((right_corner[1] - top_center[1]))/face_width
        mouth_asym = asym_left - asym_right
        # lip corner upness (smile measure): compare corner y to center y (smaller y = up on image)
        lip_upness = ( (top_center[1] - left_corner[1]) + (top_center[1] - right_corner[1]) )/(2*face_width)
        # eye openness normalized
        left_eye_open_n = left_eye_open/face_width
        right_eye_open_n = right_eye_open/face_width

        # assemble features
        feats = np.array([
            mouth_ratio,
            mouth_width/face_width,
            left_eye_open_n,
            right_eye_open_n,
            brow_distance,
            mouth_asym,
            lip_upness
        ], dtype=np.float32)
        # add some derived features
        feats = np.concatenate([feats, np.array([feats[0]/(feats[2]+1e-6), feats[0]/(feats[3]+1e-6)])])
        return feats
    except Exception:
        # fallback zeros
        return np.zeros(9, dtype=np.float32)

# ---------- Classifier loader / fallback ----------
class EmotionDetector:
    def __init__(self, path=CLASSIFIER_PATH):
        self.model = None
        self.labels = EMOTIONS
        # try to load real classifier
        if os.path.exists(path) and HAS_JOBLIB:
            try:
                self.model = joblib.load(path)
                print("Loaded classifier:", path)
            except Exception as e:
                print("Failed loading classifier:", e)
                self.model = None
        else:
            if os.path.exists(path) and not HAS_JOBLIB:
                print("Classifier exists but joblib not available. Install scikit-learn/joblib to use it.")
            else:
                print("No classifier found; using fallback rule-based detector.")
        # smoothing
        self.last_emotion = "Neutral"
        self.smoothed_scores = {lab:0.0 for lab in self.labels}

    def predict(self, features):
        # If we have a sklearn-style model, use it
        if self.model is not None:
            try:
                proba = self.model.predict_proba(features.reshape(1,-1))[0]
                # convert to dict
                out = {lab: float(proba[i]) if i < len(proba) else 0.0 for i,lab in enumerate(self.labels)}
                # smoothing
                for k in out:
                    self.smoothed_scores[k] = SMOOTHING_ALPHA * out[k] + (1-SMOOTHING_ALPHA)*self.smoothed_scores.get(k,0.0)
                # choose argmax
                best = max(self.smoothed_scores.items(), key=lambda x: x[1])[0]
                return best, self.smoothed_scores
            except Exception as e:
                print("Model predict error:", e)
                # fall through to fallback
        # FALLBACK deterministic rule-based classifier on features
        # features layout: [mouth_ratio, mouth_width_norm, left_eye_open, right_eye_open, brow_dist_norm, mouth_asym, lip_upness, derived1, derived2]
        f = features
        mouth_ratio = f[0]
        left_eye = f[2]; right_eye = f[3]
        brow = f[4]; lip_upness = f[6]
        # heuristics:
        scores = {lab:0.0 for lab in self.labels}
        # Surprise: huge mouth open + eyes wide
        if mouth_ratio > 0.28 and (left_eye > 0.035 or right_eye > 0.035):
            scores["Surprise"] += 0.9
        # Happy: lips upness positive and mouth width moderate
        if lip_upness > 0.005 and mouth_ratio < 0.25:
            scores["Happy"] += 0.7
            if mouth_ratio > 0.12:
                scores["Happy"] += 0.15
        # Sad: mouth corners down (lip_upness negative) and eyebrows closer
        if lip_upness < -0.005:
            scores["Sad"] += 0.7
        if brow < 0.12:
            scores["Sad"] += 0.1
        # Angry: eyebrows close together and eyes narrow
        if brow < 0.09 and (left_eye < 0.02 and right_eye < 0.02):
            scores["Angry"] += 0.9
        # Fear: mouth small open + wide eyes + brows up
        if mouth_ratio > 0.12 and (left_eye > 0.03 or right_eye > 0.03) and brow > 0.15:
            scores["Fear"] += 0.8
        # Neutral fallback
        if max(scores.values()) < 0.2:
            scores["Neutral"] = 0.9
        # normalization
        total = sum(scores.values())+1e-6
        for k in scores:
            scores[k] = scores[k]/total
            # smoothing
            self.smoothed_scores[k] = SMOOTHING_ALPHA * scores[k] + (1-SMOOTHING_ALPHA)*self.smoothed_scores.get(k,0.0)
        best = max(self.smoothed_scores.items(), key=lambda x: x[1])[0]
        return best, self.smoothed_scores

# ---------- GUI App ----------
class SmartMirrorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Mirror — MediaPipe Emotion")
        self.root.configure(bg="black")
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        # GUI layout
        self.video_panel = tk.Label(self.root, bg="black")
        self.video_panel.pack(side="left", padx=10, pady=10)
        self.info_frame = tk.Frame(self.root, bg="#111", width=320)
        self.info_frame.pack(side="right", fill="y")
        self.emoji_label = tk.Label(self.info_frame, text="🙂", font=("Segoe UI Emoji", 72), bg="#111", fg="white")
        self.emoji_label.pack(pady=(40,10))
        self.emotion_text = tk.Label(self.info_frame, text="Emotion: ---", font=("Helvetica", 18), bg="#111", fg="white")
        self.emotion_text.pack(pady=6)
        self.mood_text = tk.Label(self.info_frame, text="Mood: ---", font=("Helvetica", 16), bg="#111", fg="#ddd")
        self.mood_text.pack(pady=6)
        self.advice_label = tk.Label(self.info_frame, text="Advice will appear here.", wraplength=260, justify="center", font=("Helvetica", 14), bg="#111", fg="#9cd")
        self.advice_label.pack(pady=(20,10), padx=10)
        self.settings_btn = ttk.Button(self.info_frame, text="Settings", command=self.open_settings)
        self.settings_btn.pack(side="bottom", pady=20)
        # Detector
        self.detector = EmotionDetector()
        self.last_seen_face = 0
        self.no_face_timeout = 4.0
        self.running = True
        # start loop
        self.update_loop()

    def open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        ttk.Label(win, text="Settings (example)").pack(pady=10)
        ttk.Label(win, text="Smoothing alpha:").pack()
        val = tk.DoubleVar(value=SMOOTHING_ALPHA)
        ttk.Scale(win, from_=0.0, to=0.99, orient="horizontal", variable=val).pack()
        ttk.Button(win, text="Close", command=win.destroy).pack(pady=10)

    def update_loop(self):
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(20, self.update_loop)
            return
        frame = cv2.flip(frame, 1)  # mirror
        h, w = frame.shape[:2]
        # MediaPipe expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        if results.multi_face_landmarks:
            # take first face
            face_landmarks = results.multi_face_landmarks[0]
            lm_xy = normalized_landmarks_to_xy(face_landmarks.landmark, w, h)
            feats = extract_features(lm_xy)
            emotion, scores = self.detector.predict(feats)
            emoji = EMOJI_MAP.get(emotion, "🙂")
            advice = ADVICE_MAP.get(emotion, "")
            # draw landmarks (optional)
            for (x,y) in lm_xy:
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(frame, (x,y), 1, (0,255,0), -1)
            # overlay bounding box around main facial area (approx)
            xs = [p[0] for p in lm_xy]; ys = [p[1] for p in lm_xy]
            x1, x2 = max(min(xs)-10,0), min(max(xs)+10,w)
            y1, y2 = max(min(ys)-10,0), min(max(ys)+10,h)
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,200,0), 2)
            cv2.putText(frame, f"{emotion}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            # update GUI panel
            self.emoji_label.config(text=emoji)
            self.emotion_text.config(text=f"Emotion: {emotion}")
            self.mood_text.config(text=f"Mood: {emotion}")
            self.advice_label.config(text=advice)
            self.last_seen_face = time.time()
            show_overlay = True
        else:
            # no face: show mirror-only if no face for some seconds
            elapsed = time.time() - self.last_seen_face
            show_overlay = False if elapsed > self.no_face_timeout else True
            if not show_overlay:
                # clear overlays
                self.emoji_label.config(text="")
                self.emotion_text.config(text="")
                self.mood_text.config(text="")
                self.advice_label.config(text="")
        # display frame in Tkinter
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        im_pil = Image.fromarray(img).resize((640,480))
        imgtk = ImageTk.PhotoImage(image=im_pil)
        self.video_panel.imgtk = imgtk
        self.video_panel.config(image=imgtk)
        if self.running:
            self.root.after(25, self.update_loop)

    def stop(self):
        self.running = False
        try:
            self.cap.release()
        except:
            pass
        self.root.quit()

# ---------- main ----------
def main():
    root = tk.Tk()
    app = SmartMirrorApp(root)
    def on_closing():
        app.stop()
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
