import os
import sys
import cv2
import csv
import argparse
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'sign_model.h5')
DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
IMG_SIZE   = 64
CONFIDENCE_THRESHOLD = 0.6
ROI_TOP, ROI_LEFT, ROI_BOTTOM, ROI_RIGHT = 100, 400, 400, 700
SUPPORTED_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

def load_resources():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("       Run 'python src/train.py' first.")
        sys.exit(1)
    model       = load_model(MODEL_PATH)
    class_names = np.load(os.path.join(DATA_DIR, 'class_names.npy'))
    print(f"Model loaded. Classes: {list(class_names)}")
    return model, class_names

def preprocess_image(img):
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    return (resized / 255.0).reshape(1, IMG_SIZE, IMG_SIZE, 1).astype('float32')

def predict_single(model, class_names, img):
    preds      = model.predict(preprocess_image(img), verbose=0)[0]
    confidence = float(np.max(preds))
    label      = class_names[int(np.argmax(preds))]
    return label, confidence

def run_webcam(model, class_names):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        print("TIP  : Use --image or --folder mode instead.")
        sys.exit(1)
    print("Webcam started. Press Q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        roi   = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]
        label, confidence = predict_single(model, class_names, roi)
        color = (0, 255, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 165, 255)
        cv2.rectangle(frame, (ROI_LEFT, ROI_TOP), (ROI_RIGHT, ROI_BOTTOM), color, 2)
        if confidence >= CONFIDENCE_THRESHOLD:
            cv2.putText(frame, f"{label} ({confidence*100:.1f}%)",
                        (ROI_LEFT, ROI_TOP - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
        cv2.imshow("ASL Sign Language Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def run_image(model, class_names, image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"ERROR: Cannot read image: {image_path}")
        sys.exit(1)
    label, confidence = predict_single(model, class_names, img)
    print(f"\n  File       : {os.path.basename(image_path)}")
    print(f"  Prediction : {label}")
    print(f"  Confidence : {confidence*100:.2f}%")
    display = cv2.resize(img, (400, 400))
    color   = (0, 255, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 165, 255)
    cv2.putText(display, f"{label} ({confidence*100:.1f}%)",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)
    cv2.imshow(f"Prediction: {label}", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_folder(model, class_names, folder_path):
    if not os.path.isdir(folder_path):
        print(f"ERROR: Folder not found: {folder_path}")
        sys.exit(1)
    images = [f for f in os.listdir(folder_path)
              if f.lower().endswith(SUPPORTED_EXTS)]
    if not images:
        print(f"No images found in {folder_path}")
        sys.exit(1)
    print(f"\nFound {len(images)} images in '{folder_path}'")
    print("-" * 50)
    results = []
    for fname in sorted(images):
        img = cv2.imread(os.path.join(folder_path, fname))
        if img is None:
            continue
        label, confidence = predict_single(model, class_names, img)
        status = "✓" if confidence >= CONFIDENCE_THRESHOLD else "?"
        print(f"  {status}  {fname:<30} → {label} ({confidence*100:.1f}%)")
        results.append({
            'file': fname, 'prediction': label,
            'confidence': f"{confidence*100:.2f}%",
            'status': 'high' if confidence >= CONFIDENCE_THRESHOLD else 'low'
        })
    csv_path = os.path.join(folder_path, 'predictions.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['file','prediction','confidence','status'])
        writer.writeheader()
        writer.writerows(results)
    print("-" * 50)
    print(f"  Results saved to {csv_path}")

def main():
    parser = argparse.ArgumentParser(description="ASL Sign Language Recognition")
    parser.add_argument('--image',  type=str, default=None)
    parser.add_argument('--folder', type=str, default=None)
    args = parser.parse_args()
    model, class_names = load_resources()
    if args.folder:
        run_folder(model, class_names, args.folder)
    elif args.image:
        run_image(model, class_names, args.image)
    else:
        run_webcam(model, class_names)

if __name__ == '__main__':
    main()