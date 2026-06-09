"""
collect_data.py
---------------
Capture hand gesture images via webcam for each ASL letter (A-Z).
Images are saved to: data/dataset/<LETTER>/

Controls:
  SPACE  - capture an image
  N      - move to next letter
  Q      - quit
"""

import cv2
import os

DATASET_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset')
IMG_SIZE    = 64
IMAGES_PER_CLASS = 200
ROI_TOP, ROI_LEFT, ROI_BOTTOM, ROI_RIGHT = 100, 400, 400, 700

LETTERS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]

def ensure_dirs():
    for letter in LETTERS:
        os.makedirs(os.path.join(DATASET_DIR, letter), exist_ok=True)

def count_existing(letter):
    folder = os.path.join(DATASET_DIR, letter)
    return len([f for f in os.listdir(folder) if f.endswith('.jpg')])

def collect():
    ensure_dirs()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return
    letter_idx = 0
    while letter_idx < len(LETTERS):
        letter = LETTERS[letter_idx]
        count  = count_existing(letter)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        cv2.rectangle(frame, (ROI_LEFT, ROI_TOP), (ROI_RIGHT, ROI_BOTTOM), (0, 255, 0), 2)
        cv2.putText(frame, f"Letter: {letter}  [{count}/{IMAGES_PER_CLASS}]",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(frame, "SPACE=capture  N=next  Q=quit",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("Data Collection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            letter_idx += 1
        elif key == ord(' '):
            roi = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
            filename = os.path.join(DATASET_DIR, letter, f"{letter}_{count + 1:04d}.jpg")
            cv2.imwrite(filename, resized)
            print(f"Saved {filename}")
            count += 1
            if count >= IMAGES_PER_CLASS:
                print(f"Done collecting for '{letter}'. Press N for next.")
    cap.release()
    cv2.destroyAllWindows()
    print("Data collection complete.")

if __name__ == '__main__':
    collect()
