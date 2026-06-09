"""
preprocess.py
-------------
Load images from data/dataset/, apply preprocessing and augmentation,
then save ready-to-use numpy arrays.
"""

import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset')
OUT_DIR     = os.path.join(os.path.dirname(__file__), '..', 'data')
IMG_SIZE    = 64
TEST_SIZE   = 0.2
RANDOM_SEED = 42

def load_dataset():
    class_names = sorted(os.listdir(DATASET_DIR))
    X, y = [], []
    for label, class_name in enumerate(class_names):
        class_folder = os.path.join(DATASET_DIR, class_name)
        if not os.path.isdir(class_folder):
            continue
        for img_file in os.listdir(class_folder):
            if not img_file.lower().endswith(('.jpg', '.png')):
                continue
            img = cv2.imread(os.path.join(class_folder, img_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            X.append(img)
            y.append(label)
    return np.array(X, dtype='float32'), np.array(y, dtype='int32'), class_names

def preprocess():
    X, y, class_names = load_dataset()
    X = X / 255.0
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")
    np.save(os.path.join(OUT_DIR, 'X_train.npy'), X_train)
    np.save(os.path.join(OUT_DIR, 'X_test.npy'),  X_test)
    np.save(os.path.join(OUT_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(OUT_DIR, 'y_test.npy'),  y_test)
    np.save(os.path.join(OUT_DIR, 'class_names.npy'), np.array(class_names))
    print(f"Saved preprocessed arrays to {OUT_DIR}/")

def get_augmentation_generator():
    return ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=False,
        fill_mode='nearest'
    )

if __name__ == '__main__':
    preprocess()
