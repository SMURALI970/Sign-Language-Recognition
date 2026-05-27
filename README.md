# Sign-Language-Recognition
# Sign Language Recognition using CNN & OpenCV

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

A real-time hand gesture recognition system that classifies American Sign Language (ASL) alphabets (A–Z) using a Convolutional Neural Network (CNN) and OpenCV. Developed as an academic group project to improve accessibility for the hearing and speech-impaired community.

---

## Demo

> Point your hand at the webcam — the model predicts the letter in real time.

```
[ Webcam Feed ]  →  [ Hand ROI Detection ]  →  [ CNN Inference ]  →  [ Letter Overlay ]
```

---

## Features

- Real-time hand gesture detection via webcam using OpenCV
- CNN trained on 26 ASL alphabet classes (A–Z)
- Data augmentation for improved model generalization
- Confusion matrix and accuracy evaluation
- Lightweight model saved as `.h5` for fast inference

---

## Project Structure

```
sign-language-recognition/
├── data/
│   └── dataset/             # Training images (26 class folders)
├── src/
│   ├── collect_data.py      # Capture hand gesture images via webcam
│   ├── preprocess.py        # Image resizing, normalization, augmentation
│   ├── train.py             # Build and train the CNN model
│   ├── evaluate.py          # Accuracy, confusion matrix, classification report
│   └── inference.py         # Real-time webcam prediction
├── model/
│   └── sign_model.h5        # Saved trained model (generated after training)
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/sign-language-recognition.git
cd sign-language-recognition
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

**Option A — Use a public dataset**

Download the [ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) from Kaggle and extract it into `data/dataset/`.

**Option B — Capture your own**

```bash
python src/collect_data.py
```

Follow the on-screen prompts. Press `SPACE` to capture images for each letter, `Q` to move to the next.

### 4. Train the model

```bash
python src/train.py
```

The trained model will be saved to `model/sign_model.h5`.

### 5. Evaluate

```bash
python src/evaluate.py
```

Outputs accuracy, per-class precision/recall, and a confusion matrix plot.

### 6. Run real-time inference

```bash
python src/inference.py
```

Show your hand in the green box on the webcam feed. Press `Q` to quit.

---

## Model Architecture

```
Input (64x64 grayscale)
  └── Conv2D (32 filters, 3x3, ReLU)
      └── MaxPooling2D (2x2)
          └── Conv2D (64 filters, 3x3, ReLU)
              └── MaxPooling2D (2x2)
                  └── Conv2D (128 filters, 3x3, ReLU)
                      └── MaxPooling2D (2x2)
                          └── Flatten
                              └── Dropout (0.5)
                                  └── Dense (256, ReLU)
                                      └── Dense (26, Softmax)
```

- Optimizer: Adam
- Loss: Categorical Crossentropy
- Epochs: 20
- Batch size: 32

---

## Results

| Metric | Value |
|---|---|
| Training Accuracy | ~98% |
| Validation Accuracy | ~94% |
| Dataset size | ~87,000 images |
| Classes | 26 (A–Z) |

> Results may vary based on dataset and hardware.

---

## Requirements

```
opencv-python
numpy
tensorflow
matplotlib
scikit-learn
```

Install all with:

```bash
pip install -r requirements.txt
```

---

## Team

Built as a group academic project.

| Name | Role |
|---|---|
| Your Name | CNN model, training pipeline |
| Teammate 2 | Data collection, preprocessing |
| Teammate 3 | Real-time inference, evaluation |

---

## Acknowledgements

- [ASL Alphabet Dataset — Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- [TensorFlow / Keras Documentation](https://www.tensorflow.org/)
- [OpenCV Documentation](https://docs.opencv.org/)

---

## License

This project is licensed under the [MIT License](LICENSE).
