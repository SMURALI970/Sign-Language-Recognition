import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'sign_model.h5')

def evaluate():
    X_test      = np.load(os.path.join(DATA_DIR, 'X_test.npy'))
    y_test      = np.load(os.path.join(DATA_DIR, 'y_test.npy'))
    class_names = np.load(os.path.join(DATA_DIR, 'class_names.npy'))

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}. Run train.py first.")
        return

    model  = load_model(MODEL_PATH)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    acc = np.mean(y_pred == y_test) * 100
    print(f"Test Accuracy: {acc:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix — ASL Sign Language Recognition')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    save_path = os.path.join(DATA_DIR, 'confusion_matrix.png')
    plt.savefig(save_path)
    print(f"Confusion matrix saved to {save_path}")
    plt.show()

if __name__ == '__main__':
    evaluate()