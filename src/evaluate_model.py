import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
import os
import seaborn as sns
import matplotlib.pyplot as plt
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_PATH, DATASET_PATH


def evaluate_model():
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), DATASET_PATH)
    if not os.path.exists(dataset_path):
        print("Dataset not found.")
        return

    df = pd.read_csv(dataset_path)
    X = df.drop('label', axis=1).values
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if not os.path.exists(MODEL_PATH):
        print("Model not found.")
        return

    model = joblib.load(MODEL_PATH)
    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred, target_names=['Normal', 'Fall']))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    precision, recall, fscore, _ = precision_recall_fscore_support(
        y_test, y_pred, average='binary', pos_label=1
    )

    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1 Score: {fscore:.3f}")


if __name__ == "__main__":
    evaluate_model()