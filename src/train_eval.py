import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras import callbacks
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize


def train_and_evaluate(
    model,
    data_bundle: dict,
    class_names: list,
    scenario_slug: str,
    scenario_title: str,
    epochs: int = 60,
    batch_size: int = 32,
    figures_dir: str = "reports/figures",
):
    os.makedirs(figures_dir, exist_ok=True)

    X_train = data_bundle["X_train"]
    y_train = data_bundle["y_train"]
    X_val = data_bundle["X_val"]
    y_val = data_bundle["y_val"]
    X_test = data_bundle["X_test"]
    y_test = data_bundle["y_test"]

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=12, restore_best_weights=True, verbose=0
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=0
        ),
    ]

    # 1. Pengukuran Waktu Training
    t_train_start = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        shuffle=True,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cb_list,
        verbose=0,
    )
    train_time_sec = time.perf_counter() - t_train_start

    # 2. Pengukuran Waktu Testing
    t_test_start = time.perf_counter()
    y_prob = model.predict(X_test, verbose=0)
    test_time_sec = time.perf_counter() - t_test_start

    y_pred = np.argmax(y_prob, axis=1)

    # 3. Kalkulasi Metrik Evaluasi Wajib UAS
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")

    # 4. Plot Learning Curve (Loss & Accuracy)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["accuracy"], label="Train Acc")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc")
    axes[0].set_title(f"Accuracy - {scenario_slug}")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title(f"Loss - {scenario_slug}")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, f"{scenario_slug}_history.png"), dpi=150)
    plt.close()

    # 5. Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix - {scenario_title}\nAcc: {acc*100:.2f}% | AUC: {roc_auc:.4f}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, f"{scenario_slug}_cm.png"), dpi=150)
    plt.close()

    # 6. Plot Multi-Class ROC Curve
    y_test_bin = label_binarize(y_test, classes=list(range(len(class_names))))
    plt.figure(figsize=(6.5, 5))
    for i, cname in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        class_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=1.8, label=f"{cname} (AUC = {class_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.title(f"ROC Curve - {scenario_title}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, f"{scenario_slug}_roc.png"), dpi=150)
    plt.close()

    pca_var_pct = (
        round(data_bundle["pca_explained_var"] * 100, 2)
        if data_bundle["pca_explained_var"] is not None
        else "-"
    )

    metrics_dict = {
        "Skenario": scenario_title,
        "Train_Samples": data_bundle["train_samples_after"],
        "Val_Samples": data_bundle["val_samples"],
        "Test_Samples": data_bundle["test_samples"],
        "Input_Features": data_bundle["input_steps"],
        "PCA_Var (%)": pca_var_pct,
        "Epochs_Run": len(history.history["loss"]),
        "Accuracy (%)": round(acc * 100, 2),
        "Precision (%)": round(prec * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "F1_Score (%)": round(f1 * 100, 2),
        "ROC_AUC": round(roc_auc, 4),
        "Train_Time (s)": round(train_time_sec, 4),
        "Test_Time (s)": round(test_time_sec, 4),
    }

    return metrics_dict, model