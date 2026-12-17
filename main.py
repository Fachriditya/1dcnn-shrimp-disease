import os
import json
import random
import argparse

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from src.preprocessing import load_or_extract_dataset, prepare_scenario_data
from src.model import build_1d_cnn
from src.train_eval import train_and_evaluate

# ==============================================================================
# KONFIGURASI UTAMA (Ubah di sini untuk hyperparameter tuning)
# ==============================================================================
CONFIG = {
    "raw_dir": "data/raw",
    "pca_components": 32,
    "epochs": 60,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "seed": 42,
}

SCENARIOS_CONFIG = [
    {
        "id": 1,
        "slug": "skenario_1_baseline",
        "title": "Skenario 1 (Baseline: MinMaxScaler + 1D-CNN)",
        "use_pca": False,
        "imbalance": None,
    },
    {
        "id": 2,
        "slug": "skenario_2_pca",
        "title": "Skenario 2 (MinMaxScaler + PCA + 1D-CNN)",
        "use_pca": True,
        "imbalance": None,
    },
    {
        "id": 3,
        "slug": "skenario_3_smote_enn",
        "title": "Skenario 3 (MinMaxScaler + SMOTE-ENN + 1D-CNN)",
        "use_pca": False,
        "imbalance": "SMOTE-ENN",
    },
    {
        "id": 4,
        "slug": "skenario_4_ros",
        "title": "Skenario 4 (MinMaxScaler + ROS + 1D-CNN)",
        "use_pca": False,
        "imbalance": "ROS",
    },
    {
        "id": 5,
        "slug": "skenario_5_pca_smote_enn",
        "title": "Skenario 5 (MinMaxScaler + PCA + SMOTE-ENN + 1D-CNN)",
        "use_pca": True,
        "imbalance": "SMOTE-ENN",
    },
    {
        "id": 6,
        "slug": "skenario_6_pca_ros",
        "title": "Skenario 6 (MinMaxScaler + PCA + ROS + 1D-CNN)",
        "use_pca": True,
        "imbalance": "ROS",
    },
]


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def run_scenarios(selected_id: int | None = None, cfg_params: dict = CONFIG):
    seed = cfg_params["seed"]
    is_full_run = selected_id is None

    if is_full_run:
        active_scenarios = SCENARIOS_CONFIG
    else:
        active_scenarios = [s for s in SCENARIOS_CONFIG if s["id"] == selected_id]
        if not active_scenarios:
            raise ValueError(f"Skenario ID {selected_id} tidak ditemukan (pilih 1–6).")

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    X, y, class_names, dataset_meta = load_or_extract_dataset(raw_dir=cfg_params["raw_dir"])
    scenario_distributions = {}
    results = []
    best_score = -1.0
    best_artifact = None

    print("\n" + "=" * 78)
    label = "SEMUA 6 SKENARIO" if is_full_run else f"SKENARIO {selected_id} (SINGLE RUN)"
    print(f"   EKSEKUSI {label} - 1D-CNN SHRIMP DISEASE (KELOMPOK 6)")
    print("=" * 78)

    for cfg in active_scenarios:
        tf.keras.backend.clear_session()
        _set_seed(seed)

        print(f"\n[RUNNING] {cfg['title']}...")
        data_bundle = prepare_scenario_data(
            X,
            y,
            class_names=class_names,
            use_pca=cfg["use_pca"],
            imbalance_method=cfg["imbalance"],
            pca_components=cfg_params["pca_components"],
            random_state=seed,
        )

        scenario_distributions[cfg["slug"]] = {
            "train_before": data_bundle["train_dist_before"],
            "train_after": data_bundle["train_dist_after"],
            "val_samples": data_bundle["val_samples"],
            "test_samples": data_bundle["test_samples"],
            "pca_explained_var": data_bundle["pca_explained_var"],
        }

        print(f"   Train dist before: {data_bundle['train_dist_before']}")
        print(f"   Train dist after : {data_bundle['train_dist_after']}")
        if data_bundle["pca_explained_var"] is not None:
            print(
                f"   PCA Explained Var: {data_bundle['pca_explained_var']*100:.2f}% "
                f"({data_bundle['input_steps']} components)"
            )

        model = build_1d_cnn(
            input_steps=data_bundle["input_steps"],
            num_classes=len(class_names),
            learning_rate=cfg_params["learning_rate"],
        )

        metrics, trained_model = train_and_evaluate(
            model=model,
            data_bundle=data_bundle,
            class_names=class_names,
            scenario_slug=cfg["slug"],
            scenario_title=cfg["title"],
            epochs=cfg_params["epochs"],
            batch_size=cfg_params["batch_size"],
        )
        results.append(metrics)

        print(
            f"   -> Acc: {metrics['Accuracy (%)']:.2f}% | "
            f"Prec: {metrics['Precision (%)']:.2f}% | "
            f"Rec: {metrics['Recall (%)']:.2f}% | "
            f"AUC: {metrics['ROC_AUC']:.4f} | "
            f"Train: {metrics['Train_Time (s)']:.2f}s | "
            f"Test: {metrics['Test_Time (s)']:.4f}s"
        )

        composite_score = (metrics["Accuracy (%)"] / 100.0) + (0.01 * metrics["ROC_AUC"])
        if composite_score > best_score:
            best_score = composite_score
            best_artifact = {
                "model": trained_model,
                "scaler": data_bundle["scaler"],
                "pca": data_bundle["pca"],
                "class_names": class_names,
                "best_scenario": cfg["title"],
                "metrics": metrics,
            }

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 78)
    print("   RINGKASAN HASIL BENCHMARK")
    print("=" * 78)
    print(results_df.to_string(index=False))

    # Simpan artefak global hanya saat menjalankan keenam skenario penuh
    if is_full_run:
        dataset_meta["scenario_distributions"] = scenario_distributions
        with open("reports/dataset_summary.json", "w", encoding="utf-8") as f:
            json.dump(dataset_meta, f, indent=2)

        results_csv_path = "reports/benchmark_results.csv"
        results_df.to_csv(results_csv_path, index=False)

        best_model_path = "models/best_model.keras"
        preprocessor_path = "models/preprocessor.pkl"

        best_artifact["model"].save(best_model_path)
        joblib.dump(
            {
                "scaler": best_artifact["scaler"],
                "pca": best_artifact["pca"],
                "class_names": best_artifact["class_names"],
                "best_scenario": best_artifact["best_scenario"],
                "metrics": best_artifact["metrics"],
            },
            preprocessor_path,
        )

        print("\n[BEST MODEL]", best_artifact["best_scenario"])
        print(f"   -> Accuracy: {best_artifact['metrics']['Accuracy (%)']:.2f}% (Target > 85%)")
        print(f"   -> Saved to: '{best_model_path}' & '{preprocessor_path}'")
        print(f"   -> Table saved to: '{results_csv_path}'")
    else:
        print(
            "\n[INFO] Mode single-run aktif: benchmark_results.csv & best_model.keras tidak ditimpa."
        )

    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1D-CNN Shrimp Disease 6-Scenario Runner")
    parser.add_argument(
        "--scenario",
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        default=None,
        help="Jalankan hanya 1 skenario tertentu (1-6). Kosongkan untuk menjalankan semua.",
    )
    args = parser.parse_args()
    run_scenarios(selected_id=args.scenario)