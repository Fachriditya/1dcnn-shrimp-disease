import os
import re
from collections import Counter

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE, RandomOverSampler

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
EXPECTED_CLASSES = {"Healthy", "BG", "WSSV", "BG_WSSV"}


def clean_class_name(folder_name: str) -> str:
    """Menghapus prefix nomor folder, mis. '1. Healthy' -> 'Healthy'."""
    return re.sub(r"^\d+\.\s*", "", folder_name).strip()


def extract_single_image_features(image_input) -> np.ndarray:
    """
    Mengekstrak 118 fitur numerik 1D dari 1 citra udang:
    - 96 fitur: HSV Normalized Histogram (32 bins H, 32 bins S, 32 bins V)
    - 12 fitur: Mean & Std pada kanal RGB (6) dan HSV (6)
    - 10 fitur: GLCM Texture (contrast, dissimilarity, homogeneity, energy, correlation) pada jarak 1 & 3

    Menerima path file (str), bytes (upload Streamlit), atau ndarray BGR.
    """
    if isinstance(image_input, (bytes, bytearray)):
        np_arr = np.frombuffer(image_input, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    elif isinstance(image_input, np.ndarray):
        img_bgr = image_input
    else:
        img_bgr = cv2.imread(str(image_input), cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise ValueError(f"Gagal membaca citra dari input: {image_input}")

    img_bgr = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. HSV Histogram (32 bins per channel = 96 fitur)
    hist_h = cv2.calcHist([img_hsv], [0], None, [32], [0, 180]).flatten()
    hist_s = cv2.calcHist([img_hsv], [1], None, [32], [0, 256]).flatten()
    hist_v = cv2.calcHist([img_hsv], [2], None, [32], [0, 256]).flatten()

    hist_h /= hist_h.sum() + 1e-7
    hist_s /= hist_s.sum() + 1e-7
    hist_v /= hist_v.sum() + 1e-7

    # 2. Color Moments: Mean & Std RGB & HSV (12 fitur)
    rgb_mean, rgb_std = cv2.meanStdDev(img_rgb)
    hsv_mean, hsv_std = cv2.meanStdDev(img_hsv)
    color_moments = np.concatenate([
        rgb_mean.flatten(),
        rgb_std.flatten(),
        hsv_mean.flatten(),
        hsv_std.flatten(),
    ])

    # 3. GLCM Texture (quantized 32 levels -> 2 distances x 5 props = 10 fitur)
    gray_quantized = (img_gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_quantized,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_props = []
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        vals = graycoprops(glcm, prop)
        glcm_props.extend(vals.mean(axis=1))

    features = np.concatenate([hist_h, hist_s, hist_v, color_moments, np.array(glcm_props)])
    return features.astype(np.float32)


def _discover_raw_class_folders(raw_dir: str) -> dict:
    """
    Memindai folder kelas citra asli di dalam data/raw/.
    Otomatis mengecualikan folder '__MACOSX', folder 'Annotated...', dan file '._*'.
    """
    class_files = {}
    for root, dirs, files in os.walk(raw_dir):
        # Pangkas traversal agar tidak masuk ke __MACOSX maupun Annotated Diseased Shrimp Images
        dirs[:] = sorted([
            d for d in dirs
            if d != "__MACOSX" and "annotated" not in d.lower()
        ])

        img_files = [
            os.path.join(root, f)
            for f in sorted(files)
            if not f.startswith("._") and f.lower().endswith(VALID_EXTENSIONS)
        ]
        if img_files:
            raw_folder = os.path.basename(root)
            cname = clean_class_name(raw_folder)
            class_files.setdefault(cname, []).extend(img_files)

    if not class_files:
        raise FileNotFoundError(
            f"Tidak ada citra ditemukan di '{raw_dir}' setelah mengecualikan __MACOSX & Annotated."
        )

    unexpected = set(class_files.keys()) - EXPECTED_CLASSES
    if unexpected:
        print(f"[WARN] Ditemukan folder kelas di luar daftar standar {sorted(EXPECTED_CLASSES)}: {sorted(unexpected)}")

    return dict(sorted(class_files.items()))


def load_or_extract_dataset(
    raw_dir: str = "data/raw",
    cache_csv: str = "data/cleaned/extracted_features.csv",
    force_reextract: bool = False,
):
    """Memuat cache fitur dari data/cleaned/ atau mengekstrak ulang dari Raw Images."""
    os.makedirs(os.path.dirname(cache_csv), exist_ok=True)
    skipped_files = []

    if os.path.exists(cache_csv) and not force_reextract:
        print(f"[INFO] Memuat cache fitur dari '{cache_csv}'...")
        df = pd.read_csv(cache_csv)
    else:
        print(f"[INFO] Memindai Raw Images di '{raw_dir}' (skip __MACOSX & Annotated)...")
        class_files = _discover_raw_class_folders(raw_dir)

        rows = []
        feature_cols = [f"feat_{i}" for i in range(118)]
        for class_name, paths in class_files.items():
            print(f"  -> Mengekstrak kelas '{class_name}': {len(paths)} citra...")
            for p in paths:
                try:
                    feats = extract_single_image_features(p)
                    row = dict(zip(feature_cols, feats))
                    row["label"] = class_name
                    rows.append(row)
                except ValueError as err:
                    skipped_files.append(p)
                    print(f"     [SKIP] File korup/tidak terbaca: {err}")

        df = pd.DataFrame(rows)
        df.to_csv(cache_csv, index=False)
        print(f"[INFO] Ekstraksi selesai & tersimpan ke '{cache_csv}' (Shape: {df.shape})")

    # Cek & tangani missing/inf value
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    missing_before = int(df.isnull().sum().sum())
    if missing_before > 0:
        num_cols = df.columns.drop("label")
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    missing_after = int(df.isnull().sum().sum())

    class_names = sorted(df["label"].unique().tolist())
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}

    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].map(label_to_idx).values.astype(np.int32)

    class_counts = df["label"].value_counts().sort_index().to_dict()
    print(f"[CHECK] Missing Value sebelum: {missing_before} | sesudah: {missing_after}")
    print(f"[CHECK] Distribusi Kelas Asli ({len(df)} total): {class_counts}")
    if skipped_files:
        print(f"[CHECK] Total file di-skip: {len(skipped_files)}")

    return X, y, class_names, {
        "total_samples": int(len(df)),
        "num_features": int(X.shape[1]),
        "skipped_corrupt_files": skipped_files,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "class_distribution_raw": {k: int(v) for k, v in class_counts.items()},
        "class_mapping": label_to_idx,
    }


def _fmt_dist(y_arr: np.ndarray, class_names: list) -> dict:
    cnt = Counter(int(v) for v in y_arr)
    return {class_names[k]: int(cnt.get(k, 0)) for k in range(len(class_names))}


def prepare_scenario_data(
    X: np.ndarray,
    y: np.ndarray,
    class_names: list,
    use_pca: bool = False,
    imbalance_method: str | None = None,  # None | "SMOTE-ENN" | "ROS"
    pca_components: int = 32,
    val_ratio_of_train: float = 0.15,
    random_state: int = 42,
):
    """
    Pipeline anti-leakage:
    1. Split 80% Train Full : 20% Test (stratified)
    2. Split Train Full -> Sub-train (85%) : Validation (15%) (stratified, SEBELUM resampling)
    3. Fit MinMaxScaler hanya pada Sub-train
    4. Fit PCA opsional hanya pada Sub-train
    5. Fit SMOTE-ENN / ROS opsional hanya pada Sub-train
    6. Validation & Test tetap 100% data asli tanpa oversampling
    """
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    X_subtrain, X_val, y_subtrain, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_ratio_of_train,
        random_state=random_state,
        stratify=y_train_full,
    )

    train_dist_before = _fmt_dist(y_subtrain, class_names)

    # 1. MinMaxScaler
    scaler = MinMaxScaler()
    X_subtrain_proc = scaler.fit_transform(X_subtrain)
    X_val_proc = scaler.transform(X_val)
    X_test_proc = scaler.transform(X_test)

    # 2. PCA (Opsional)
    pca = None
    pca_explained_var = None
    if use_pca:
        n_comp = min(pca_components, X_subtrain_proc.shape[0], X_subtrain_proc.shape[1])
        pca = PCA(n_components=n_comp, random_state=random_state)
        X_subtrain_proc = pca.fit_transform(X_subtrain_proc)
        X_val_proc = pca.transform(X_val_proc)
        X_test_proc = pca.transform(X_test_proc)
        pca_explained_var = float(pca.explained_variance_ratio_.sum())

    # 3. Resampling hanya pada Sub-train
    if imbalance_method == "SMOTE-ENN":
        sampler = SMOTEENN(
            smote=SMOTE(k_neighbors=3, random_state=random_state),
            random_state=random_state,
        )
        X_subtrain_proc, y_subtrain = sampler.fit_resample(X_subtrain_proc, y_subtrain)
    elif imbalance_method == "ROS":
        sampler = RandomOverSampler(random_state=random_state)
        X_subtrain_proc, y_subtrain = sampler.fit_resample(X_subtrain_proc, y_subtrain)

    train_dist_after = _fmt_dist(y_subtrain, class_names)

    # 4. Reshape ke 3D untuk Conv1D: (samples, steps, 1)
    return {
        "X_train": np.expand_dims(X_subtrain_proc, axis=-1),
        "y_train": y_subtrain,
        "X_val": np.expand_dims(X_val_proc, axis=-1),
        "y_val": y_val,
        "X_test": np.expand_dims(X_test_proc, axis=-1),
        "y_test": y_test,
        "scaler": scaler,
        "pca": pca,
        "pca_explained_var": pca_explained_var,
        "train_dist_before": train_dist_before,
        "train_dist_after": train_dist_after,
        "train_samples_after": int(len(y_subtrain)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "input_steps": int(X_subtrain_proc.shape[1]),
    }