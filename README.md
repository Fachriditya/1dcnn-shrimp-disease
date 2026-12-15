# UAS Praktikum Machine Learning — Klasifikasi 1D-CNN (Kelompok 6)

Implementasi pipeline eksperimen **1D Convolutional Neural Network (1D-CNN)** dengan kombinasi ekstraksi fitur **PCA** dan penanganan *imbalanced data* (**SMOTE** & **Random Over-Sampling / ROS**) serta antarmuka prediksi berbasis **Streamlit**.

## Anggota Kelompok 6
* **Keisha Rafa Nabila** (434241073)
* **Muhammad Fachriditya** (434241081)

---

## 1. Spesifikasi Eksperimen (Bagian II)
* **Dataset:** [Mendeley Dataset (`jhrtdj9txm/2`)](https://data.mendeley.com/datasets/jhrtdj9txm/2)
* **Data Splitting:** 80% Training : 20% Testing (`stratify=y`)
* **Target Performa:** Akurasi minimal > 85%
* **Arsitektur Utama:** 2 Blok `Conv1D` (`BatchNormalization` + `MaxPooling1D` + `Dropout`) $\rightarrow$ `GlobalAveragePooling1D` $\rightarrow$ `Dense` + `Dropout` $\rightarrow$ `Softmax`
* **Skenario Eksperimen (Wajib):**
  1. **Skenario 1 (Baseline):** Missing Value $\rightarrow$ MinMaxScaler $\rightarrow$ 1D-CNN
  2. **Skenario 2 (Ekstraksi Fitur):** Missing Value $\rightarrow$ MinMaxScaler $\rightarrow$ PCA $\rightarrow$ 1D-CNN
  3. **Skenario 3 (Imbalanced 1):** Missing Value $\rightarrow$ MinMaxScaler $\rightarrow$ SMOTE $\rightarrow$ 1D-CNN
  4. **Skenario 4 (Imbalanced 2):** Missing Value $\rightarrow$ MinMaxScaler $\rightarrow$ ROS $\rightarrow$ 1D-CNN
  5. **Skenario 5 (PCA + SMOTE):** Missing Value $\rightarrow$ MinMaxScaler $\rightarrow$ PCA $\rightarrow$ SMOTE $\rightarrow$ 1D-CNN
  6. **Skenario 6 (PCA + ROS):** Missing Value $\rightarrow$ MinMaxScaler $\rightarrow$ PCA $\rightarrow$ ROS $\rightarrow$ 1D-CNN

---

## 2. Struktur Direktori Proyek

```text
uas-praktikum-ml-kel6/
├── data/
│   └── raw/                        # Tempat menaruh dataset dari Mendeley (diabaikan Git)
├── models/                         # Output model terbaik (.keras) & scaler/pca artifact (.pkl)
│   ├── best_model.keras
│   └── preprocessor.pkl
├── reports/                        # Output otomatis tabel perbandingan & grafik evaluasi
│   ├── benchmark_results.csv
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Cek missing value, split 80/20, MinMaxScaler, PCA, SMOTE, ROS
│   ├── model.py                    # Definisi arsitektur 1D-CNN (2 blok Conv1D + GAP + Softmax)
│   ├── train_eval.py               # Training, hitung waktu train/test, Accuracy, Precision, Recall, AUC
│   └── scenarios.py                # Orkestrator Skenario 1 s/d 6 & seleksi model terbaik
├── app.py                          # Antarmuka Web UI/UX menggunakan Streamlit
├── main.py                         # Entry point untuk menjalankan seluruh 6 skenario
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 3. Panduan Instalasi (Untuk Anggota Tim)

1. **Clone repository ini:**
   ```bash
   git clone <URL_REPO_GITHUB_KITA>
   cd uas-praktikum-ml-kel6
   ```

2. **Buat dan aktifkan Virtual Environment:**
   * **Linux / Ubuntu (Jika `venv` belum terpasang, jalankan `sudo apt install -y python3-venv` terlebih dahulu):**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
   * **Windows (PowerShell / CMD):**
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```

3. **Install seluruh dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Verifikasi Instalasi Library:**
   ```bash
   python -c "import tensorflow as tf, imblearn, streamlit, sklearn; print('Setup Berhasil! TF:', tf.__version__)"
   ```

5. **Siapkan Dataset:**
   * Unduh dataset dari tautan Mendeley di atas dan letakkan file dataset ke dalam folder `data/raw/`.

---

## 4. Cara Menjalankan Program & UI

### A. Menjalankan Seluruh Skenario Eksperimen (Skenario 1 – 6)
Perintah ini akan melatih seluruh skenario, mencatat waktu *training* & *testing*, menyimpan tabel perbandingan ke `reports/benchmark_results.csv`, dan mengekspor model terbaik ke `models/best_model.keras`:
```bash
python main.py
```

### B. Menjalankan Antarmuka Web (Streamlit UI/UX)
Setelah model terbaik tersimpan di `models/best_model.keras`, jalankan antarmuka web dengan perintah:
```bash
streamlit run app.py
```

---

## 5. Panduan Pengisian Modul (Workflow Tim)
* `src/preprocessing.py` $\rightarrow$ Sesuaikan nama kolom target & pembersihan *missing value* dataset.
* `src/model.py` $\rightarrow$ Sesuaikan hyperparameter (`filters`, `kernel_size`, `dropout_rate`, `learning_rate`) jika diperlukan untuk mencapai akurasi > 85%.
* `reports/benchmark_results.csv` $\rightarrow$ Gunakan hasil di file ini untuk mengisi tabel perbandingan Skenario 1–6 pada laporan PDF.