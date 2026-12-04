# Dashboard Peramalan Volatilitas IHSG

Aplikasi Streamlit untuk meramal volatilitas harian IHSG dengan model final penelitian,
EGARCH(1,1) Student-t (M4), beserta lima model pembanding (M1 sampai M6).
Projek Sains Data Kelompok 1, Program Studi Sains Data ITERA.

## Isi folder

| Berkas | Fungsi |
|---|---|
| `app.py` | Antarmuka dashboard (Streamlit) |
| `model.py` | Fungsi data dan model: unduh data, pembersihan, return, estimasi, ramalan, VaR, kurva dampak berita |
| `results/` | Tabel hasil penelitian (akurasi 2025, AIC/BIC) yang ditampilkan di tab Hasil Penelitian |
| `data/` | Tempat `data_ihsg_2017_2025.csv` sebagai cadangan bila Yahoo Finance tidak bisa diakses |
| `tests/` | Unit test (`test_model.py`) dan integration test (`test_app.py`) |
| `requirements.txt` | Pustaka yang dipasang server |

## Deploy ke Streamlit Community Cloud (gratis)

1. Salin `data_ihsg_2017_2025.csv` hasil notebook Colab ke folder `data/`.
2. Buat repositori **public** baru di GitHub, misalnya `ihsg-volatility-app`, lalu unggah seluruh isi folder ini
   (di halaman repo: **Add file > Upload files**, seret semua berkas dan folder, lalu **Commit changes**).
3. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
4. Pilih **Create app**, lalu pilih deploy dari repositori GitHub.
5. Isi repository `<username>/ihsg-volatility-app`, branch `main`, main file path `app.py`.
   Di **Advanced settings**, pilih Python 3.12.
6. Klik **Deploy**. Pemasangan pustaka pertama kali butuh beberapa menit. Alamat aplikasi berbentuk
   `https://<nama-app>.streamlit.app`; tulis alamat ini di laporan (subbab 4.5.3 dan Lampiran D).

Log server (untuk monitoring) bisa dibuka dari menu **Manage app** di pojok kanan bawah aplikasi.

## Menjalankan dan menguji di komputer sendiri

```bash
pip install -r requirements-dev.txt
streamlit run app.py          # buka http://localhost:8501
python -m pytest -v           # 26 test: 22 unit test + 4 integration test
```

Mode luring (tanpa Yahoo Finance): `IHSG_OFFLINE=1 streamlit run app.py`.

Dashboard ini adalah alat bantu analisis untuk keperluan akademik, bukan saran investasi.
