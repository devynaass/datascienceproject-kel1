# Dashboard Peramalan Volatilitas IHSG

Aplikasi Streamlit untuk meramal volatilitas harian IHSG dengan model final penelitian,
EGARCH(1,1) Student-t (M4), beserta lima model pembanding (M1 sampai M6).
Projek Sains Data Kelompok 1, Program Studi Sains Data ITERA.

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `app.py` | Antarmuka dashboard (Streamlit) |
| `model.py` | Fungsi data dan model: unduh data, pembersihan, return, estimasi, ramalan, VaR, kurva dampak berita |
| `requirements.txt` | Pustaka yang dipasang server |
| `data_ihsg_2017_2025.csv` | Data cadangan bila Yahoo Finance tidak bisa diakses (boleh di folder utama atau di `data/`) |
| `akurasi_2025.csv`, `aic_bic_insample.csv` | Tabel hasil penelitian untuk tab Hasil Penelitian (boleh di folder utama atau di `results/`) |
| `.streamlit/config.toml` | Tema tampilan: warna hijau naik, merah turun, font IBM Plex Sans, DM Serif Display, IBM Plex Mono (wajib di dalam folder `.streamlit`) |
| `test_model.py`, `test_app.py`, `conftest.py` | Unit test dan integration test (tidak dipakai saat deploy) |

## Deploy ke Streamlit Community Cloud

1. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
2. Klik **Create app**, pilih deploy dari repositori GitHub.
3. Isi repository `devynaass/datascienceproject-kel1`, branch `main`, main file path `app.py`.
4. Di **Advanced settings**, pilih Python 3.12, lalu klik **Deploy**.

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt pytest
streamlit run app.py
```

Dashboard ini adalah alat bantu analisis untuk keperluan akademik, bukan saran investasi.
