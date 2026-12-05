# IHSG Streamlit Predictor

## Isi folder
- `app.py`: aplikasi Streamlit
- `best_model.joblib`: model yang Anda unggah
- `requirements.txt`: dependency

## Cara menjalankan di Windows
Jalankan dari folder proyek di PowerShell. Contoh berikut memakai Python 3.14.
Ganti `-3.14` dengan `-3.12` jika memakai Python 3.12.

   py -3.14 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m streamlit run app.py

Jika folder `.venv` sudah memakai versi Python lain, pilih nama baru seperti `.venv314`
untuk ketiga perintah tersebut.

## Fitur yang diminta model
CSV harus berisi kolom:
ret_1d, ret_5d, ret_10d, close_sma5, close_ema5, close_sma10,
close_ema10, close_sma20, close_ema20, rsi14, macd, macd_signal,
bb_pctb, stoch_k, atr14_pct, vol10, volume_chg, fx_ret_1d,
fx_ret_5d, fx_close_sma10, fx_vol10, day_of_week, month, rsi_zone,
macd_cross.

Kategori:
- day_of_week: "0" sampai "4"
- month: "1" sampai "12"
- rsi_zone: netral / overbought / oversold
- macd_cross: bearish / bullish

PENTING:
- Form manual adalah untuk pengujian antarmuka. Nilai default bukan data pasar aktual.
- Gunakan fitur yang dihitung dengan rumus dan periode yang sama seperti saat model dilatih.
- Target diasumsikan 1 = naik dan 0 = turun. Pastikan definisi label saat training memang sama.
- Model joblib memakai custom transformer `Winsorizer`. App menyertakan kelas dengan nama tersebut agar artifact dapat dibaca. Verifikasi hasil prediksi terhadap notebook training sebelum digunakan untuk analisis finansial.
- Pakai `app.py`, `requirements.txt`, dan `best_model.joblib` dari versi repositori yang sama.
  Paket model memerlukan scikit-learn 1.7.2 sebagaimana tercatat di `requirements.txt`.
