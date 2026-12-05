# IHSG Streamlit Predictor

## Isi folder
- `app.py`: aplikasi Streamlit
- `best_model.joblib`: model yang Anda unggah
- `requirements.txt`: dependency

## Cara menjalankan di Windows
1. Extract ZIP.
2. Buka folder hasil extract di VS Code / terminal.
3. Buat virtual environment (opsional tetapi disarankan):
   `py -m venv .venv`
4. Aktifkan:
   PowerShell: `.venv\Scripts\Activate.ps1`
5. Install:
   `py -m pip install -r requirements.txt`
6. Jalankan:
   `streamlit run app.py`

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
- Untuk kompatibilitas, dependency scikit-learn dipatok ke 1.6.1, sesuai versi yang tercatat pada artifact.
