import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# 1. LOAD MODEL DAN SCALER
# ==========================================
@st.cache_resource
def load_artifacts():
    model = joblib.load('model_credit_rf_smote.pkl')
    scaler = joblib.load('scaler_credit.pkl')
    return model, scaler

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error(f"Gagal memuat model/scaler. Pastikan file pkl ada di folder yang sama. Error: {e}")

# ==========================================
# 2. KONFIGURASI HALAMAN DASHBOARD
# ==========================================
st.set_page_config(
    page_title="Prediksi Risiko Kredit Nasabah",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Sistem Prediksi Kelayakan Peminjaman Kredit")
st.markdown("""
Dashboard ini digunakan untuk menganalisis dan memprediksi tingkat risiko kredit nasabah baru 
menggunakan algoritma **Random Forest Classifier (SMOTE)**.
""")

st.divider()

# ==========================================
# 3. INPUT FORM UTUK DATA NASABAH BARU
# ==========================================
st.subheader("📋 Input Data Profil Nasabah Baru")

# Menggunakan kolom agar tampilan form rapi kesamping
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Usia Pemohon (Tahun):", min_value=18, max_value=100, value=35)
    sex = st.selectbox("Jenis Kelamin:", options=["Male", "Female"])
    job = st.selectbox("Level Pekerjaan (Job):", options=[0, 1, 2, 3], 
                       format_func=lambda x: f"Level {x}")

with col2:
    housing = st.selectbox("Status Kepemilikan Rumah:", options=["Own", "Free", "Rent"])
    saving_account = st.selectbox("Saldo Rekening Tabungan:", options=["Little", "Moderate", "Quite Rich", "Rich", "Unknown"])
    checking_account = st.selectbox("Saldo Rekening Koran:", options=["Little", "Moderate", "Rich", "Unknown"])

with col3:
    credit_amount = st.number_input("Jumlah Nominal Kredit (DM):", min_value=100, max_value=20000, value=3000)
    duration = st.number_input("Durasi Pinjaman (Bulan):", min_value=1, max_value=100, value=24)
    purpose = st.selectbox("Tujuan Kredit:", 
                           options=["Radio/TV", "Education", "Furniture/Equipment", "Car", "Business", "Repairs", "Vacation/Others"])

# ==========================================
# 4. PRE-PROCESSING INPUT NASABAH BARU
# ==========================================
# Mapping data teks ke angka sesuai LabelEncoder saat training di Colab
sex_map = {"Male": 1, "Female": 0}
housing_map = {"Free": 0, "Own": 1, "Rent": 2}
saving_map = {"Little": 0, "Moderate": 1, "Quite Rich": 2, "Rich": 3, "Unknown": 4}
checking_map = {"Little": 0, "Moderate": 1, "Rich": 2, "Unknown": 3}
purpose_map = {"Business": 0, "Car": 1, "Education": 2, "Furniture/Equipment": 3, 
               "Radio/TV": 4, "Repairs": 5, "Vacation/Others": 6}

# Menggabungkan semua input menjadi satu baris dataframe
# Urutan kolom WAJIB sama persis dengan urutan X (fitur) saat training di Colab
input_data = pd.DataFrame([{
    'Age': age,
    'Sex': sex_map[sex],
    'Job': job,
    'Housing': housing_map[housing],
    'Saving accounts': saving_map[saving_account],
    'Checking account': checking_map[checking_account],
    'Credit amount': credit_amount,
    'Duration': duration,
    'Purpose': purpose_map[purpose]
}])

# ==========================================
# 5. PREDIKSI MODEL DAN TOMBOL EKSEKUSI
# ==========================================
st.markdown("### 🔍 Hasil Analisis Kelayakan")

if st.button("Jalankan Prediksi Risiko", type="primary"):
    # 1. Lakukan standardisasi fitur numerik menggunakan scaler bawaan dari Colab
    input_scaled = scaler.transform(input_data)
    
    # 2. Lakukan prediksi kelas (0 atau 1)
    prediction = model.predict(input_scaled)[0]
    
    # 3. Hitung peluang/probabilitas prediksi
    prediction_proba = model.predict_proba(input_scaled)[0]
    
    # Tampilkan hasil berdasarkan output model (0 = Bad, 1 = Good)
    if prediction == 0:
        st.error("🚨 **Hasil Prediksi: KREDIT DITOLAK (Risiko Macet Tinggi / BAD)**")
        st.write(f"Sistem mendeteksi probabilitas risiko kegagalan bayar sebesar **{prediction_proba[0]*100:.2f}%**.")
    else:
        st.success("✅ **Hasil Prediksi: KREDIT DISETUJUI (Risiko Rendah / GOOD)**")
        st.write(f"Sistem mendeteksi probabilitas kelancaran pembayaran sebesar **{prediction_proba[1]*100:.2f}%**.")
        
    # Tampilkan rincian metrik probabilitas dalam bentuk expander informasi tambahan
    with st.expander("Lihat Detail Skor Probabilitas"):
        st.write(f"Probabilitas Kelas 0 (Bad Credit): {prediction_proba[0]:.4f}")
        st.write(f"Probabilitas Kelas 1 (Good Credit): {prediction_proba[1]:.4f}")
        
        st.markdown("---") # Garis pembatas agar rapi
    with st.expander("📊 Analisis Faktor Penentu"):
        st.write("Fitur mana yang paling berpengaruh pada model:")
        importances = model.feature_importances_
        features = ['Age', 'Sex', 'Job', 'Housing', 'Saving accounts', 'Checking account', 'Credit amount', 'Duration', 'Purpose']
        df_imp = pd.DataFrame({'Fitur': features, 'Kepentingan': importances}).sort_values(by='Kepentingan', ascending=False)
        st.bar_chart(df_imp.set_index('Fitur'))