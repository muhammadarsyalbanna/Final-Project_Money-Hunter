# Jalankan dengan: streamlit run app.py
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# === Load model dan data ===
simpan = joblib.load('model_mobil_bekas.joblib')
model_prediksi = simpan['model']
df = pd.read_csv('data_bersih.csv')

st.title('🚗 Money Hunter')
st.write('Cek apakah harga mobil bekas ini wajar')

# === Input mobil ===
daftar_brand = sorted(df['brand'].unique())
brand = st.selectbox('Merek', daftar_brand, index=daftar_brand.index('Toyota'))

data_brand = df[df['brand'] == brand]
model = st.selectbox('Model', sorted(data_brand['model'].unique()))

# Nilai awal diisi dari mobil dengan model yang sama
data_model = data_brand[data_brand['model'] == model]
tahun_awal = int(data_model['model_year'].median())
milage_awal = int(data_model['milage'].median())
harga_awal = int(data_model['price'].median())

tahun = st.number_input('Tahun', min_value=1970, max_value=simpan['tahun_terbaru'], value=tahun_awal)
milage = st.number_input('Jarak tempuh (mil)', min_value=0, max_value=500000, value=milage_awal, step=1000)
accident = st.selectbox('Pernah kecelakaan?', ['Tidak ada', 'Pernah', 'Tidak tercatat'])
harga_iklan = st.number_input('Harga iklan ($)', min_value=500, max_value=1000000, value=harga_awal, step=500)

# === Prediksi ===
if st.button('Cek Harga'):
    # Spesifikasi mesin diambil dari mobil dengan model yang sama
    mobil = pd.DataFrame([{
        'umur': simpan['tahun_terbaru'] - tahun,
        'milage': milage,
        'hp': data_model['hp'].median(),
        'liter': data_model['liter'].median(),
        'brand': brand,
        'model': model,
        'keluarga': data_model['keluarga'].iloc[0],
        'fuel_type': data_model['fuel_type'].mode()[0],
        'transmission': data_model['transmission'].mode()[0],
        'accident': accident
    }])

    # Model memprediksi dalam skala log, jadi dikembalikan ke dolar
    prediksi = np.exp(model_prediksi.predict(mobil[simpan['fitur']])[0])

    # Rentang wajar tergantung kelompok harganya
    kelompok = np.digitize(prediksi, simpan['batas_kelompok'])
    bawah = prediksi * simpan['batas_bawah'][kelompok]
    atas = prediksi * simpan['batas_atas'][kelompok]

    # === Tampilkan hasil ===
    st.subheader('Hasil')
    kolom1, kolom2 = st.columns(2)
    kolom1.metric('Prediksi harga', f'${prediksi:,.0f}')
    kolom2.metric('Rentang wajar', f'${bawah:,.0f} - {atas:,.0f}')

    if harga_iklan < bawah:
        st.warning('Harga di bawah wajar. Cek kondisi dan riwayat mobilnya.')
    elif harga_iklan > atas:
        st.error('Harga di atas wajar. Coba tawar.')
    else:
        st.success('Harga wajar.')

    # === Mobil pembanding ===
    st.subheader('Mobil sejenis di dataset')
    sejenis = df[df['keluarga'] == data_model['keluarga'].iloc[0]].copy()
    sejenis['selisih_tahun'] = (sejenis['model_year'] - tahun).abs()
    sejenis = sejenis.sort_values('selisih_tahun').head(5)
    st.dataframe(sejenis[['model', 'model_year', 'milage', 'accident', 'price']], hide_index=True)

st.caption('Wajar = sesuai dengan harga mobil serupa di dataset.')
