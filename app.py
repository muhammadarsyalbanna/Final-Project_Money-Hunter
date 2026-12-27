import base64
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Money Hunter', page_icon='🚗', layout='wide')

# ============================================================
# BAGIAN 1: LOAD MODEL DAN DATA
# ============================================================
@st.cache_resource
def buka_model():
    return joblib.load('model_mobil_bekas.joblib')


@st.cache_data
def buka_data():
    return pd.read_csv('data_bersih.csv')


simpan = buka_model()
df = buka_data()

KURS = simpan['kurs']
MIL_KE_KM = simpan['mil_ke_km']
TAHUN_TERBARU = simpan['tahun_terbaru']

daftar_merek = sorted(df['brand'].unique())
daftar_tahun = sorted(df['model_year'].unique().tolist(), reverse=True)
daftar_harga = [100, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000, 5000]
daftar_bbm = df['fuel_type'].value_counts().index.tolist()
daftar_warna = df['warna_luar'].value_counts().index.tolist()
daftar_warna_dalam = df['warna_dalam'].value_counts().index.tolist()
nama_bbm = {'Gasoline': 'Bensin', 'Electric': 'Listrik', 'Plug-In Hybrid': 'Hybrid colok', 'E85 Flex Fuel': 'Bensin atau E85'}

awal = {'layar': 'daftar', 'aktif': None, 'pilihan': [], 'filter': {}, 'urut': 'Terbaru', 'tampil': 9, 'hasil': None}
for nama, nilai in awal.items():
    if nama not in st.session_state:
        st.session_state[nama] = nilai
state = st.session_state


# ============================================================
# BAGIAN 2: PERHITUNGAN
# ============================================================
def prediksi_harga(mobil):
    data = pd.DataFrame([mobil])[simpan['fitur']]
    return np.exp(simpan['model'].predict(data)[0])


def cek_harga(mobil):
    umur_terdekat = min(simpan['jarak_wajar'], key=lambda umur: abs(umur - mobil['umur']))
    jarak_wajar = simpan['jarak_wajar'][umur_terdekat]
    kecelakaan = 'Tidak ada' if mobil['accident'] == 'Pernah' else 'Pernah'

    harga = prediksi_harga(mobil)
    kelompok = np.digitize(harga, simpan['batas_kelompok'])
    return {
        'perkiraan_harga': harga,
        'harga_bawah': harga * simpan['batas_bawah'][kelompok],
        'harga_atas': harga * simpan['batas_atas'][kelompok],
        'harga_lebih_tua': prediksi_harga({**mobil, 'umur': mobil['umur'] + 1}),
        'harga_jarak_wajar': prediksi_harga({**mobil, 'milage': jarak_wajar}),
        'harga_kecelakaan': prediksi_harga({**mobil, 'accident': kecelakaan}),
        'jarak_wajar': jarak_wajar,
        'umur': mobil['umur'],
        'accident': mobil['accident']
    }


def pilihan_jarak(tahun):
    # Tahun dengan kurang dari 30 mobil digabung dengan tahun terdekat
    selisih = (df['model_year'] - tahun).abs()
    for jauh in sorted(selisih.unique()):
        jarak = df.loc[selisih <= jauh, 'jarak_km']
        if len(jarak) >= 30:
            break

    # Tiap pilihan selebar 10.000 km, dari jarak terendah sampai tertinggi
    terendah, tertinggi = int(jarak.min()), int(jarak.max())
    batas = [terendah] + list(range((terendah // 10000 + 1) * 10000, tertinggi - 1000, 10000)) + [tertinggi]
    return list(zip(batas[:-1], batas[1:]))


def cari_mobil(saringan, urut):
    hasil = df
    harga_juta = df['perkiraan_harga'] * KURS / 1_000_000
    if saringan.get('harga_dari', 'Semua') != 'Semua':
        hasil = hasil[harga_juta[hasil.index] >= saringan['harga_dari']]
    if saringan.get('harga_sampai', 'Semua') != 'Semua':
        hasil = hasil[harga_juta[hasil.index] <= saringan['harga_sampai']]
    if saringan.get('tahun_dari', 'Semua') != 'Semua':
        hasil = hasil[hasil['model_year'] >= saringan['tahun_dari']]
    if saringan.get('tahun_sampai', 'Semua') != 'Semua':
        hasil = hasil[hasil['model_year'] <= saringan['tahun_sampai']]
    for kolom in ['brand', 'transmisi', 'fuel_type', 'warna_luar', 'accident']:
        if saringan.get(kolom, 'Semua') != 'Semua':
            hasil = hasil[hasil[kolom] == saringan[kolom]]

    if urut == 'Terbaru':
        return hasil.sort_values(['model_year', 'milage'], ascending=[False, True])
    elif urut == 'Termurah':
        return hasil.sort_values('perkiraan_harga')
    else:
        return hasil.sort_values('milage')


# ============================================================
# BAGIAN 3: TAMPILAN
# ============================================================
st.markdown('''<style>
.block-container {max-width:1200px;}
.header {background:#085041; color:white; padding:20px 24px; border-radius:12px; font-size:28px; font-weight:700;}
[role="tablist"] {gap:8px;}
[role="tab"] {flex:1; justify-content:center; background:#EFEFEF; color:#444444; border-radius:8px; padding:10px;}
[role="tab"][aria-selected="true"] {background:#FAC775; color:#412402;}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display:none;}
.stButton button, .stFormSubmitButton button {width:100%; background:#085041; color:white; border:1px solid #085041;}
.stButton button:hover, .stFormSubmitButton button:hover {background:#0F6E56; color:white;}
[class*="st-key-lain"] button {background:white; color:#085041;}
.gambar {background:#E1F5EE; border-radius:8px; text-align:center; padding:12px;}
.gambar img {width:100%; max-width:200px;}
.besar img {max-width:440px;}
.besar {padding:48px 12px;}
.nama {font-weight:700; margin-top:10px; min-height:48px;}
.harga {font-size:24px; font-weight:700; line-height:1.3;}
.kecil {font-size:14px; opacity:0.75;}
.hasil {background:#E1F5EE; color:#04342C; border-radius:12px; padding:20px 24px;}
.hasil .angka {font-size:44px; font-weight:700; line-height:1.2;}
.garis {position:relative; height:10px; background:#5DCAA5; border-radius:5px; margin:20px 10px 12px;}
.titik {position:absolute; top:-6px; width:22px; height:22px; margin-left:-11px; border-radius:50%;
        background:#EF9F27; border:3px solid white; box-sizing:border-box;}
.dua {display:flex; justify-content:space-between; gap:16px;}
.pengaruh {display:flex; justify-content:space-between; align-items:center; gap:16px; padding:12px 0; border-bottom:1px solid #B3B3B355;}
.tabel {width:100%; border-collapse:collapse;}
.tabel th, .tabel td {text-align:left; padding:10px 8px; border:none; border-bottom:1px solid #B3B3B355;}
.tabel th {font-weight:400; opacity:0.75;}
.unggul {background:#FAC775; color:#412402; border-radius:6px; padding:3px 8px; font-weight:700;}
.pilihan {background:#E1F5EE; color:#04342C; border-radius:8px; padding:12px 16px; font-weight:700; margin-bottom:8px;}
</style>''', unsafe_allow_html=True)

bentuk_mobil = {
    'Sedan': ('M8 46 V36 Q9 30 24 28 L42 26 Q54 10 72 10 H90 Q102 11 114 26 L138 30 Q150 32 150 42 V46 Z',
              'M50 26 Q59 15 71 15 H73 V26 Z M78 15 H89 Q98 16 106 26 H78 Z'),
    'SUV': ('M10 46 V20 Q12 9 24 8 H92 Q100 8 112 24 L140 28 Q150 30 150 40 V46 Z',
            'M20 14 H52 V25 H17 Z M57 14 H90 Q96 15 104 25 H57 Z'),
    'Pickup': ('M8 46 V25 H64 L66 10 Q67 8 72 8 H96 Q103 8 112 24 L140 28 Q150 30 150 40 V46 Z',
               'M71 14 H95 Q100 15 107 25 H70 Z'),
    'Van': ('M8 46 V10 Q8 4 14 4 H112 Q120 4 128 16 L138 28 Q150 30 150 40 V46 Z',
            'M98 10 H111 Q116 10 121 17 L127 26 H98 Z')
}


def tulis(teks):
    st.markdown(teks, unsafe_allow_html=True)


def gambar(jenis):
    badan, kaca = bentuk_mobil[jenis]
    roda = ''.join(f'<circle cx="{x}" cy="46" r="11" fill="#14261F"/><circle cx="{x}" cy="46" r="4.5" fill="#CFDCD6"/>' for x in [38, 118])
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 62" width="480" height="186"><path d="{badan}" fill="#0F6E56"/>'
            f'<path d="{kaca}" fill="#E1F5EE"/>{roda}</svg>')
    return f'<img src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}" alt="{jenis}">'


def angka(nilai):
    return f'{nilai:,.0f}'.replace(',', '.')


def rupiah(dolar):
    juta = dolar * KURS / 1_000_000
    if juta >= 1000:
        return f'Rp{juta / 1000:.2f} miliar'.replace('.', ',')
    return f'Rp{juta:.0f} juta'


def dolar(nilai):
    return '&#36;' + angka(nilai)


def nama_mobil(mobil):
    return html.escape(f'{mobil["brand"]} {mobil["model"]}')


def tulis_tahun(mobil):
    return f'{mobil["model_year"]}, umur {mobil["umur"]} tahun'


def tulis_mesin(mobil):
    hp = f'{mobil["hp"]:.0f} HP' if pd.notnull(mobil['hp']) else 'HP tidak tercatat'
    liter = f', {mobil["liter"]:.1f} liter' if mobil['liter'] > 0 else ''
    return hp + liter


def tulis_konsumsi(mobil):
    if pd.isnull(mobil['konsumsi']):
        return 'Data tidak tersedia'
    return f'± {mobil["konsumsi"]:.1f} {mobil["satuan"]}'.replace('.', ',')


def tulis_warna(mobil):
    return ', '.join('Tidak tercatat' if warna == '–' else html.escape(warna) for warna in [mobil['ext_col'], mobil['int_col']])


def tampilkan_harga(judul, data):
    posisi = (data['perkiraan_harga'] - data['harga_bawah']) / (data['harga_atas'] - data['harga_bawah']) * 100
    tulis(f'<div class="hasil"><b>{judul}</b><div class="angka">{rupiah(data["perkiraan_harga"])}</div>'
          f'<div class="kecil">Perkiraan harga, setara {dolar(data["perkiraan_harga"])}</div>'
          f'<div class="garis"><div class="titik" style="left:{posisi:.0f}%"></div></div>'
          f'<div class="dua"><div>Kisaran bawah<br><b>{rupiah(data["harga_bawah"])}</b></div>'
          f'<div style="text-align:right">Kisaran atas<br><b>{rupiah(data["harga_atas"])}</b></div></div></div>')


def tampilkan_pengaruh(data):
    kecelakaan = 'Kalau tidak pernah kecelakaan' if data['accident'] == 'Pernah' else 'Kalau pernah kecelakaan'
    baris = [
        ('Umur', 'Kalau 1 tahun lebih tua', data['harga_lebih_tua']),
        ('Jarak tempuh', f'Kalau {angka(data["jarak_wajar"] * MIL_KE_KM)} km, wajar untuk umur {data["umur"]} tahun', data['harga_jarak_wajar']),
        ('Kecelakaan', kecelakaan, data['harga_kecelakaan'])
    ]
    st.subheader('Apa yang memengaruhi harganya?')
    tulis(''.join(f'<div class="pengaruh"><div><b>{judul}</b><div class="kecil">{isi}</div></div><b>{rupiah(harga)}</b></div>'
                  for judul, isi, harga in baris))


# ============================================================
# BAGIAN 4: PINDAH HALAMAN DAN PERBANDINGAN
# ============================================================
def pindah(layar, nomor=None):
    state.layar = layar
    state.aktif = nomor


def tambah(nomor):
    state.pilihan = state.pilihan + [nomor]
    pindah('daftar')


def hapus(nomor):
    state.pilihan = [p for p in state.pilihan if p != nomor]
    if state.layar == 'banding' and len(state.pilihan) < 2:
        pindah('daftar')


def tambah_tampil():
    state.tampil += 9


# ============================================================
# BAGIAN 5: HALAMAN PEMBELI
# ============================================================
def tulis_juta(juta):
    if juta == 'Semua':
        return juta
    elif juta >= 1000:
        return f'Rp{juta / 1000:g} miliar'.replace('.', ',')
    else:
        return f'Rp{juta} juta'


def terbalik(dari, sampai):
    return 'Semua' not in (dari, sampai) and dari > sampai


def halaman_filter():
    pakai = state.filter

    def pilih(label, kolom, daftar, tulisan=str):
        daftar = ['Semua'] + [isi for isi in daftar if isi != 'Tidak tercatat']
        return st.selectbox(label, daftar, index=daftar.index(pakai.get(kolom, 'Semua')), format_func=tulisan)

    with st.form('form_cari'):
        baru = {
            'harga_dari': pilih('Harga dari', 'harga_dari', daftar_harga, tulis_juta),
            'harga_sampai': pilih('Harga sampai', 'harga_sampai', daftar_harga, tulis_juta),
            'brand': pilih('Merek', 'brand', daftar_merek),
            'tahun_dari': pilih('Tahun produksi dari', 'tahun_dari', daftar_tahun),
            'tahun_sampai': pilih('Tahun produksi sampai', 'tahun_sampai', daftar_tahun),
            'transmisi': pilih('Transmisi', 'transmisi', ['Otomatis', 'Manual']),
            'fuel_type': pilih('Bahan bakar', 'fuel_type', daftar_bbm, lambda isi: nama_bbm.get(isi, isi)),
            'warna_luar': pilih('Warna', 'warna_luar', daftar_warna),
            'accident': pilih('Kecelakaan', 'accident', ['Tidak ada', 'Pernah'])
        }
        if st.form_submit_button('Cari mobil'):
            if terbalik(baru['harga_dari'], baru['harga_sampai']):
                st.error('"Harga dari" tidak boleh lebih besar dari "Harga sampai".')
            elif terbalik(baru['tahun_dari'], baru['tahun_sampai']):
                st.error('"Tahun produksi dari" tidak boleh lebih besar dari "Tahun produksi sampai".')
            else:
                state.filter = baru
                state.tampil = 9


def halaman_daftar():
    kiri, kanan = st.columns([1, 3], gap='large')
    with kiri:
        halaman_filter()

    with kanan:
        if state.pilihan:
            jumlah = len(state.pilihan)
            tulis(f'<div class="pilihan">{jumlah} dari 3 mobil dipilih</div>')
            kolom = st.columns(4)
            for posisi, nomor in enumerate(state.pilihan):
                mobil = df.loc[nomor]
                kolom[posisi].button(f'✕ {mobil["brand"]} {mobil["model"]}', key=f'lain_hapus_{nomor}', on_click=hapus, args=(nomor,))
            if jumlah >= 2:
                kolom[3].button('Bandingkan', key='ke_banding', on_click=pindah, args=('banding',))

        judul, urutan = st.columns([3, 1])
        pilihan_urut = ['Terbaru', 'Termurah', 'Jarak terendah']
        state.urut = urutan.selectbox('Urutkan', pilihan_urut, index=pilihan_urut.index(state.urut))
        hasil = cari_mobil(state.filter, state.urut)
        judul.subheader(f'{angka(len(hasil))} mobil di data')

        if len(hasil) == 0:
            st.info('Tidak ada mobil yang cocok.')

        nomor_tampil = hasil.index[:state.tampil]
        for mulai in range(0, len(nomor_tampil), 3):
            for kolom, nomor in zip(st.columns(3), nomor_tampil[mulai:mulai + 3]):
                mobil = df.loc[nomor]
                with kolom.container(border=True):
                    tulis(f'<div class="gambar">{gambar(mobil["jenis"])}</div><div class="nama">{nama_mobil(mobil)}</div>'
                          f'<div class="harga">{rupiah(mobil["perkiraan_harga"])}</div>'
                          f'<div class="kecil">Setara {dolar(mobil["perkiraan_harga"])}</div>'
                          f'<div>{tulis_tahun(mobil)}</div><div>{angka(mobil["jarak_km"])} km</div>'
                          f'<div>{nama_bbm.get(mobil["fuel_type"], mobil["fuel_type"])}</div>')
                    st.button('Lihat detail', key=f'detail_{nomor}', on_click=pindah, args=('detail', nomor))

        if len(hasil) > state.tampil:
            st.button('Tampilkan lebih banyak', key='lain_tampil', on_click=tambah_tampil)


def halaman_detail():
    nomor = state.aktif
    mobil = df.loc[nomor]
    st.columns(4)[0].button('Kembali ke daftar', key='lain_kembali', on_click=pindah, args=('daftar',))

    kiri, kanan = st.columns(2, gap='large')
    with kiri:
        tulis(f'<div class="gambar besar">{gambar(mobil["jenis"])}</div>')
        st.subheader('Data mobil')
        data = {
            'Tahun': tulis_tahun(mobil),
            'Jarak tempuh': f'{angka(mobil["jarak_km"])} km',
            'Mesin': tulis_mesin(mobil),
            'Bahan bakar': nama_bbm.get(mobil['fuel_type'], mobil['fuel_type']),
            'Konsumsi': tulis_konsumsi(mobil),
            'Transmisi': mobil['transmisi'],
            'Warna luar, dalam': tulis_warna(mobil),
            'Kecelakaan': mobil['accident']
        }
        tulis('<table class="tabel">' + ''.join(f'<tr><th>{judul}</th><td>{isi}</td></tr>' for judul, isi in data.items()) + '</table>')

    with kanan:
        tampilkan_harga(nama_mobil(mobil), mobil)
        tampilkan_pengaruh(mobil)
        st.write('')
        if nomor in state.pilihan:
            st.button('Hapus dari perbandingan', key='lain_batal', on_click=hapus, args=(nomor,))
        elif len(state.pilihan) >= 3:
            st.button('Sudah 3 mobil dipilih', key='penuh', disabled=True)
        else:
            st.button('Tambah ke perbandingan', key='tambah', on_click=tambah, args=(nomor,))


def halaman_banding():
    st.columns(4)[0].button('Kembali ke daftar', key='lain_kembali', on_click=pindah, args=('daftar',))
    st.subheader('Bandingkan mobil')
    mobil = [df.loc[nomor] for nomor in state.pilihan]

    termurah = min(m['perkiraan_harga'] for m in mobil)
    terendah = min(m['jarak_km'] for m in mobil)
    satuan_sama = len({m['satuan'] for m in mobil}) == 1 and all(pd.notnull(m['konsumsi']) for m in mobil)
    teririt = max(m['konsumsi'] for m in mobil) if satuan_sama else None

    def tandai(teks, unggul):
        return f'<span class="unggul">{teks}</span>' if unggul else teks

    baris = {
        '': [f'<div class="gambar">{gambar(m["jenis"])}</div><b>{nama_mobil(m)}</b>' for m in mobil],
        'Perkiraan harga': [tandai(rupiah(m['perkiraan_harga']), m['perkiraan_harga'] == termurah) for m in mobil],
        'Setara dolar': [dolar(m['perkiraan_harga']) for m in mobil],
        'Tahun': [tulis_tahun(m) for m in mobil],
        'Jarak tempuh': [tandai(f'{angka(m["jarak_km"])} km', m['jarak_km'] == terendah) for m in mobil],
        'Mesin': [tulis_mesin(m) for m in mobil],
        'Bahan bakar': [nama_bbm.get(m['fuel_type'], m['fuel_type']) for m in mobil],
        'Konsumsi': [tandai(tulis_konsumsi(m), satuan_sama and m['konsumsi'] == teririt) for m in mobil],
        'Transmisi': [m['transmisi'] for m in mobil],
        'Kecelakaan': [m['accident'] for m in mobil]
    }
    tulis('<table class="tabel" style="table-layout:fixed">' + ''.join(
        f'<tr><th>{judul}</th>' + ''.join(f'<td>{isi}</td>' for isi in kolom) + '</tr>' for judul, kolom in baris.items()) + '</table>')

    kolom = st.columns(len(mobil) + 1)
    for posisi, nomor in enumerate(state.pilihan):
        kolom[posisi + 1].button('Hapus', key=f'lain_hapus_{nomor}', on_click=hapus, args=(nomor,))


# ============================================================
# BAGIAN 6: HALAMAN PENJUAL
# ============================================================
def halaman_jual():
    kiri, kanan = st.columns(2, gap='large')

    with kiri:
        satu, dua = st.columns(2)
        merek = satu.selectbox('Merek', daftar_merek, index=daftar_merek.index('Toyota'), key='jual_merek')
        data_merek = df[df['brand'] == merek]
        model = dua.selectbox('Model', sorted(data_merek['model'].unique()), key=f'jual_model_{merek}')
        data_model = data_merek[data_merek['model'] == model]
        kunci = f'{merek}_{model}'

        def isi_otomatis(kolom, data):
            return data[kolom].mode()[0]

        tahun_merek = [t for t in daftar_tahun if data_merek['model_year'].min() <= t <= data_merek['model_year'].max()]
        tahun_tengah = min(tahun_merek, key=lambda t: abs(t - data_model['model_year'].median()))
        tahun = satu.selectbox('Tahun produksi', tahun_merek, index=tahun_merek.index(tahun_tengah), key=f'tahun_{kunci}')

        jarak = dua.selectbox('Jarak tempuh', pilihan_jarak(tahun), index=None, placeholder='Pilih jarak tempuh',
                              format_func=lambda isi: f'{angka(isi[0])} sampai {angka(isi[1])} km', key=f'jarak_{kunci}_{tahun}')

        daftar_mesin = data_model['engine'].value_counts().index.tolist()
        mesin = st.selectbox('Mesin', daftar_mesin, key=f'mesin_{kunci}')
        data_mesin = data_model[data_model['engine'] == mesin]

        satu, dua = st.columns(2)
        bbm = satu.selectbox('Bahan bakar', daftar_bbm, index=daftar_bbm.index(isi_otomatis('fuel_type', data_mesin)),
                             format_func=lambda isi: nama_bbm.get(isi, isi), key=f'bbm_{kunci}_{mesin}')
        daftar_transmisi = ['Otomatis', 'Manual', 'Tidak tercatat']
        transmisi = dua.selectbox('Transmisi', daftar_transmisi, index=daftar_transmisi.index(isi_otomatis('transmisi', data_mesin)),
                                  key=f'transmisi_{kunci}_{mesin}')
        warna_luar = satu.selectbox('Warna luar', daftar_warna, index=daftar_warna.index(isi_otomatis('warna_luar', data_model)), key=f'luar_{kunci}')
        warna_dalam = dua.selectbox('Warna dalam', daftar_warna_dalam, index=daftar_warna_dalam.index(isi_otomatis('warna_dalam', data_model)), key=f'dalam_{kunci}')
        accident = st.selectbox('Kecelakaan', ['Tidak ada', 'Pernah', 'Tidak tercatat'], key=f'kecelakaan_{kunci}')

        cek = st.button('Cek harga', key='cek_harga')
        if jarak is None:
            state.hasil = None
            if cek:
                st.error('Pilih jarak tempuh dulu.')
        elif cek:
            mobil = {
                'umur': TAHUN_TERBARU - tahun,
                'milage': sum(jarak) / 2 / MIL_KE_KM,
                'hp': data_mesin['hp'].iloc[0],
                'liter': data_mesin['liter'].iloc[0],
                'brand': merek,
                'model': model,
                'fuel_type': bbm,
                'transmisi': transmisi,
                'accident': accident,
                'warna_luar': warna_luar,
                'warna_dalam': warna_dalam
            }
            state.hasil = {'judul': f'{merek} {model} {tahun}', 'merek': merek, 'model': model, 'tahun': tahun, 'data': cek_harga(mobil)}

    with kanan:
        if state.hasil:
            hasil = state.hasil
            tampilkan_harga(html.escape(hasil['judul']), hasil['data'])
            tampilkan_pengaruh(hasil['data'])

            serupa = df[(df['brand'] == hasil['merek']) & (df['model'] == hasil['model'])]
            serupa = serupa.loc[(serupa['model_year'] - hasil['tahun']).abs().sort_values(kind='stable').index[:3]]
            st.subheader('Mobil serupa di data')
            tulis('<table class="tabel"><tr><th>Tahun</th><th>Jarak tempuh</th><th>Harga iklan</th></tr>' + ''.join(
                f'<tr><td>{m["model_year"]}</td><td>{angka(m["jarak_km"])} km</td><td><b>{rupiah(m["price"])}</b></td></tr>'
                for _, m in serupa.iterrows()) + '</table>')


# ============================================================
# BAGIAN 7: APLIKASI
# ============================================================
tulis('<div class="header">Money Hunter</div>')
menu_beli, menu_jual = st.tabs(['Beli', 'Jual'])

with menu_beli:
    if state.layar == 'detail':
        halaman_detail()
    elif state.layar == 'banding':
        halaman_banding()
    else:
        halaman_daftar()

with menu_jual:
    halaman_jual()

st.caption(f'Harga pasar Amerika, kurs {TAHUN_TERBARU}: Rp{angka(KURS)} per dolar')
