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
    data = pd.read_csv('data_bersih.csv')
    # Jenis yang tidak terbaca dari data EPA
    nama = data['brand'] + ' ' + data['model']
    data.loc[nama.str.contains('Wrangler|Liberty|AMG GL[CS]|Lexus NX|CX-90|BMW X5'), 'jenis'] = 'SUV'
    data.loc[nama.str.contains('1500 Cheyenne'), 'jenis'] = 'Pickup'
    return data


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

awal = {'layar': 'daftar', 'aktif': None, 'pilihan': [], 'filter': {}, 'urut': 'Terbaru', 'jenis': 'Semua', 'tampil': 9, 'hasil': None}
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
    for kolom in ['jenis', 'brand', 'transmisi', 'fuel_type', 'warna_luar', 'accident']:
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
# Warna mobil, latar terang, latar gelap
palet = {
    'Hitam': ('#2B3231', '#66737A', '#1F2629'),
    'Putih': ('#F4F5F3', '#1B8A70', '#0A4436'),
    'Abu-abu': ('#8F9A98', '#5E7480', '#26343C'),
    'Silver': ('#C9D0CE', '#6C7775', '#353E3C'),
    'Merah': ('#D8392B', '#9E2018', '#560E0A'),
    'Biru': ('#3E86D6', '#1B4F8F', '#0C2E59'),
    'Hijau': ('#3C9A5F', '#1F6B3D', '#0C3A1F'),
    'Kuning': ('#F2C522', '#9A7208', '#553D02'),
    'Oranye': ('#EE7A23', '#A44A0C', '#5A2604'),
    'Cokelat': ('#A97A4F', '#6E4827', '#3A2310'),
    'Ungu': ('#8457B8', '#55328A', '#2B164E'),
    'Tidak tercatat': ('#B9C2C0', '#5F6E6A', '#2F3A37')
}


def kode_warna(warna):
    return warna.lower().replace(' ', '-')


gaya_kartu = ''.join(f'[class*="st-key-kartu-{kode_warna(warna)}-"] {{background:linear-gradient(155deg, {terang}, {gelap});}}'
                     for warna, (_, terang, gelap) in palet.items())

st.markdown('<style>' + gaya_kartu + """
.stApp {background:#F4F1EA; --sisi:max(20px, calc((100% - 1168px) / 2));}
[data-testid="stHeader"] {background:#053127;}
[data-testid="stHeader"] * {color:white;}
[data-testid="stToolbarActionButtonIcon"] {filter:brightness(0) invert(1);}
.stMarkdown [data-testid="stMarkdownContainer"], [data-testid="stHeading"] [data-testid="stMarkdownContainer"] {margin-bottom:0;}
.stMainBlockContainer {padding:60px 0 0; max-width:none;}
.stMainBlockContainer > .stVerticalBlock, [data-testid="stTabPanel"] > .stVerticalBlock {gap:0;}
[data-testid="stTabPanel"] {padding:0;}

[role="tablist"] {position:fixed; top:8px; left:50%; transform:translateX(-50%); z-index:999991; gap:36px; border:none; box-shadow:none;}
[role="tab"] {background:none; color:#BFE3D6; padding:8px 4px; border-bottom:3px solid transparent;}
[role="tab"] p {font-size:18px; font-weight:600;}
[role="tab"][aria-selected="true"] {color:white; border-bottom-color:#F5A623;}
.react-aria-SelectionIndicator {display:none;}
[role="tablist"]::before, [role="tablist"]::after {display:none;}

[data-testid="stElementContainer"]:has(.stButton, .stFormSubmitButton), .stButton, .stFormSubmitButton, .stFormSubmitButton > div {width:100% !important;}
.stButton button, .stFormSubmitButton button {width:100%; min-height:42px; border-radius:10px; background:white; color:#0E1F1A; border:1px solid #CBD3CF;}
.stButton button p, .stFormSubmitButton button p {font-weight:700;}
.stButton button:hover {border-color:#F5A623; color:#0E1F1A;}
.stFormSubmitButton button, .st-key-cek_harga button, .st-key-tambah button, .st-key-ke_banding button {background:#F5A623; color:#2D1B00; border-color:#F5A623;}
.stFormSubmitButton button:hover, .st-key-cek_harga button:hover, .st-key-tambah button:hover, .st-key-ke_banding button:hover {background:#FFB83D; color:#2D1B00;}

.st-key-pembuka {background:#03201A; gap:0; padding-bottom:36px;}
.st-key-pembuka [data-testid="stForm"] {width:calc(100% - 2 * var(--sisi)); margin:0 var(--sisi); background:white; border:none; border-radius:16px; padding:18px 20px 20px;}
.poster {position:relative; overflow:hidden; --w:min(1280px, 100vw); height:calc(var(--w) * 0.372);
         background:radial-gradient(ellipse 60% 62% at 50% 48%, #23967A, #0B5B48 48%, #053127 100%);}
.lantai {position:absolute; left:0; right:0; bottom:0; height:calc(var(--w) * 0.068); background:linear-gradient(#042A21, #03201A);}
.judul {position:absolute; left:0; right:0; top:calc(var(--w) * 0.024); text-align:center; white-space:nowrap; color:#F7F2E4;
        font-size:calc(var(--w) * 0.136); font-weight:900; line-height:1; letter-spacing:-0.045em;}
.poster img {position:absolute; left:50%; top:calc(var(--w) * 0.103); width:calc(var(--w) * 0.664); max-width:none; transform:translateX(-50%);}
.jumlah {position:absolute; bottom:12px; color:#BFE3D6; font-size:15px; line-height:1.2;}
.jumlah b {display:block; font-size:clamp(20px, 3vw, 38px); line-height:1; color:white;}

.st-key-isi {padding:28px var(--sisi) 40px; gap:18px;}
.st-key-isi h3 {padding:0; color:#0E1F1A;}
[class*="st-key-kartu-"] {border-radius:20px; padding:20px 22px 18px; gap:12px; color:white;}
[class*="st-key-kartu-"] button {background:#FFFFFF26; color:white; border-color:#FFFFFF55;}
[class*="st-key-kartu-"] button:hover {background:white; color:#0E1F1A;}
.mobil {position:relative; height:290px;}
.nama {font-size:19px; font-weight:700; line-height:1.3; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.harga {font-size:38px; font-weight:700; line-height:1.15; letter-spacing:-0.5px;}
.kecil {font-size:14px; opacity:0.8;}
.mobil img {position:absolute; right:50%; transform:translateX(50%); bottom:30px; width:min(100%, 345px);}
.data {position:absolute; left:0; right:0; bottom:0; display:flex; justify-content:space-between; font-size:14px; font-weight:600;}
.pilihan {font-weight:700; color:#0E1F1A;}

[class*="st-key-panggung"] {min-height:calc(100vh - 60px); padding:36px var(--sisi) 48px; gap:20px; color:white;
    background:radial-gradient(ellipse 60% 520px at 66% 270px, var(--terang), var(--gelap) 60%, var(--dasar) 100%);}
[class*="st-key-panggung"] [data-testid="stMarkdown"], [class*="st-key-kartu-"] [data-testid="stMarkdown"] {color:inherit;}
[data-testid="stMarkdownContainer"] {color:inherit;}
[class*="st-key-panggung"] h3 {color:white; padding:14px 0 0;}
[class*="st-key-panel"] {background:white; color:#0E1F1A; border-radius:18px; padding:22px; gap:14px;}
.sorot img {display:block; width:100%; max-width:720px; margin:0 auto -34px;}
.sorot .judul-mobil {font-size:23px; font-weight:600; line-height:1.3;}
.sorot .angka {font-size:clamp(46px, 7.4vw, 96px); font-weight:900; line-height:1; letter-spacing:-0.04em;}
.garis {position:relative; height:8px; border-radius:4px; background:#FFFFFF40; margin:28px 0 12px;}
.titik {position:absolute; top:-9px; width:26px; height:26px; margin-left:-13px; border-radius:50%; background:#F5A623; border:4px solid white; box-sizing:border-box;}
.dua {display:flex; justify-content:space-between; font-size:18px; font-weight:600;}
.pengaruh {display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:14px; margin-top:24px; padding-top:16px; border-top:1px solid #FFFFFF40; font-size:16px;}
.pengaruh b {display:block; font-size:25px;}
.tabel {width:100%; border-collapse:collapse; color:inherit;}
.tabel, .tabel tr {margin:0; border:none;}
.tabel th, .tabel td {text-align:left; padding:10px 8px; border:none; border-bottom:1px solid #8080804D; color:inherit;}
.tabel th {font-weight:400; opacity:0.75;}
.tabel img {display:block; width:100%; max-width:260px;}
.banding .tabel {min-width:640px;}
.banding {background:white; border-radius:18px; padding:12px 20px; overflow-x:auto;}
.unggul {background:#FAC775; color:#412402; border-radius:6px; padding:3px 8px; font-weight:700;}
.kaki {text-align:center; padding:16px; font-size:14px; color:#5D6E68;}
</style>""", unsafe_allow_html=True)

# Badan, kaca, tiang, garis pintu, gagang pintu
bentuk_mobil = {
    'Sedan': ('M18 116 C14 104 16 91 26 85 C50 77 84 73 118 70 C146 49 176 35 214 32 C258 29 292 39 328 65 C374 69 424 77 446 90 C460 99 463 108 461 118 C460 126 454 128 446 128 L40 128 C26 128 20 126 18 116Z',
              'M136 69 C160 51 184 41 214 39 C252 37 280 45 310 66 C250 65 190 66 136 69Z',
              [168, 224], 'M228 68 C230 88 230 106 224 126 M140 70 C146 84 150 92 150 100 M316 68 C322 84 318 104 312 124', [(182, 86), (258, 86)]),
    'SUV': ('M20 112 C15 90 16 54 26 30 C31 17 44 12 66 11 H240 C268 11 286 22 318 56 C372 59 426 64 447 78 C460 88 464 102 461 116 C460 126 454 128 446 128 L40 128 C26 128 20 126 20 112Z',
            'M38 54 C40 32 50 22 72 21 H236 C260 21 274 30 298 56 L38 57Z',
            [112, 212], 'M216 58 C218 82 218 106 212 126 M116 58 C118 78 128 90 140 98 M306 58 C314 80 314 104 310 124', [(166, 72), (246, 72)]),
    'Pickup': ('M12 112 V64 C12 59 15 57 20 57 H192 C197 36 205 18 224 15 H278 C300 15 314 28 336 57 C384 60 428 66 447 79 C460 88 464 102 461 116 C460 126 454 128 446 128 L40 128 C26 128 20 126 12 112Z',
               'M203 57 C207 38 214 26 228 25 H274 C292 25 302 34 317 57Z',
               [258], 'M196 58 V126 M262 58 C264 82 264 106 260 126 M322 58 C328 80 324 104 318 124 M20 65 H192', [(218, 73), (282, 73)]),
    'Van': ('M16 112 V28 C16 13 24 8 40 8 H302 C328 8 344 20 372 54 C410 60 436 68 449 82 C460 92 464 104 461 116 C460 126 454 128 446 128 L40 128 C26 128 18 126 16 112Z',
            'M258 56 V20 H300 C320 20 334 30 354 56Z',
            [296], 'M250 14 V126 M146 14 V126 M362 58 C366 80 356 104 346 124 M20 66 H250', [(264, 74), (228, 74)])
}


def tulis(teks):
    st.markdown(teks, unsafe_allow_html=True)


def gambar_roda(x):
    jari = ''
    for sudut in np.arange(5) * 2 * np.pi / 5 - 0.3:
        for geser in [-0.2, 0.2]:
            jari += (f'<path d="M{x + 5 * np.cos(sudut):.1f} {122 + 5 * np.sin(sudut):.1f} L{x + 21 * np.cos(sudut + geser):.1f} '
                     f'{122 + 21 * np.sin(sudut + geser):.1f}" stroke="#E3EAE8" stroke-width="3.4" stroke-linecap="round"/>')
    return (f'<path d="M{x - 36} 130 C{x - 38} 78 {x + 38} 78 {x + 36} 130Z" fill="#050C0A"/><circle cx="{x}" cy="122" r="29.5" fill="#0D1211"/>'
            f'<circle cx="{x}" cy="122" r="23.5" fill="#1C2524" stroke="#AEB9B6" stroke-width="1.8"/><circle cx="{x}" cy="122" r="15" fill="#303B39"/>'
            f'{jari}<circle cx="{x}" cy="122" r="4.5" fill="#8C9996"/>')


@st.cache_data
def gambar(jenis, warna, pantulan=False):
    cat = warna if warna.startswith('#') else palet[warna][0]
    badan, kaca, tiang, pintu, gagang = bentuk_mobil[jenis]
    turun = 0 if jenis == 'Sedan' else -11
    tiang = ''.join(f'<path d="M{x} 6 h7 l3 66 h-9Z" fill="#070F0D"/>' for x in tiang)
    gagang = ''.join(f'<rect x="{x}" y="{y}" width="17" height="3.6" rx="1.8" fill="#fff" fill-opacity=".55"/>' for x, y in gagang)

    mobil = (f'<path d="{badan}" fill="{cat}"/><path d="{badan}" fill="url(#kilap)"/><g clip-path="url(#badan)">'
             '<path d="M0 104 C120 92 300 90 480 106 V140 H0Z" fill="#000" fill-opacity=".26"/><path d="M0 119 H480 V140 H0Z" fill="#050C0A" fill-opacity=".8"/>'
             f'<g transform="translate(0 {turun})"><path d="M20 88 C150 76 310 76 456 96" stroke="#fff" stroke-opacity=".55" stroke-width="2.2" fill="none"/>'
             '<path d="M60 78 C170 68 320 66 440 86 C320 74 180 74 60 78Z" fill="#fff" fill-opacity=".35"/></g><path d="M436 108 h30 v9 h-34z" fill="#050C0A"/></g>'
             f'<path d="{kaca}" fill="url(#kaca)" stroke="#070F0D" stroke-width="4" stroke-linejoin="round"/><g clip-path="url(#jendela)">{tiang}'
             '<path d="M170 80 L215 8 H240 L195 80Z M262 80 L300 8 H309 L271 80Z" fill="#fff" fill-opacity=".16"/></g>'
             f'<path d="{pintu}" stroke="#000" stroke-opacity=".38" stroke-width="1.3" fill="none"/>{gagang}<g transform="translate({38 if jenis == "Van" else 0} {turun})">'
             f'<path d="M308 70 q10 -9 20 -4 l-2 8 h-16z" fill="{cat}" stroke="#000" stroke-opacity=".4"/></g><g transform="translate(0 {turun})">'
             '<path d="M404 83 C426 84 444 90 452 99 L424 95Z" fill="#FFFBEA"/><path d="M18 90 C28 86 40 87 50 88 L46 95 L17 98Z" fill="#E5372A"/></g>'
             f'{gambar_roda(106)}{gambar_roda(376)}')
    bayangan = f'<g transform="translate(0 303) scale(1 -1)" opacity=".26" mask="url(#pudar)">{mobil}</g>' if pantulan else ''
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 4 480 {236 if pantulan else 160}" width="960" height="{472 if pantulan else 320}"><defs>'
           '<linearGradient id="kilap" x2="0" y2="1"><stop stop-color="#fff" stop-opacity=".6"/><stop offset=".3" stop-color="#fff" stop-opacity=".1"/>'
           '<stop offset=".55" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".45"/></linearGradient>'
           '<linearGradient id="kaca" x2=".3" y2="1"><stop stop-color="#A9C6D2"/><stop offset=".5" stop-color="#31474F"/><stop offset="1" stop-color="#0F1B1F"/></linearGradient>'
           '<radialGradient id="teduh"><stop stop-color="#000" stop-opacity=".7"/><stop offset="1" stop-opacity="0"/></radialGradient>'
           '<linearGradient id="arah" x2="0" y2="1"><stop offset=".55" stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient>'
           f'<mask id="pudar"><rect width="480" height="152" fill="url(#arah)"/></mask><clipPath id="badan"><path d="{badan}"/></clipPath>'
           f'<clipPath id="jendela"><path d="{kaca}"/></clipPath></defs>{bayangan}<ellipse cx="240" cy="150" rx="232" ry="9" fill="url(#teduh)"/>{mobil}</svg>')
    return f'<img src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}" alt="{jenis}">'


def latar_panggung(kunci, warna):
    _, terang, gelap = palet[warna]
    tulis(f'<style>.st-key-{kunci} {{--terang:{terang}; --gelap:{gelap}; --dasar:color-mix(in srgb, {gelap} 55%, black);}}</style>')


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


def tampilkan_mobil(jenis, warna, judul):
    tulis(f'<div class="sorot">{gambar(jenis, warna, True)}<div class="judul-mobil">{judul}</div></div>')


def tampilkan_harga(data):
    posisi = (data['perkiraan_harga'] - data['harga_bawah']) / (data['harga_atas'] - data['harga_bawah']) * 100
    kecelakaan = 'Kalau tidak pernah kecelakaan' if data['accident'] == 'Pernah' else 'Kalau pernah kecelakaan'
    pengaruh = {
        'Kalau 1 tahun lebih tua': data['harga_lebih_tua'],
        f'Kalau {angka(data["jarak_wajar"] * MIL_KE_KM)} km': data['harga_jarak_wajar'],
        kecelakaan: data['harga_kecelakaan']
    }
    tulis(f'<div class="sorot"><div class="angka">{rupiah(data["perkiraan_harga"])}</div>'
          f'<div class="kecil">Perkiraan harga, setara {dolar(data["perkiraan_harga"])}</div>'
          f'<div class="garis"><div class="titik" style="left:{posisi:.0f}%"></div></div>'
          f'<div class="dua"><span>{rupiah(data["harga_bawah"])}</span><span>{rupiah(data["harga_atas"])}</span></div>'
          '<div class="pengaruh">' + ''.join(f'<div>{judul}<b>{rupiah(harga)}</b></div>' for judul, harga in pengaruh.items()) + '</div></div>')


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


def ganti_pilihan(nama):
    state[nama] = state[f'pilih_{nama}'] or 'Semua'
    state.tampil = 9


def halaman_filter():
    def pilih(tempat, label, kolom, daftar, tulisan=str):
        # Nilai disimpan di state supaya tidak hilang saat pindah halaman
        if f'saring_{kolom}' not in state:
            state[f'saring_{kolom}'] = state.filter.get(kolom, 'Semua')
        daftar = ['Semua'] + [isi for isi in daftar if isi != 'Tidak tercatat']
        return tempat.selectbox(label, daftar, format_func=tulisan, key=f'saring_{kolom}')

    with st.form('form_cari'):
        atas = st.columns(5)
        bawah = st.columns(5, vertical_alignment='bottom')
        baru = {
            'harga_dari': pilih(atas[0], 'Harga dari', 'harga_dari', daftar_harga, tulis_juta),
            'harga_sampai': pilih(atas[1], 'Harga sampai', 'harga_sampai', daftar_harga, tulis_juta),
            'tahun_dari': pilih(atas[2], 'Tahun produksi dari', 'tahun_dari', daftar_tahun),
            'tahun_sampai': pilih(atas[3], 'Tahun produksi sampai', 'tahun_sampai', daftar_tahun),
            'brand': pilih(atas[4], 'Merek', 'brand', daftar_merek),
            'transmisi': pilih(bawah[0], 'Transmisi', 'transmisi', ['Otomatis', 'Manual']),
            'fuel_type': pilih(bawah[1], 'Bahan bakar', 'fuel_type', daftar_bbm, lambda isi: nama_bbm.get(isi, isi)),
            'warna_luar': pilih(bawah[2], 'Warna', 'warna_luar', daftar_warna),
            'accident': pilih(bawah[3], 'Kecelakaan', 'accident', ['Tidak ada', 'Pernah'])
        }
        if bawah[4].form_submit_button('Cari mobil'):
            if terbalik(baru['harga_dari'], baru['harga_sampai']):
                st.error('"Harga dari" tidak boleh lebih besar dari "Harga sampai".')
            elif terbalik(baru['tahun_dari'], baru['tahun_sampai']):
                st.error('"Tahun produksi dari" tidak boleh lebih besar dari "Tahun produksi sampai".')
            else:
                state.filter = baru
                state.tampil = 9


def tampilkan_pilihan():
    if state.pilihan:
        jumlah = len(state.pilihan)
        tulis(f'<div class="pilihan">{jumlah} dari 3 mobil dipilih</div>')
        kolom = st.columns(4)
        for posisi, nomor in enumerate(state.pilihan):
            mobil = df.loc[nomor]
            kolom[posisi].button(f'✕ {mobil["brand"]} {mobil["model"]}', key=f'lain_hapus_{nomor}', on_click=hapus, args=(nomor,))
        if jumlah >= 2:
            kolom[3].button('Bandingkan', key='ke_banding', on_click=pindah, args=('banding',))


def tampilkan_kartu(nomor):
    mobil = df.loc[nomor]
    with st.container(key=f'kartu-{kode_warna(mobil["warna_luar"])}-{nomor}'):
        tulis(f'<div class="mobil"><div class="nama">{nama_mobil(mobil)}</div>'
              f'<div class="harga">{rupiah(mobil["perkiraan_harga"])}</div><div class="kecil">Setara {dolar(mobil["perkiraan_harga"])}</div>'
              f'{gambar(mobil["jenis"], mobil["warna_luar"])}<div class="data"><span>{mobil["model_year"]}</span><span>{angka(mobil["jarak_km"])} km</span>'
              f'<span>{nama_bbm.get(mobil["fuel_type"], mobil["fuel_type"])}</span></div></div>')
        st.button('Lihat detail', key=f'detail_{nomor}', on_click=pindah, args=('detail', nomor))


def halaman_daftar():
    with st.container(key='pembuka'):
        tulis(f'<div class="poster"><div class="judul">MONEY HUNTER</div><div class="lantai"></div>{gambar("Sedan", "#F5A623", True)}'
              f'<div class="jumlah" style="left:var(--sisi)"><b>{angka(len(df))}</b>mobil</div>'
              f'<div class="jumlah" style="right:var(--sisi); text-align:right"><b>{len(daftar_merek)}</b>merek</div></div>')
        halaman_filter()

    with st.container(key='isi'):
        tampilkan_pilihan()

        for nama in ['jenis', 'urut']:
            if f'pilih_{nama}' not in state:
                state[f'pilih_{nama}'] = state[nama]
        judul, jenis, urutan = st.columns([1.2, 2.4, 1], vertical_alignment='center')
        jenis.pills('Jenis mobil', ['Semua', 'Sedan', 'SUV', 'Pickup', 'Van'], key='pilih_jenis', label_visibility='collapsed',
                    on_change=ganti_pilihan, args=('jenis',))
        urutan.selectbox('Urutkan', ['Terbaru', 'Termurah', 'Jarak terendah'], key='pilih_urut', label_visibility='collapsed',
                         on_change=ganti_pilihan, args=('urut',))
        hasil = cari_mobil({**state.filter, 'jenis': state.jenis}, state.urut)
        judul.subheader(f'{angka(len(hasil))} mobil')

        if len(hasil) == 0:
            st.info('Tidak ada mobil yang cocok.')

        nomor_tampil = hasil.index[:state.tampil]
        for mulai in range(0, len(nomor_tampil), 3):
            for kolom, nomor in zip(st.columns(3), nomor_tampil[mulai:mulai + 3]):
                with kolom:
                    tampilkan_kartu(nomor)

        if len(hasil) > state.tampil:
            st.button('Tampilkan lebih banyak', key='lain_tampil', on_click=tambah_tampil)


def halaman_detail():
    nomor = state.aktif
    mobil = df.loc[nomor]
    latar_panggung('panggung_beli', mobil['warna_luar'])
    with st.container(key='panggung_beli'):
        kiri, kanan = st.columns([1, 1.9], gap='large')
        with kiri:
            st.button('Kembali ke daftar', key='lain_kembali', on_click=pindah, args=('daftar',))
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
            with st.container(key='panel_data'):
                tulis('<table class="tabel">' + ''.join(f'<tr><th>{judul}</th><td>{isi}</td></tr>' for judul, isi in data.items()) + '</table>')
            if nomor in state.pilihan:
                st.button('Hapus dari perbandingan', key='lain_batal', on_click=hapus, args=(nomor,))
            elif len(state.pilihan) >= 3:
                st.button('Sudah 3 mobil dipilih', key='penuh', disabled=True)
            else:
                st.button('Tambah ke perbandingan', key='tambah', on_click=tambah, args=(nomor,))

        with kanan:
            tampilkan_mobil(mobil['jenis'], mobil['warna_luar'], nama_mobil(mobil))
            tampilkan_harga(mobil)


def halaman_banding():
    mobil = [df.loc[nomor] for nomor in state.pilihan]

    termurah = min(m['perkiraan_harga'] for m in mobil)
    terendah = min(m['jarak_km'] for m in mobil)
    satuan_sama = len({m['satuan'] for m in mobil}) == 1 and all(pd.notnull(m['konsumsi']) for m in mobil)
    teririt = max(m['konsumsi'] for m in mobil) if satuan_sama else None

    def tandai(teks, unggul):
        return f'<span class="unggul">{teks}</span>' if unggul else teks

    baris = {
        '': [f'{gambar(m["jenis"], m["warna_luar"])}<b>{nama_mobil(m)}</b>' for m in mobil],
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
    with st.container(key='isi'):
        st.columns(4)[0].button('Kembali ke daftar', key='lain_kembali', on_click=pindah, args=('daftar',))
        st.subheader('Bandingkan mobil')
        tulis('<div class="banding"><table class="tabel" style="table-layout:fixed">' + ''.join(
            f'<tr><th>{judul}</th>' + ''.join(f'<td>{isi}</td>' for isi in kolom) + '</tr>' for judul, kolom in baris.items()) + '</table></div>')

        kolom = st.columns(len(mobil) + 1)
        for posisi, nomor in enumerate(state.pilihan):
            kolom[posisi + 1].button('Hapus', key=f'lain_hapus_{nomor}', on_click=hapus, args=(nomor,))


# ============================================================
# BAGIAN 6: HALAMAN PENJUAL
# ============================================================
def isi_otomatis(kolom, data):
    return data[kolom].mode()[0]


def formulir_jual():
    satu, dua = st.columns(2)
    merek = satu.selectbox('Merek', daftar_merek, index=daftar_merek.index('Toyota'), key='jual_merek')
    data_merek = df[df['brand'] == merek]
    model = dua.selectbox('Model', sorted(data_merek['model'].unique()), key=f'jual_model_{merek}')
    data_model = data_merek[data_merek['model'] == model]
    kunci = f'{merek}_{model}'

    satu, dua = st.columns([1, 1.8])
    tahun_merek = [t for t in daftar_tahun if data_merek['model_year'].min() <= t <= data_merek['model_year'].max()]
    tahun_tengah = min(tahun_merek, key=lambda t: abs(t - data_model['model_year'].median()))
    tahun = satu.selectbox('Tahun produksi', tahun_merek, index=tahun_merek.index(tahun_tengah), key=f'tahun_{kunci}')
    jarak = dua.selectbox('Jarak tempuh', pilihan_jarak(tahun), index=None, placeholder='Pilih jarak',
                          format_func=lambda isi: f'{angka(isi[0])} - {angka(isi[1])} km', key=f'jarak_{kunci}_{tahun}')

    mesin = st.selectbox('Mesin', data_model['engine'].value_counts().index.tolist(), key=f'mesin_{kunci}')
    data_mesin = data_model[data_model['engine'] == mesin]

    satu, dua = st.columns(2)
    bbm = satu.selectbox('Bahan bakar', daftar_bbm, index=daftar_bbm.index(isi_otomatis('fuel_type', data_mesin)),
                         format_func=lambda isi: nama_bbm.get(isi, isi), key=f'bbm_{kunci}_{mesin}')
    daftar_transmisi = ['Otomatis', 'Manual', 'Tidak tercatat']
    transmisi = dua.selectbox('Transmisi', daftar_transmisi, index=daftar_transmisi.index(isi_otomatis('transmisi', data_mesin)),
                              key=f'transmisi_{kunci}_{mesin}')

    satu, dua = st.columns(2)
    warna_luar = satu.selectbox('Warna luar', daftar_warna, index=daftar_warna.index(isi_otomatis('warna_luar', data_model)), key=f'luar_{kunci}')
    warna_dalam = dua.selectbox('Warna dalam', daftar_warna_dalam, index=daftar_warna_dalam.index(isi_otomatis('warna_dalam', data_model)), key=f'dalam_{kunci}')
    accident = st.selectbox('Kecelakaan', ['Tidak ada', 'Pernah', 'Tidak tercatat'], key=f'kecelakaan_{kunci}')

    mobil = {
        'umur': TAHUN_TERBARU - tahun,
        'milage': sum(jarak) / 2 / MIL_KE_KM if jarak else None,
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
    if st.button('Cek harga', key='cek_harga'):
        if jarak is None:
            st.error('Pilih jarak tempuh dulu.')
        else:
            state.hasil = {'mobil': mobil, 'data': cek_harga(mobil)}
    return mobil, tahun, isi_otomatis('jenis', data_model), data_model


def halaman_jual():
    wadah = st.container(key='panggung_jual')
    kiri, kanan = wadah.columns([1, 1.9], gap='large')
    with kiri:
        with st.container(key='panel_jual'):
            mobil, tahun, jenis, data_model = formulir_jual()

    latar_panggung('panggung_jual', mobil['warna_luar'])
    with kanan:
        tampilkan_mobil(jenis, mobil['warna_luar'], html.escape(f'{mobil["brand"]} {mobil["model"]} {tahun}'))
        # Hasil hanya tampil kalau isian belum diubah
        if state.hasil and str(state.hasil['mobil']) == str(mobil):
            tampilkan_harga(state.hasil['data'])
            serupa = data_model.loc[(data_model['model_year'] - tahun).abs().sort_values(kind='stable').index[:3]]
            st.subheader('Mobil serupa di data')
            tulis('<table class="tabel"><tr><th>Tahun</th><th>Jarak tempuh</th><th>Harga iklan</th></tr>' + ''.join(
                f'<tr><td>{m["model_year"]}</td><td>{angka(m["jarak_km"])} km</td><td><b>{rupiah(m["price"])}</b></td></tr>'
                for _, m in serupa.iterrows()) + '</table>')


# ============================================================
# BAGIAN 7: APLIKASI
# ============================================================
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

tulis(f'<div class="kaki">Harga pasar Amerika, kurs {TAHUN_TERBARU}: Rp{angka(KURS)} per dolar</div>')
