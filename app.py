import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Prediksi Stroke",
    page_icon="🩺",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load("stroke_model.pkl")


model = load_model()

# Isi dengan hasil evaluasi dari notebook kamu (opsional, tampil di tab "Tentang Model").
# Contoh: {"Akurasi": "0.78", "Precision": "0.12", "Recall": "0.80", "F1-score": "0.21"}
METRIK_MODEL = {
    "Accuracy": "0.7456",
    "Precision": "0.1379",
    "Recall": "0.8000",
    "F1-Score": "0.2353"
}

# ==========================================
# 2. DESAIN TAMPILAN
# ==========================================

st.markdown("""
<style>
.stApp { background-color: #F5F8FC; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1150px; }

h1, h2, h3 { color: #153B63 !important; }
.stApp label, .stMarkdown p, .stMarkdown li { color: #26364D; }

/* Hero */
.hero {
    background: linear-gradient(120deg, #123B63 0%, #2563EB 100%);
    padding: 34px 38px;
    border-radius: 20px;
    margin-bottom: 18px;
    box-shadow: 0 10px 28px rgba(37, 99, 235, 0.25);
}
.hero h1 { color: #FFFFFF !important; font-size: 36px; margin: 0 0 8px 0; }
.hero p { color: #EAF2FF !important; font-size: 16px; margin: 0; line-height: 1.6; }

/* Kartu statistik */
.stat-card {
    background: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 14px;
    padding: 14px 16px;
    text-align: center;
    box-shadow: 0 2px 8px rgba(21, 59, 99, 0.06);
}
.stat-card .angka { color: #2563EB; font-size: 20px; font-weight: 700; }
.stat-card .label { color: #64748B; font-size: 13px; }

/* Judul bagian */
.section-title {
    color: #153B63;
    font-size: 22px;
    font-weight: 700;
    margin: 14px 0 6px 0;
}

/* Kotak informasi */
.note {
    background-color: #E8F1FC;
    padding: 14px 16px;
    border-left: 5px solid #2563EB;
    border-radius: 8px;
    margin: 10px 0;
    color: #17324F;
    font-size: 14px;
}

/* Kartu hasil */
.verdict {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 22px 24px;
    border: 1px solid #E1E8F0;
    box-shadow: 0 4px 16px rgba(21, 59, 99, 0.08);
}
.verdict .kecil { color: #64748B; font-size: 13px; letter-spacing: 1px; text-transform: uppercase; }
.verdict .besar { font-size: 30px; font-weight: 800; margin: 4px 0 10px 0; }
.verdict p { color: #26364D; font-size: 15px; line-height: 1.6; margin: 0; }

/* Tab */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background: #FFFFFF;
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
    font-weight: 600;
}

/* Tombol */
.stButton button, .stFormSubmitButton button, .stDownloadButton button {
    background-color: #2563EB;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 18px;
}
.stFormSubmitButton button { width: 100%; }
.stButton button:hover, .stFormSubmitButton button:hover, .stDownloadButton button:hover {
    background-color: #1749B5;
    color: #FFFFFF !important;
}

/* Metric */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #E1E8F0;
}

.stCaption { color: #64748B !important; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. FUNGSI BANTU
# ==========================================

NAMA_FITUR = {
    "age": "Usia",
    "bmi": "BMI",
    "avg_glucose_level": "Kadar glukosa",
    "hypertension": "Hipertensi",
    "heart_disease": "Penyakit jantung",
}


def bersihkan_nama(nama):
    nama = str(nama).split("__")[-1]
    return NAMA_FITUR.get(nama, nama.replace("_", " "))


def buat_gauge(nilai, judul, maks, zona, satuan=""):
    """Gauge dengan zona warna. zona = [(batas_awal, warna), ...]"""
    maks = max(maks, nilai * 1.1)
    steps = []
    for i, (awal, warna) in enumerate(zona):
        akhir = zona[i + 1][0] if i + 1 < len(zona) else maks
        steps.append({"range": [awal, akhir], "color": warna})

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=nilai,
        number={"suffix": satuan, "font": {"size": 36, "color": "#153B63"}},
        title={"text": judul, "font": {"size": 16, "color": "#26364D"}},
        gauge={
            "axis": {"range": [0, maks]},
            "bar": {"color": "#153B63", "thickness": 0.28},
            "steps": steps,
            "borderwidth": 0,
        },
    ))
    fig.update_layout(
        height=270,
        margin=dict(l=25, r=25, t=60, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def grafik_checklist(h):
    """Checklist faktor risiko umum (berdasarkan input, bukan output model)."""
    glukosa = h["glukosa"]
    item = [
        ("Usia ≥ 60 tahun", h["usia"] >= 60),
        ("Hipertensi", h["hipertensi"] == 1),
        ("Penyakit jantung", h["jantung"] == 1),
        ("BMI ≥ 25", h["bmi"] >= 25),
        ("Glukosa > 140 mg/dL", (not pd.isna(glukosa)) and glukosa > 140),
        ("Merokok / pernah merokok", h["merokok"] in ("smokes", "formerly smoked")),
    ]
    label = [i[0] for i in item][::-1]
    ada = [i[1] for i in item][::-1]

    fig = go.Figure(go.Bar(
        x=[1] * len(item),
        y=label,
        orientation="h",
        marker_color=["#DC2626" if a else "#BBF7D0" for a in ada],
        text=["Ada" if a else "Tidak ada" for a in ada],
        textposition="inside",
        insidetextanchor="middle",
        textfont={"color": "#0F172A", "size": 13},
    ))
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis={"visible": False},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    jumlah = sum(ada)
    return fig, jumlah, len(item)


def hitung_kontribusi(mdl, data, top=8):
    """Kontribusi tiap fitur = nilai fitur (setelah preprocessing) x koefisien Logistic Regression."""
    try:
        pre = mdl[:-1]
        clf = mdl[-1]
        X = pre.transform(data)
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=float)[0]
        nama = pre.get_feature_names_out()
        kontribusi = X * clf.coef_[0]
        df = pd.DataFrame({
            "fitur": [bersihkan_nama(n) for n in nama],
            "kontribusi": kontribusi,
        })
        urut = df["kontribusi"].abs().sort_values(ascending=False).index
        return df.loc[urut].head(top).iloc[::-1]
    except Exception:
        return None


def grafik_kontribusi(df):
    fig = go.Figure(go.Bar(
        x=df["kontribusi"],
        y=df["fitur"],
        orientation="h",
        marker_color=["#DC2626" if v > 0 else "#16A34A" for v in df["kontribusi"]],
    ))
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=10, b=40),
        xaxis_title="← menurunkan skor stroke | menaikkan skor stroke →",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.add_vline(x=0, line_width=1, line_color="#64748B")
    return fig


# ==========================================
# 4. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🩺 Prediksi Stroke</h1>
    <p>
        Sistem klasifikasi berbasis Machine Learning untuk memperkirakan
        kategori stroke dari karakteristik dan data kesehatan pengguna,
        lengkap dengan probabilitas, visualisasi, dan analisis faktor.
    </p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
for kol, angka, label in [
    (c1, "Logistic Regression", "Algoritma"),
    (c2, "10", "Fitur input"),
    (c3, "Kelas 0 / 1", "Keluaran model"),
    (c4, "Pipeline", "Preprocessing + model"),
]:
    kol.markdown(
        f'<div class="stat-card"><div class="angka">{angka}</div>'
        f'<div class="label">{label}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")
st.info(
    "Aplikasi ini merupakan proyek pembelajaran Machine Learning. "
    "Hasilnya bukan diagnosis medis dan tidak dapat menggantikan "
    "pemeriksaan tenaga kesehatan."
)

with st.sidebar:
    st.markdown("### 📌 Cara Penggunaan")
    st.markdown(
        "1. Buka tab **Prediksi** dan isi data.\n"
        "2. Tekan **Proses Prediksi**.\n"
        "3. Lihat hasil dan probabilitas.\n"
        "4. Buka tab **Analisis Hasil** untuk grafik.\n"
        "5. Unduh ringkasan dalam format CSV."
    )
    st.divider()
    st.caption("Hasil model bukan diagnosis medis.")

tab_prediksi, tab_analisis, tab_model = st.tabs(
    ["🔍 Prediksi", "📊 Analisis Hasil", "ℹ️ Tentang Model"]
)

# ==========================================
# 5. TAB PREDIKSI: FORM INPUT
# ==========================================

with tab_prediksi:

    st.markdown('<div class="section-title">👤 Data Pengguna</div>', unsafe_allow_html=True)
    st.write("Masukkan informasi sesuai data yang kamu miliki.")

    # Radio diletakkan DI LUAR form agar input glukosa langsung muncul/hilang saat dipilih
    tahu_glukosa = st.radio(
        "Apakah kamu mengetahui hasil pemeriksaan kadar glukosa?",
        ["Ya, saya tahu", "Belum tahu"],
        horizontal=True,
    )

    with st.form("form_prediksi"):

        col1, col2 = st.columns(2)

        with col1:
            gender_pilihan = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan", "Lainnya"])
            usia = st.number_input("Usia (tahun)", min_value=0, max_value=120, value=30)
            hipertensi_pilihan = st.selectbox("Apakah memiliki hipertensi?", ["Tidak", "Ya"])
            jantung_pilihan = st.selectbox("Apakah memiliki penyakit jantung?", ["Tidak", "Ya"])
            menikah_pilihan = st.selectbox("Status Pernikahan", ["Belum menikah", "Sudah menikah"])

        with col2:
            pekerjaan_pilihan = st.selectbox(
                "Jenis Pekerjaan",
                ["Swasta", "Wiraswasta", "PNS", "Anak-anak", "Belum pernah bekerja"],
            )
            tempat_pilihan = st.selectbox("Tempat Tinggal", ["Perkotaan", "Pedesaan"])
            merokok_pilihan = st.selectbox(
                "Status Merokok",
                ["Tidak pernah merokok", "Pernah merokok", "Masih merokok", "Tidak diketahui"],
            )

        st.divider()
        st.markdown('<div class="section-title">📏 Data Fisik</div>', unsafe_allow_html=True)
        st.caption("BMI dihitung otomatis berdasarkan berat dan tinggi badan.")

        col3, col4 = st.columns(2)
        with col3:
            berat = st.number_input("Berat Badan (kg)", min_value=1.0, max_value=300.0, value=60.0, step=0.5)
        with col4:
            tinggi = st.number_input("Tinggi Badan (cm)", min_value=30.0, max_value=250.0, value=165.0, step=0.5)

        st.markdown(
            '<div class="note"><b>Apa itu BMI?</b><br>'
            'BMI (Indeks Massa Tubuh) adalah perbandingan berat badan dengan '
            'kuadrat tinggi badan. Aplikasi menghitungnya secara otomatis.</div>',
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown('<div class="section-title">🩸 Kadar Glukosa</div>', unsafe_allow_html=True)

        if tahu_glukosa == "Ya, saya tahu":
            glukosa = st.number_input(
                "Rata-rata Kadar Glukosa (mg/dL)",
                min_value=1.0, max_value=500.0, value=100.0, step=1.0,
            )
        else:
            glukosa = np.nan
            st.caption(
                "Nilai dianggap belum diketahui dan ditangani oleh "
                "preprocessing pada pipeline model."
            )

        st.markdown(
            '<div class="note"><b>Catatan:</b><br>'
            'Jangan menebak kadar glukosa. Jika belum ada hasil pemeriksaan, '
            'pilih "Belum tahu". Prediksi bisa kurang akurat bila sebagian '
            'data tidak tersedia.</div>',
            unsafe_allow_html=True,
        )

        tombol_prediksi = st.form_submit_button("🔍 Proses Prediksi")

    # ------------------------------------------
    # PROSES PREDIKSI
    # ------------------------------------------
    if tombol_prediksi:
        bmi = berat / ((tinggi / 100) ** 2)

        gender = {"Laki-laki": "Male", "Perempuan": "Female", "Lainnya": "Other"}[gender_pilihan]
        hipertensi = 1 if hipertensi_pilihan == "Ya" else 0
        penyakit_jantung = 1 if jantung_pilihan == "Ya" else 0
        menikah = "Yes" if menikah_pilihan == "Sudah menikah" else "No"
        pekerjaan = {
            "Swasta": "Private",
            "Wiraswasta": "Self-employed",
            "PNS": "Govt_job",
            "Anak-anak": "children",
            "Belum pernah bekerja": "Never_worked",
        }[pekerjaan_pilihan]
        tempat_tinggal = {"Perkotaan": "Urban", "Pedesaan": "Rural"}[tempat_pilihan]
        merokok = {
            "Tidak pernah merokok": "never smoked",
            "Pernah merokok": "formerly smoked",
            "Masih merokok": "smokes",
            "Tidak diketahui": "Unknown",
        }[merokok_pilihan]

        input_data = pd.DataFrame([{
            "gender": gender,
            "age": usia,
            "hypertension": hipertensi,
            "heart_disease": penyakit_jantung,
            "ever_married": menikah,
            "work_type": pekerjaan,
            "Residence_type": tempat_tinggal,
            "avg_glucose_level": glukosa,
            "bmi": bmi,
            "smoking_status": merokok,
        }])

        hasil = int(model.predict(input_data)[0])

        try:
            proba = float(model.predict_proba(input_data)[0][1])
        except Exception:
            proba = None

        ringkasan = pd.DataFrame({
            "Informasi": [
                "Jenis Kelamin", "Usia", "Hipertensi", "Penyakit Jantung",
                "Status Pernikahan", "Pekerjaan", "Tempat Tinggal", "Status Merokok",
                "Berat Badan", "Tinggi Badan", "BMI", "Kadar Glukosa",
                "Hasil Model", "Probabilitas Stroke",
            ],
            "Nilai": [
                gender_pilihan, f"{usia} tahun", hipertensi_pilihan, jantung_pilihan,
                menikah_pilihan, pekerjaan_pilihan, tempat_pilihan, merokok_pilihan,
                f"{berat} kg", f"{tinggi} cm", f"{bmi:.2f}",
                f"{glukosa:.1f} mg/dL" if not pd.isna(glukosa) else "Tidak diketahui",
                "Stroke (kelas 1)" if hasil == 1 else "Tidak Stroke (kelas 0)",
                f"{proba * 100:.1f}%" if proba is not None else "-",
            ],
        })

        st.session_state["hasil"] = {
            "hasil": hasil,
            "proba": proba,
            "bmi": bmi,
            "usia": usia,
            "glukosa": glukosa,
            "hipertensi": hipertensi,
            "jantung": penyakit_jantung,
            "merokok": merokok,
            "input_data": input_data,
            "ringkasan": ringkasan,
        }

    # ------------------------------------------
    # TAMPILKAN HASIL
    # ------------------------------------------
    h = st.session_state.get("hasil")
    if h:
        st.divider()
        st.markdown('<div class="section-title">📊 Hasil Prediksi</div>', unsafe_allow_html=True)

        kiri, kanan = st.columns([1.1, 1])

        with kiri:
            if h["hasil"] == 1:
                warna, judul = "#DC2626", "Stroke (kelas 1)"
                teks = (
                    "Model mengklasifikasikan data yang dimasukkan ke dalam kelas stroke. "
                    "Hasil ini bukan diagnosis. Jika memiliki kekhawatiran, "
                    "konsultasikan dengan tenaga kesehatan."
                )
            else:
                warna, judul = "#16A34A", "Tidak Stroke (kelas 0)"
                teks = (
                    "Model mengklasifikasikan data yang dimasukkan ke dalam kelas tidak stroke. "
                    "Hasil ini bukan jaminan bahwa seseorang bebas dari risiko stroke."
                )
            st.markdown(
                f'<div class="verdict" style="border-left:8px solid {warna};">'
                f'<div class="kecil">Hasil Model</div>'
                f'<div class="besar" style="color:{warna};">{judul}</div>'
                f'<p>{teks}</p></div>',
                unsafe_allow_html=True,
            )
            st.write("")
            st.caption("Lihat tab **Analisis Hasil** untuk grafik BMI, glukosa, dan faktor yang memengaruhi.")

        with kanan:
            if h["proba"] is not None:
                fig = buat_gauge(
                    h["proba"] * 100,
                    "Probabilitas Kelas Stroke",
                    100,
                    [(0, "#BBF7D0"), (30, "#FEF08A"), (60, "#FECACA")],
                    satuan="%",
                )
                st.plotly_chart(fig)
                st.caption("Warna zona hanya ilustrasi visual, bukan batas klinis.")
            else:
                st.info("Model tidak menyediakan probabilitas.")

# ==========================================
# 6. TAB ANALISIS HASIL
# ==========================================

with tab_analisis:
    h = st.session_state.get("hasil")

    if not h:
        st.info("Belum ada hasil. Isi data dan tekan **Proses Prediksi** di tab Prediksi terlebih dahulu.")
    else:
        st.markdown('<div class="section-title">📈 Visualisasi Data Pengguna</div>', unsafe_allow_html=True)

        g1, g2 = st.columns(2)

        with g1:
            fig_bmi = buat_gauge(
                h["bmi"], "Indeks Massa Tubuh (BMI)", 45,
                [(0, "#BFDBFE"), (18.5, "#BBF7D0"), (25, "#FEF08A"), (30, "#FECACA")],
            )
            st.plotly_chart(fig_bmi)
            if h["usia"] >= 18:
                bmi = h["bmi"]
                if bmi < 18.5:
                    kategori = "Berat badan kurang"
                elif bmi < 25:
                    kategori = "Rentang normal"
                elif bmi < 30:
                    kategori = "Berat badan berlebih"
                else:
                    kategori = "Obesitas"
                st.caption(f"Kategori BMI dewasa: **{kategori}**")
            else:
                st.caption("Kategori BMI dewasa tidak digunakan untuk pengguna di bawah 18 tahun.")

        with g2:
            if not pd.isna(h["glukosa"]):
                fig_glu = buat_gauge(
                    h["glukosa"], "Kadar Glukosa (mg/dL)", 300,
                    [(0, "#BFDBFE"), (70, "#BBF7D0"), (140, "#FEF08A"), (200, "#FECACA")],
                )
                st.plotly_chart(fig_glu)
                st.caption("Zona: rendah, normal, tinggi, sangat tinggi (rentang umum untuk ilustrasi).")
            else:
                st.metric("Kadar Glukosa", "Belum diketahui")
                st.info("Grafik tidak ditampilkan karena nilai glukosa belum tersedia.")

        st.divider()

        a1, a2 = st.columns(2)

        with a1:
            st.markdown('<div class="section-title">✅ Checklist Faktor Risiko</div>', unsafe_allow_html=True)
            fig_cek, jumlah, total = grafik_checklist(h)
            st.plotly_chart(fig_cek)
            st.caption(
                f"{jumlah} dari {total} faktor risiko umum terpenuhi. "
                "Ini ringkasan dari data input, bukan keluaran model."
            )

        with a2:
            st.markdown('<div class="section-title">🧠 Faktor yang Memengaruhi Model</div>', unsafe_allow_html=True)
            df_kontrib = hitung_kontribusi(model, h["input_data"])
            if df_kontrib is not None:
                st.plotly_chart(grafik_kontribusi(df_kontrib))
                st.caption(
                    "Dihitung dari koefisien Logistic Regression dikali nilai fitur "
                    "setelah preprocessing. Merah menaikkan skor stroke, hijau menurunkan."
                )
            else:
                st.info("Analisis faktor tidak tersedia untuk struktur model ini.")

        st.divider()
        st.markdown('<div class="section-title">📝 Ringkasan Data yang Diproses</div>', unsafe_allow_html=True)
        st.dataframe(h["ringkasan"], hide_index=True)

        st.download_button(
            "⬇️ Unduh Ringkasan (CSV)",
            data=h["ringkasan"].to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_prediksi_stroke.csv",
            mime="text/csv",
        )
        st.caption("Data hanya digunakan untuk menjalankan prediksi pada aplikasi.")

# ==========================================
# 7. TAB TENTANG MODEL
# ==========================================

with tab_model:
    st.markdown('<div class="section-title">🔄 Alur Sistem</div>', unsafe_allow_html=True)
    st.graphviz_chart("""
    digraph {
        rankdir=LR;
        node [shape=box, style="rounded,filled", fillcolor="#E8F1FC",
              color="#2563EB", fontname="Helvetica", fontsize=11];
        edge [color="#64748B"];
        "Input pengguna" -> "Hitung BMI" -> "Preprocessing\\n(pipeline)" -> "Logistic Regression" -> "Kelas 0/1\\n+ probabilitas";
    }
    """)

    st.markdown('<div class="section-title">📚 Fitur yang Digunakan</div>', unsafe_allow_html=True)
    st.dataframe(
        pd.DataFrame({
            "Fitur": [
                "gender", "age", "hypertension", "heart_disease", "ever_married",
                "work_type", "Residence_type", "avg_glucose_level", "bmi", "smoking_status",
            ],
            "Arti": [
                "Jenis kelamin", "Usia (tahun)", "Riwayat hipertensi (0/1)",
                "Riwayat penyakit jantung (0/1)", "Status pernikahan",
                "Jenis pekerjaan", "Tempat tinggal (kota/desa)",
                "Rata-rata kadar glukosa darah (mg/dL)",
                "Indeks massa tubuh (dihitung otomatis)", "Status merokok",
            ],
        }),
        hide_index=True,
    )

    if METRIK_MODEL:
        st.markdown('<div class="section-title">🎯 Evaluasi Model</div>', unsafe_allow_html=True)
        kolom = st.columns(len(METRIK_MODEL))
        for k, (nama, nilai) in zip(kolom, METRIK_MODEL.items()):
            k.metric(nama, nilai)

    st.markdown('<div class="section-title">⚠️ Keterbatasan</div>', unsafe_allow_html=True)
    st.markdown("""
    - Model dilatih pada dataset pembelajaran, sehingga tidak mewakili seluruh populasi.
    - Dataset stroke umumnya tidak seimbang (kasus stroke jauh lebih sedikit), sehingga metrik seperti recall dan F1-score perlu diperhatikan, bukan hanya akurasi.
    - Nilai yang kosong (misalnya glukosa) ditangani oleh preprocessing, tetapi dapat menurunkan keandalan prediksi.
    - Hasil bukan diagnosis, pemeriksaan, atau dasar penentuan pengobatan.
    """)

st.divider()
st.caption("Proyek Machine Learning Klasifikasi Stroke | Python, scikit-learn & Streamlit")