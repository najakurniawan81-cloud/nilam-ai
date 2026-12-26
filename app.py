import streamlit as st
from ultralytics import YOLO
from supabase import create_client
from PIL import Image
import numpy as np
import pandas as pd
import os
import io

# ==========================================
# 1. KONFIGURASI WEBSITE
# ==========================================

st.set_page_config(
    page_title="NILAM AI - Monitoring Tanaman",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. DESAIN WEBSITE
# ==========================================

st.markdown("""
<style>

/* Background */
.stApp {
    background-color: #F5F8F5;
}

/* Judul */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #176B3A;
}

.sub-title {
    font-size: 15px;
    color: #68776B;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #E8F1E9;
}

/* Kartu statistik */
.stat-card {
    background: white;
    border: 1px solid #DCE8DE;
    border-radius: 14px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}

.stat-number {
    font-size: 30px;
    font-weight: bold;
    color: #176B3A;
}

.stat-label {
    font-size: 14px;
    color: #657468;
}

.section-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #DCE8DE;
}

.footer {
    text-align: center;
    color: #7B897E;
    font-size: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. HEADER WEBSITE
# ==========================================

st.markdown("""
<div class="main-title">🌿 NILAM AI</div>
<div class="sub-title">
Sistem Monitoring Kesehatan Tanaman Nilam Aceh
Berbasis Pengolahan Citra Digital
</div>
""", unsafe_allow_html=True)

st.write("")

# ==========================================
# 4. KONEKSI DATABASE SUPABASE
# ==========================================

@st.cache_resource
def koneksi_supabase():
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)


try:
    supabase = koneksi_supabase()
except Exception as e:
    st.error("Koneksi Supabase gagal. Periksa file .streamlit/secrets.toml.")
    st.code(str(e))
    st.stop()


def ambil_riwayat():
    """Mengambil seluruh riwayat deteksi dari tabel Supabase."""
    try:
        response = (
            supabase
            .table("riwayat_deteksi")
            .select("*")
            .order("tanggal_deteksi", desc=True)
            .execute()
        )
        return response.data or []
    except Exception as e:
        st.error(f"Gagal mengambil riwayat dari Supabase: {e}")
        return []


def simpan_riwayat(nama_file, hasil_prediksi, confidence):
    """Menyimpan hasil klasifikasi ke tabel Supabase."""
    data = {
        "nama_file": nama_file,
        "hasil_prediksi": hasil_prediksi,
        "confidence": round(float(confidence) * 100, 2)
    }

    response = (
        supabase
        .table("riwayat_deteksi")
        .insert(data)
        .execute()
    )
    return response.data


# ==========================================
# 5. MEMUAT MODEL YOLO
# ==========================================

MODEL_PATH = "model/best.pt"


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


if not os.path.exists(MODEL_PATH):
    st.error("File model/best.pt tidak ditemukan!")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# ==========================================
# 6. MENYIAPKAN SESSION STATE
# ==========================================

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ==========================================
# 7. SIDEBAR NAVIGASI
# ==========================================

st.sidebar.markdown("""
# 🌿 NILAM AI
### Monitoring Tanaman Nilam
""")

st.sidebar.divider()

menu = st.sidebar.radio(
    "NAVIGASI MENU",
    [
        "Dashboard",
        "Deteksi Tanaman",
        "Riwayat Deteksi",
        "Informasi Kelas"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("""
**Informasi Sistem**

Model: YOLO Classification

Kelas: 2 Kategori

Dataset: 100 Gambar
""")

st.sidebar.divider()

st.sidebar.caption("© 2026 NILAM AI")

# ==========================================
# 8. DASHBOARD
# ==========================================

if menu == "Dashboard":

    st.title("Dashboard Monitoring")

    st.write(
        "Selamat datang di sistem monitoring "
        "kesehatan tanaman nilam Aceh."
    )

    # Mengambil statistik langsung dari database
    riwayat_db = ambil_riwayat()

    total = len(riwayat_db)

    sehat = sum(
        1 for item in riwayat_db
        if item.get("hasil_prediksi") == "Tanaman Sehat"
    )

    gejala = sum(
        1 for item in riwayat_db
        if item.get("hasil_prediksi") == "Tanaman Menunjukkan Gejala"
    )

    # Kartu statistik
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div>📊 Total Deteksi</div>
            <div class="stat-number">{total}</div>
            <div class="stat-label">Gambar dianalisis</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div>🌱 Tanaman Sehat</div>
            <div class="stat-number">{sehat}</div>
            <div class="stat-label">Hasil klasifikasi</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div>🍂 Menunjukkan Gejala</div>
            <div class="stat-number">{gejala}</div>
            <div class="stat-label">Hasil klasifikasi</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="stat-card">
            <div>🤖 Model AI</div>
            <div class="stat-number">YOLO</div>
            <div class="stat-label">Image Classification</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    # Grafik
    st.subheader("📈 Statistik Hasil Deteksi")

    if total > 0:

        chart_data = pd.DataFrame(
            {
                "Jumlah": [sehat, gejala]
            },
            index=[
                "Tanaman Sehat",
                "Menunjukkan Gejala"
            ]
        )

        st.bar_chart(
            chart_data,
            color="#25834B"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Persentase Tanaman Sehat",
                f"{sehat / total * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Persentase Menunjukkan Gejala",
                f"{gejala / total * 100:.2f}%"
            )

    else:
        st.info(
            "Belum ada hasil deteksi. "
            "Silakan gunakan menu Deteksi Tanaman."
        )

    st.divider()

    # Informasi dataset
    st.subheader("📁 Informasi Dataset Penelitian")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Dataset", "100 Gambar")
    col2.metric("Tanaman Sehat", "75 Gambar")
    col3.metric("Menunjukkan Gejala", "25 Gambar")

    st.caption(
        "Distribusi dataset penelitian, bukan statistik hasil deteksi."
    )

# ==========================================
# 9. DETEKSI TANAMAN
# ==========================================

elif menu == "Deteksi Tanaman":

    st.title("🔍 Deteksi Kesehatan Tanaman Nilam")

    st.write(
        "Unggah gambar tanaman nilam untuk "
        "mengetahui hasil klasifikasi menggunakan AI."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar tanaman nilam",
        type=["jpg", "jpeg", "png"],
        key="upload_nilam"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📷 Gambar Input")
            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("🤖 Proses Klasifikasi")

            st.info(
                "Model YOLO akan menganalisis "
                "gambar yang telah diunggah."
            )

            if st.button(
                "🌿 MULAI DETEKSI",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Sedang menganalisis gambar..."):

                    try:

                        results = model.predict(
                            source=np.array(image),
                            verbose=False
                        )

                        result = results[0]

                        if result.probs is None:
                            st.error(
                                "Model tidak menghasilkan "
                                "output klasifikasi."
                            )
                            st.stop()

                        class_id = int(result.probs.top1)

                        confidence = float(
                            result.probs.top1conf
                        )

                        class_name = str(
                            result.names[class_id]
                        )

                        nama_kelas = (
                            class_name.lower().replace("_", " ")
                        )

                        # Pemetaan nama kelas
                        if (
                            "sehat" in nama_kelas
                            and "gejala" not in nama_kelas
                        ):
                            status = "Tanaman Sehat"

                        elif (
                            "gejala" in nama_kelas
                            or "bergejala" in nama_kelas
                        ):
                            status = "Tanaman Menunjukkan Gejala"

                        else:
                            status = class_name

                        # Simpan hasil ke Supabase
                        try:
                            simpan_riwayat(
                                uploaded_file.name,
                                status,
                                confidence
                            )
                            st.success(
                                "Hasil deteksi berhasil disimpan ke database Supabase!"
                            )
                        except Exception as db_error:
                            st.error(
                                "Prediksi berhasil, tetapi gagal disimpan ke Supabase."
                            )
                            st.code(str(db_error))

                        # Simpan hasil untuk ditampilkan di halaman
                        st.session_state.last_result = {
                            "status": status,
                            "confidence": confidence,
                            "class_name": class_name,
                            "image": image.copy(),
                            "probabilities": (
                                result.probs.data.cpu().numpy()
                            )
                        }

                    except Exception as e:
                        st.error(
                            f"Terjadi kesalahan saat klasifikasi: {e}"
                        )

        # Menampilkan hasil prediksi
        hasil = st.session_state.last_result

        if hasil is not None:

            st.divider()

            st.subheader("📊 Hasil Klasifikasi")

            if hasil["status"] == "Tanaman Sehat":

                st.success("🌱 TANAMAN SEHAT")

            elif hasil["status"] == "Tanaman Menunjukkan Gejala":

                st.warning(
                    "🍂 TANAMAN MENUNJUKKAN GEJALA"
                )

            else:
                st.info(f"Hasil: {hasil['status']}")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Tingkat Confidence",
                    f"{hasil['confidence'] * 100:.2f}%"
                )

                st.progress(
                    hasil["confidence"]
                )

            with col2:

                st.write("**Nama kelas model:**")
                st.write(hasil["class_name"])

            st.subheader("Detail Probabilitas")

            for index, score in enumerate(
                hasil["probabilities"]
            ):

                nama = model.names[index]

                st.write(
                    f"**{nama}**: {score * 100:.2f}%"
                )

                st.progress(float(score))

            st.caption(
                "Hasil merupakan prediksi AI berdasarkan "
                "gambar, bukan diagnosis pasti penyakit tanaman."
            )

# ==========================================
# 10. RIWAYAT DETEKSI
# ==========================================

elif menu == "Riwayat Deteksi":

    st.title("📋 Riwayat Deteksi")

    st.write(
        "Data riwayat berikut diambil langsung dari database Supabase."
    )

    if st.button("🔄 Muat Ulang Riwayat"):
        st.rerun()

    riwayat_db = ambil_riwayat()

    if riwayat_db:

        df = pd.DataFrame(riwayat_db)

        # Mengubah nama kolom agar mudah dibaca
        df = df.rename(columns={
            "id": "ID",
            "nama_file": "Nama File",
            "hasil_prediksi": "Hasil Prediksi",
            "confidence": "Confidence (%)",
            "tanggal_deteksi": "Tanggal Deteksi"
        })

        # Mengatur urutan kolom
        kolom_tampil = [
            kolom for kolom in [
                "ID",
                "Nama File",
                "Hasil Prediksi",
                "Confidence (%)",
                "Tanggal Deteksi"
            ] if kolom in df.columns
        ]

        df = df[kolom_tampil]

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        # Download CSV
        output = io.StringIO()

        df.to_csv(
            output,
            index=False,
            encoding="utf-8-sig"
        )

        st.download_button(
            "⬇️ Download Riwayat CSV",
            data=output.getvalue(),
            file_name="riwayat_deteksi_nilam.csv",
            mime="text/csv"
        )

        st.success(
            f"Total {len(riwayat_db)} data deteksi tersimpan."
        )

    else:

        st.info(
            "Belum ada riwayat klasifikasi."
        )

# ==========================================
# 11. INFORMASI KELAS
# ==========================================

elif menu == "Informasi Kelas":

    st.title("🌿 Informasi Kelas Tanaman Nilam")

    st.write(
        "Sistem NILAM AI memiliki dua kategori klasifikasi."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="section-card">
            <h2>🌱</h2>
            <h3 style="color:#176B3A;">
                Tanaman Sehat
            </h3>
            <p>
            Kategori citra tanaman nilam yang
            termasuk dalam kelas tanaman sehat
            berdasarkan dataset penelitian.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="section-card">
            <h2>🍂</h2>
            <h3 style="color:#B7791F;">
                Tanaman Menunjukkan Gejala
            </h3>
            <p>
            Kategori citra tanaman nilam yang
            menunjukkan gejala berdasarkan
            dataset penelitian.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Informasi Model AI")

    st.write("**Arsitektur:** YOLO Classification")

    st.write("**File model:** best.pt")

    st.write("**Jumlah kelas:** 2")

    st.write("**Nama kelas model:**")

    for class_id, class_name in model.names.items():

        st.write(
            f"{class_id}. {class_name}"
        )

# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    <h3 style="color:#176B3A;">🌿 NILAM AI</h3>
    Sistem Monitoring Kesehatan Tanaman Nilam Aceh
    <br>
    Berbasis Pengolahan Citra Digital dan Artificial Intelligence
    <br><br>
    © 2026 NILAM AI
</div>
""", unsafe_allow_html=True)
