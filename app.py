import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import random
import gdown
import os
import time

# ---------- Konfigurasi Halaman ----------
st.set_page_config(
    page_title="Coral Classification 🌊",
    page_icon="🌊",
    layout="wide"
)

# ---------- CSS Custom ----------
st.markdown("""
    <style>
        body {
            background: linear-gradient(to bottom right, #0077b6, #00b4d8, #90e0ef);
            color: white;
        }
        .main {
            background-color: rgba(255,255,255,0.15);
            padding: 2rem;
            border-radius: 15px;
            box-shadow: 0 0 25px rgba(0,0,0,0.3);
            color: white;
        }
        h1, h2, h3 {
            text-align: center;
            color: #ffffff;
            text-shadow: 1px 1px 2px #00000050;
        }
        .stSelectbox label, .stFileUploader label, .stJson, .stCaption {
            color: white !important;
        }
        .fact-box {
            background-color: rgba(0,0,0,0.3);
            padding: 10px;
            border-radius: 10px;
            font-size: 16px;
            transition: opacity 0.5s ease-in-out;
        }
    </style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown("<h1>🌊 Coral Classification</h1>", unsafe_allow_html=True)
st.markdown("<h3>Upload gambar karang dan kenali jenisnya 🪸</h3>", unsafe_allow_html=True)
st.markdown("---")

# ---------- Pilih Model ----------
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    model_choice = st.selectbox(
        "Pilih Model yang Akan Digunakan:",
        ["Ensemble_4_Model"]
    )

# ---------- Fungsi Load Model ----------
@st.cache_resource
def load_model(model_name):
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, f"{model_name}.h5")

    # ID dari Google Drive 
    file_id = "1hB3ZdBW8IzJhvMZWcXXFBVW8EChbgslF"  
    url = f"https://drive.google.com/uc?id={file_id}"

    # download otomatis
    if not os.path.exists(model_path):
        with st.spinner("🔽 Mengunduh model dari Google Drive..."):
            gdown.download(url, model_path, quiet=False)

    # Load model setelah download
    return tf.keras.models.load_model(model_path)

# ---------- Load Model ----------
with st.spinner(f"🔄 Memuat model {model_choice}..."):
    model = load_model(model_choice)
st.success(f"✅ Model {model_choice} berhasil dimuat!")

# ---------- Daftar Kelas ----------
class_names = [
    'Acropora Cervicornis', 'Acropora Palmata', 'Colpophyllia Natans', 'Gorgoniidae',
    'Meandrina Meandrites', 'Millepora Alcicornis', 'Montastraea Cavernosa',
    'Montipora', 'Palythoa', 'Siderastrea Siderea'
]

# ---------- Fungsi Preprocessing ----------
def preprocess_image(image):
    img = image.resize((226, 226))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ---------- Upload Gambar ----------
st.markdown("---")
uploaded_file = st.file_uploader("📸 Upload gambar karang", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col_img, col_pred = st.columns([1, 1])
    with col_img:
        st.image(image, caption="🖼️ Gambar yang Diupload", use_container_width=True)

    with col_pred:
        with st.spinner("🔍 Sedang memproses prediksi..."):
            img_array = preprocess_image(image)
            prediction = model.predict(img_array)
            score = tf.nn.softmax(prediction[0])
            confidence = np.max(score)  
            label = class_names[np.argmax(score)]
        if confidence < 0.2: 
            st.warning("🚫 Gambar yang diunggah kemungkinan **bukan karang** atau tidak termasuk dalam dataset pelatihan.")
        else:
            # --- Hasil Prediksi ---
            st.markdown("<h2>🪸 Jenis Karang:</h2>", unsafe_allow_html=True)
            st.markdown(f"<h3 style='color:#FFD700'>{label}</h3>", unsafe_allow_html=True)

            # --- Deskripsi Tiap Karang ---
            coral_descriptions = {
                "Acropora Cervicornis": (
                    "🪸 **Acropora cervicornis** atau *Staghorn Coral* adalah salah satu karang bercabang "
                    "yang tumbuh paling cepat di Karibia. Karang ini memiliki cabang panjang dan tipis "
                    "yang menyerupai tanduk rusa, dengan warna cokelat muda hingga kekuningan. "
                    "Biasanya hidup di perairan dangkal yang terkena cahaya matahari langsung. "
                    "Spesies ini sangat penting dalam membangun struktur terumbu yang menjadi tempat tinggal "
                    "bagi banyak ikan kecil. Sayangnya, populasi karang ini menurun drastis akibat penyakit "
                    "dan pemutihan karang."
                ),
                "Acropora Palmata": (
                    "🌿 **Acropora palmata** atau *Elkhorn Coral* memiliki cabang besar dan pipih menyerupai tanduk rusa jantan. "
                    "Karang ini membentuk struktur besar yang menjadi pondasi bagi ekosistem terumbu Karibia. "
                    "Warnanya bervariasi dari cokelat muda hingga oranye, dan sering kali hidup di zona gelombang tinggi. "
                    "Spesies ini sangat sensitif terhadap perubahan suhu air, namun juga memiliki kemampuan regenerasi yang luar biasa."
                ),
                "Colpophyllia Natans": (
                    "🧠 **Colpophyllia natans**, dikenal sebagai *Boulder Brain Coral*, memiliki bentuk bulat besar "
                    "dengan pola alur tebal menyerupai otak manusia. Tumbuh sangat lambat — hanya beberapa sentimeter per tahun — "
                    "namun mampu bertahan ratusan tahun. Karang ini biasanya hidup di perairan jernih hingga kedalaman 30 meter "
                    "dan menjadi habitat penting bagi organisme kecil yang bersembunyi di celah-celahnya."
                ),
                "Gorgoniidae": (
                    "🌸 **Gorgoniidae** atau *Sea Fan Coral* adalah karang lunak yang memiliki bentuk seperti kipas besar "
                    "dengan cabang-cabang halus yang tersusun seperti jaring. Warna umumnya ungu, merah muda, atau kuning cerah. "
                    "Sea Fan tidak memiliki kerangka keras, tetapi mengandung zat fleksibel bernama gorgonin. "
                    "Mereka berayun lembut mengikuti arus laut, menangkap plankton yang lewat untuk makanan."
                ),
                "Meandrina Meandrites": (
                    "🌀 **Meandrina meandrites**, disebut *Maze Coral*, memiliki pola berliku yang tampak seperti labirin otak. "
                    "Struktur padatnya memberikan perlindungan kuat terhadap gelombang laut. "
                    "Spesies ini hidup di kedalaman menengah hingga dangkal dan berperan penting dalam menstabilkan dasar terumbu. "
                    "Karang ini tumbuh lambat namun dikenal tahan terhadap penyakit laut."
                ),
                "Millepora Alcicornis": (
                    "🔥 **Millepora alcicornis** dikenal sebagai *Fire Coral*, meskipun secara teknis bukan karang sejati "
                    "melainkan termasuk kelas Hydrozoa. Ia memiliki sengatan kuat yang bisa menyebabkan iritasi kulit, "
                    "itulah sebabnya dinamakan ‘Fire Coral’. Karang ini tumbuh cepat di perairan tropis dangkal dan sering "
                    "menjadi penanda kesehatan lingkungan laut karena sangat sensitif terhadap polusi."
                ),
                "Montastraea Cavernosa": (
                    "🌕 **Montastraea cavernosa** adalah karang masif dengan polip besar berwarna oranye, ungu, atau cokelat. "
                    "Sering ditemukan di perairan Karibia hingga kedalaman 80 meter. "
                    "Karang ini mampu menyesuaikan diri terhadap kondisi cahaya rendah dengan memodifikasi jumlah alga simbion di dalam jaringannya. "
                    "Ia juga dikenal sebagai salah satu spesies yang paling tahan terhadap perubahan suhu laut."
                ),
                "Montipora": (
                    "🌈 **Montipora** adalah genus karang keras yang sangat beragam bentuknya — bisa berbentuk lembaran, tonjolan, atau menara kecil. "
                    "Warnanya bervariasi dari hijau cerah, ungu, hingga biru. "
                    "Montipora tumbuh cepat dan sering digunakan dalam rehabilitasi terumbu karena kemampuannya menempel kuat pada substrat baru. "
                    "Namun, karang ini rentan terhadap serangan predator seperti siput *Drupella*."
                ),
                "Palythoa": (
                    "🌿 **Palythoa** merupakan karang lunak kolonial yang sering menutupi batuan atau reruntuhan karang mati. "
                    "Mereka berwarna hijau keemasan, cokelat, atau abu-abu dengan permukaan yang lembut. "
                    "Beberapa spesies mengandung zat beracun kuat bernama *palytoxin*, salah satu racun alami paling mematikan di dunia. "
                    "Meski demikian, koloni *Palythoa* berperan penting dalam menjaga kestabilan sedimen di ekosistem terumbu."
                ),
                "Siderastrea Siderea": (
                    "⭐ **Siderastrea siderea**, disebut juga *Massive Starlet Coral*, membentuk kubah padat dengan polip kecil menyerupai bintang. "
                    "Spesies ini tahan terhadap suhu tinggi dan kondisi perairan yang keruh, menjadikannya salah satu karang paling tangguh. "
                    "Ia mampu beradaptasi di berbagai kedalaman dan sering menjadi spesies dominan setelah pemutihan karang massal."
                )
            }

            if label in coral_descriptions:
                st.markdown(
                    f"<p style='background-color:rgba(255,255,255,0.1); padding:10px; border-radius:10px;'>{coral_descriptions[label]}</p>",
                    unsafe_allow_html=True
                )

            # --- Fakta Random Tentang Karang ---
            coral_facts = [
                "🌿 Karang dan alga memiliki hubungan simbiosis yang saling menguntungkan.",
                "🌊 Sekitar 25% kehidupan laut bergantung pada terumbu karang.",
                "🐠 Terumbu karang disebut sebagai 'hutan hujan laut' karena keanekaragaman hayatinya.",
                "🌏 Meskipun hanya menutupi <1% lautan, karang mendukung lebih dari 4.000 spesies ikan.",
                "💧 Karang bisa hidup ratusan tahun dan menjadi fondasi bagi ekosistem laut.",
                "🔥 Pemanasan global dan polusi laut dapat menyebabkan pemutihan karang (*coral bleaching*).",
                "🐚 Karang mati tetap menjadi rumah bagi banyak organisme laut kecil seperti udang dan kepiting.",
                "☀️ Beberapa karang bisa memancarkan cahaya fluoresen di bawah sinar ultraviolet!"
            ]

            random_fact = random.choice(coral_facts)

            st.markdown(
                f"<div style='background-color:rgba(255,255,255,0.15); padding:1rem; border-radius:10px;'>"
                f"<b>🌟 Fakta Karang:</b> {random_fact}</div>",
                unsafe_allow_html=True
            )

else:
    st.info("⬆️ Silakan upload gambar karang terlebih dahulu.")

# ---------- Footer ----------
st.markdown("---")

