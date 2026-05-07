import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

st.set_page_config(
    page_title="Image Compression & Decompression App",
    page_icon="🖼️",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #f8fbff 0%, #eef4ff 100%);
    }

    .main-title {
        font-size: 40px;
        font-weight: 800;
        color: #1e3a8a;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #334155;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 28px;
        font-weight: 700;
        color: #0f172a;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    .card {
        background: white;
        padding: 18px;
        border-radius: 18px;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
        border: 1px solid #e2e8f0;
        margin-bottom: 15px;
    }

    .metric-card {
        background: linear-gradient(135deg, #dbeafe 0%, #eff6ff 100%);
        padding: 18px;
        border-radius: 16px;
        border: 1px solid #bfdbfe;
        box-shadow: 0 6px 14px rgba(59, 130, 246, 0.10);
        margin-bottom: 15px;
    }

    .metric-title {
        font-size: 14px;
        color: #1d4ed8;
        font-weight: 600;
    }

    .metric-value {
        font-size: 28px;
        color: #0f172a;
        font-weight: 800;
        margin-top: 6px;
        word-break: break-word;
    }

    .metric-note {
        font-size: 13px;
        color: #475569;
        margin-top: 4px;
    }

    .step-box {
        background: #ffffff;
        padding: 20px;
        border-radius: 18px;
        border-left: 8px solid #3b82f6;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
        margin-bottom: 18px;
    }

    .step-title {
        font-size: 22px;
        font-weight: 800;
        color: #1e3a8a;
        margin-bottom: 8px;
    }

    .step-text {
        font-size: 16px;
        color: #334155;
        line-height: 1.7;
    }

    .info-box {
        background: #f8fafc;
        padding: 15px;
        border-radius: 14px;
        border: 1px solid #cbd5e1;
        margin-top: 10px;
        margin-bottom: 10px;
    }

    .decision-box {
        background: #ffffff;
        padding: 18px;
        border-radius: 18px;
        border: 1px solid #cbd5e1;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
        margin-top: 10px;
        margin-bottom: 18px;
    }

    .tag-blue {
        display: inline-block;
        background: #dbeafe;
        color: #1d4ed8;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 700;
        margin-right: 6px;
        margin-bottom: 6px;
    }

    .tag-green {
        display: inline-block;
        background: #dcfce7;
        color: #15803d;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 700;
        margin-right: 6px;
        margin-bottom: 6px;
    }

    .tag-orange {
        display: inline-block;
        background: #ffedd5;
        color: #c2410c;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 700;
        margin-right: 6px;
        margin-bottom: 6px;
    }

    .small-note {
        font-size: 14px;
        color: #64748b;
    }
</style>
""", unsafe_allow_html=True)


# =========================
# HELPER FUNCTIONS
# =========================
def format_kb(kb):
    return f"{kb:.2f} KB"


def image_to_bytes(uploaded_file):
    return uploaded_file.getvalue()


def normalize_channel(channel):
    channel = cv2.normalize(channel, None, 0, 255, cv2.NORM_MINMAX)
    return channel.astype(np.uint8)


def channel_to_gray_rgb(channel):
    norm = normalize_channel(channel)
    rgb = cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)
    return rgb


def channel_to_colormap(channel, cmap=cv2.COLORMAP_TURBO):
    norm = normalize_channel(channel)
    colored = cv2.applyColorMap(norm, cmap)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return colored


def metric_card(title, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def step_header(title, desc):
    st.markdown(
        f"""
        <div class="step-box">
            <div class="step-title">{title}</div>
            <div class="step-text">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================
# COMPRESSION FUNCTION
# =========================
def process_image(image_pil, original_filename, original_type, original_size_bytes, quality, min_size_kb=80):
    result = {}

    # 1. Original image
    image_rgb = np.array(image_pil.convert("RGB"))
    height, width = image_rgb.shape[:2]

    result["original_rgb"] = image_rgb
    result["width"] = width
    result["height"] = height
    result["original_filename"] = original_filename
    result["original_type"] = original_type
    result["original_size_kb"] = original_size_bytes / 1024
    result["quality"] = quality
    result["min_size_kb"] = min_size_kb

    result["decision"] = ""
    result["decision_title"] = ""
    result["reason"] = ""
    result["compressed_applied"] = False
    result["compressed_bytes"] = None

    # 2. RGB -> BGR
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    result["bgr"] = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # 3. BGR -> YCrCb
    image_ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(image_ycrcb)

    result["y"] = y
    result["cr"] = cr
    result["cb"] = cb

    # 4. Subsampling Cr and Cb
    target_w = max(1, cr.shape[1] // 2)
    target_h = max(1, cr.shape[0] // 2)

    cr_small = cv2.resize(cr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    cb_small = cv2.resize(cb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    result["cr_small"] = cr_small
    result["cb_small"] = cb_small
    result["target_w"] = target_w
    result["target_h"] = target_h

    # 5. Restore Cr and Cb
    cr_restored = cv2.resize(cr_small, (cr.shape[1], cr.shape[0]), interpolation=cv2.INTER_LINEAR)
    cb_restored = cv2.resize(cb_small, (cb.shape[1], cb.shape[0]), interpolation=cv2.INTER_LINEAR)

    result["cr_restored"] = cr_restored
    result["cb_restored"] = cb_restored

    # 6. Merge back
    compressed_ycrcb = cv2.merge([y, cr_restored, cb_restored])
    result["merged_ycrcb"] = compressed_ycrcb

    compressed_bgr = cv2.cvtColor(compressed_ycrcb, cv2.COLOR_YCrCb2BGR)

    # 7. Encode to JPEG
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    success, encoded_image = cv2.imencode(".jpg", compressed_bgr, encode_param)

    if not success:
        return None

    compressed_bytes_candidate = encoded_image.tobytes()
    compressed_size_kb_candidate = len(compressed_bytes_candidate) / 1024

    diff_candidate = result["original_size_kb"] - compressed_size_kb_candidate
    diff_percent_candidate = (
        (diff_candidate / result["original_size_kb"]) * 100
        if result["original_size_kb"] > 0
        else 0
    )

    compressed_array = cv2.imdecode(
        np.frombuffer(compressed_bytes_candidate, np.uint8),
        cv2.IMREAD_COLOR
    )
    compressed_rgb_candidate = cv2.cvtColor(compressed_array, cv2.COLOR_BGR2RGB)

    result["compressed_candidate_rgb"] = compressed_rgb_candidate
    result["compressed_candidate_bytes"] = compressed_bytes_candidate
    result["compressed_candidate_size_kb"] = compressed_size_kb_candidate
    result["candidate_difference_kb"] = diff_candidate
    result["candidate_difference_percent"] = diff_percent_candidate

    # 8. Smart decision
    if result["original_size_kb"] < min_size_kb:
        result["decision"] = "skipped_small_file"
        result["decision_title"] = "Compression Skipped - File Terlalu Kecil"
        result["reason"] = (
            f"Gambar tidak dikompresi karena ukuran file asli hanya "
            f"{result['original_size_kb']:.2f} KB, lebih kecil dari batas minimum "
            f"{min_size_kb} KB. Pada file yang terlalu kecil, proses kompresi sering tidak "
            f"memberikan pengurangan ukuran yang signifikan. Bahkan pada beberapa kasus, "
            f"hasil encode JPEG dapat membuat ukuran file menjadi lebih besar."
        )

        result["compressed_applied"] = False
        result["final_rgb"] = image_rgb
        result["final_size_kb"] = result["original_size_kb"]
        result["final_bytes"] = None
        result["size_difference_kb"] = 0
        result["size_difference_percent"] = 0
        return result

    if compressed_size_kb_candidate >= result["original_size_kb"]:
        result["decision"] = "skipped_not_efficient"
        result["decision_title"] = "Compression Skipped - Hasil Tidak Lebih Efisien"
        result["reason"] = (
            f"Gambar sudah dicoba dikompresi, tetapi ukuran hasil kompresi menjadi "
            f"{compressed_size_kb_candidate:.2f} KB, sedangkan ukuran file asli adalah "
            f"{result['original_size_kb']:.2f} KB. Karena hasilnya tidak lebih kecil, "
            f"aplikasi tidak menggunakan hasil kompresi dan tetap mempertahankan file asli. "
            f"Hal ini bisa terjadi jika file asli sudah efisien, sudah pernah dikompresi, "
            f"atau berupa gambar PNG/ilustrasi dengan warna datar."
        )

        result["compressed_applied"] = False
        result["final_rgb"] = image_rgb
        result["final_size_kb"] = result["original_size_kb"]
        result["final_bytes"] = None
        result["size_difference_kb"] = 0
        result["size_difference_percent"] = 0
        return result

    result["decision"] = "compressed_success"
    result["decision_title"] = "Compression Applied - Ukuran Berhasil Dikurangi"
    result["reason"] = (
        f"Gambar berhasil dikompresi karena ukuran file turun dari "
        f"{result['original_size_kb']:.2f} KB menjadi "
        f"{compressed_size_kb_candidate:.2f} KB. Artinya, metode subsampling "
        f"pada channel Cr dan Cb efektif untuk gambar ini."
    )

    result["compressed_applied"] = True
    result["final_rgb"] = compressed_rgb_candidate
    result["final_size_kb"] = compressed_size_kb_candidate
    result["final_bytes"] = compressed_bytes_candidate
    result["size_difference_kb"] = diff_candidate
    result["size_difference_percent"] = diff_percent_candidate

    return result


# =========================
# DECOMPRESSION FUNCTION
# =========================
def decompress_image(uploaded_file):
    result = {}

    file_bytes = uploaded_file.getvalue()
    input_size_kb = len(file_bytes) / 1024

    file_array = np.frombuffer(file_bytes, np.uint8)
    decoded_bgr = cv2.imdecode(file_array, cv2.IMREAD_COLOR)

    if decoded_bgr is None:
        return None

    decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    height, width = decoded_rgb.shape[:2]

    decoded_pil = Image.fromarray(decoded_rgb)
    output_buffer = io.BytesIO()
    decoded_pil.save(output_buffer, format="PNG")
    decompressed_bytes = output_buffer.getvalue()
    decompressed_size_kb = len(decompressed_bytes) / 1024

    result["filename"] = uploaded_file.name
    result["file_type"] = uploaded_file.type
    result["input_size_kb"] = input_size_kb
    result["width"] = width
    result["height"] = height
    result["decoded_rgb"] = decoded_rgb
    result["decompressed_bytes"] = decompressed_bytes
    result["decompressed_size_kb"] = decompressed_size_kb

    result["steps"] = [
        {
            "title": "Langkah 1 - File hasil kompresi diunggah",
            "desc": (
                f"Pengguna mengunggah file <b>{uploaded_file.name}</b> dengan tipe "
                f"<b>{uploaded_file.type}</b> dan ukuran awal "
                f"<b>{input_size_kb:.2f} KB</b>."
            )
        },
        {
            "title": "Langkah 2 - File dibaca sebagai data bytes",
            "desc": (
                "File gambar yang diunggah masih berbentuk data bytes. "
                "Data bytes ini merupakan isi file gambar yang sudah tersimpan, "
                "misalnya JPEG atau PNG."
            )
        },
        {
            "title": "Langkah 3 - Bytes dikonversi menjadi array",
            "desc": (
                "Data bytes diubah menjadi array menggunakan NumPy. "
                "Tujuannya agar OpenCV dapat membaca isi file gambar tersebut."
            )
        },
        {
            "title": "Langkah 4 - File gambar di-decode oleh OpenCV",
            "desc": (
                "OpenCV melakukan proses decoding, yaitu membaca struktur file gambar "
                "dan mengubahnya kembali menjadi susunan piksel yang dapat ditampilkan."
            )
        },
        {
            "title": "Langkah 5 - Format warna dikonversi dari BGR ke RGB",
            "desc": (
                "OpenCV membaca gambar dalam format BGR. Agar warna tampil normal di aplikasi, "
                "gambar dikonversi kembali ke format RGB."
            )
        },
        {
            "title": "Langkah 6 - Gambar hasil dekompresi ditampilkan",
            "desc": (
                f"Gambar berhasil ditampilkan kembali dengan resolusi "
                f"<b>{width} x {height} piksel</b>. "
                "Jika gambar berasal dari kompresi lossy seperti JPEG, kualitas asli "
                "tidak bisa dikembalikan 100% karena sebagian informasi sudah hilang saat kompresi."
            )
        }
    ]

    return result


# =========================
# APP HEADER
# =========================
st.markdown(
    '<div class="main-title">🖼️ Image Compression & Decompression Visual App</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Aplikasi ini menyediakan proses kompresi dan dekompresi gambar dengan visualisasi langkah-langkah yang detail.</div>',
    unsafe_allow_html=True
)


# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.header("Pengaturan")

    mode = st.radio(
        "Pilih proses",
        ["Kompresi", "Dekompresi"]
    )

    uploaded_file = st.file_uploader(
        "Upload gambar",
        type=["jpg", "jpeg", "png"]
    )

    if mode == "Kompresi":
        quality = st.slider(
            "Kualitas JPEG output",
            min_value=10,
            max_value=100,
            value=50,
            step=5
        )

        st.info(
            f"Nilai kualitas JPEG saat ini adalah {quality}. "
            "Angka ini menentukan kualitas gambar setelah disimpan sebagai JPEG. "
            "Semakin kecil nilainya, ukuran file biasanya lebih kecil, tetapi kualitas gambar bisa menurun. "
            "Semakin besar nilainya, kualitas gambar lebih baik, tetapi ukuran file bisa lebih besar. "
            "Nilai 50 berarti gambar disimpan dengan kualitas sedang."
        )

        min_size_kb = st.slider(
            "Batas minimum ukuran file untuk dikompresi",
            min_value=10,
            max_value=300,
            value=80,
            step=10
        )

        st.info(
            f"Batas minimum saat ini adalah {min_size_kb} KB. "
            f"Artinya, jika gambar yang diupload ukurannya kurang dari {min_size_kb} KB, "
            "aplikasi tidak akan memaksakan kompresi. "
            "Hal ini dilakukan karena file yang terlalu kecil biasanya sudah cukup efisien, "
            "sehingga jika dikompresi ulang hasilnya bisa tidak berubah atau malah lebih besar."
        )

    st.markdown("---")
    st.markdown("### Keterangan")

    if mode == "Kompresi":
        st.markdown("- Metode utama: **Subsampling**")
        st.markdown("- Ruang warna: **YCrCb**")
        st.markdown("- Komponen yang dikurangi: **Cr** dan **Cb**")
        st.markdown("- Komponen yang dipertahankan: **Y**")
        st.markdown("- Jika file terlalu kecil, kompresi dilewati")
        st.markdown("- Jika hasil kompresi lebih besar, file asli dipertahankan")

        st.markdown("---")
        st.markdown("### Cara membaca pengaturan")

        st.markdown(
            """
            **Kualitas JPEG output**  
            Mengatur kualitas file JPEG hasil kompresi.  
            Nilai kecil membuat file cenderung lebih ringan, tetapi kualitas visual bisa turun.  
            Nilai besar membuat kualitas visual lebih baik, tetapi ukuran file bisa lebih besar.

            **Batas minimum ukuran file untuk dikompresi**  
            Mengatur batas ukuran file yang layak diproses.  
            Jika file lebih kecil dari batas ini, aplikasi akan mempertahankan file asli karena kompresi kemungkinan tidak efektif.
            """
        )

    else:
        st.markdown("- Proses utama: **Decoding gambar**")
        st.markdown("- Input: file JPEG/PNG")
        st.markdown("- Output tampilan: gambar RGB")
        st.markdown("- Download hasil: **PNG**")
        st.markdown("- Catatan: lossy compression tidak bisa dikembalikan 100%")

        st.markdown("---")
        st.markdown("### Cara membaca proses dekompresi")

        st.markdown(
            """
            Pada mode dekompresi, aplikasi membaca file gambar yang sudah tersimpan, 
            lalu melakukan decoding agar gambar bisa ditampilkan kembali sebagai susunan piksel.

            Jika file berasal dari JPEG, kualitas aslinya tidak bisa kembali 100% 
            karena JPEG merupakan kompresi lossy.
            """
        )

    st.markdown(
        '<div class="small-note">Tips: untuk kompresi, gunakan foto asli atau gambar berukuran agak besar supaya efek kompresinya lebih terlihat.</div>',
        unsafe_allow_html=True
    )


# =========================
# MAIN LOGIC
# =========================
if uploaded_file is None:
    st.info("Silakan upload gambar terlebih dahulu lewat sidebar.")

else:
    # =========================
    # MODE KOMPRESI
    # =========================
    if mode == "Kompresi":
        file_bytes = image_to_bytes(uploaded_file)
        image_pil = Image.open(uploaded_file)

        result = process_image(
            image_pil=image_pil,
            original_filename=uploaded_file.name,
            original_type=uploaded_file.type,
            original_size_bytes=len(file_bytes),
            quality=quality,
            min_size_kb=min_size_kb
        )

        if result is None:
            st.error("Gagal memproses gambar.")

        else:
            st.markdown('<div class="section-title">Ringkasan Hasil Kompresi</div>', unsafe_allow_html=True)

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                metric_card("Nama File", result["original_filename"], "File yang diunggah")

            with c2:
                metric_card("Ukuran Asli", format_kb(result["original_size_kb"]), "Sebelum proses")

            with c3:
                metric_card("Ukuran Akhir", format_kb(result["final_size_kb"]), "Output yang dipakai")

            with c4:
                metric_card("Resolusi", f'{result["width"]} x {result["height"]}', "Lebar x tinggi piksel")

            st.markdown('<div class="decision-box">', unsafe_allow_html=True)

            if result["decision"] == "compressed_success":
                st.success("✅ Kompresi diterapkan pada gambar ini.")
                st.write(result["reason"])
                st.write(
                    f"Pengurangan ukuran file: **{result['size_difference_kb']:.2f} KB** "
                    f"(**{result['size_difference_percent']:.2f}%**)"
                )

            elif result["decision"] == "skipped_small_file":
                st.warning("⚠️ Kompresi dilewati karena file terlalu kecil.")
                st.write(result["reason"])
                st.write(
                    f"Hasil percobaan kompresi sebenarnya menjadi "
                    f"**{result['compressed_candidate_size_kb']:.2f} KB**, "
                    f"tetapi output tetap memakai file asli agar lebih efisien."
                )

            elif result["decision"] == "skipped_not_efficient":
                st.warning("⚠️ Kompresi dilewati karena hasil kompresi tidak lebih efisien.")
                st.write(result["reason"])

            st.markdown('</div>', unsafe_allow_html=True)

            tab1, tab2, tab3, tab4 = st.tabs([
                "Hasil Akhir",
                "Langkah-Langkah Kompresi",
                "Visual Channel",
                "Kesimpulan"
            ])

            with tab1:
                st.markdown('<div class="section-title">Perbandingan Gambar</div>', unsafe_allow_html=True)

                col_a, col_b = st.columns(2)

                with col_a:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.subheader("Gambar Asli")
                    st.image(result["original_rgb"], use_container_width=True)
                    st.markdown(
                        f"""
                        <div class="info-box">
                            <div class="tag-blue">Tipe: {result["original_type"]}</div>
                            <div class="tag-green">Ukuran: {result["original_size_kb"]:.2f} KB</div>
                            <div class="tag-orange">Resolusi: {result["width"]} x {result["height"]}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    st.markdown('</div>', unsafe_allow_html=True)

                with col_b:
                    st.markdown('<div class="card">', unsafe_allow_html=True)

                    if result["compressed_applied"]:
                        st.subheader("Gambar Hasil Kompresi")
                        st.image(result["final_rgb"], use_container_width=True)
                        st.markdown(
                            f"""
                            <div class="info-box">
                                <div class="tag-blue">Format Output: JPEG</div>
                                <div class="tag-green">Ukuran: {result["final_size_kb"]:.2f} KB</div>
                                <div class="tag-orange">Quality: {result["quality"]}</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    else:
                        st.subheader("Output Akhir: File Asli Dipertahankan")
                        st.image(result["final_rgb"], use_container_width=True)
                        st.markdown(
                            f"""
                            <div class="info-box">
                                <div class="tag-blue">Status: Tidak dikompresi</div>
                                <div class="tag-green">Ukuran: {result["final_size_kb"]:.2f} KB</div>
                                <div class="tag-orange">Alasan: Lebih efisien memakai file asli</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    st.markdown('</div>', unsafe_allow_html=True)

                if result["compressed_applied"] and result["final_bytes"] is not None:
                    st.download_button(
                        label="Download Gambar Hasil Kompresi",
                        data=result["final_bytes"],
                        file_name="compressed_image.jpg",
                        mime="image/jpeg"
                    )
                else:
                    st.info("File asli dipertahankan, jadi tidak ada file kompresi baru yang perlu diunduh.")

                st.markdown("---")
                st.subheader("Percobaan Hasil Kompresi")
                st.write(
                    "Bagian ini menunjukkan hasil percobaan kompresi sebelum aplikasi memutuskan "
                    "apakah hasil tersebut layak dipakai atau tidak."
                )

                col_try1, col_try2 = st.columns(2)

                with col_try1:
                    st.image(result["original_rgb"], caption="Gambar asli", use_container_width=True)
                    st.write(f"Ukuran asli: **{result['original_size_kb']:.2f} KB**")

                with col_try2:
                    st.image(result["compressed_candidate_rgb"], caption="Hasil percobaan kompresi", use_container_width=True)
                    st.write(f"Ukuran hasil percobaan: **{result['compressed_candidate_size_kb']:.2f} KB**")

            with tab2:
                st.markdown('<div class="section-title">Langkah-Langkah Proses Kompresi</div>', unsafe_allow_html=True)

                step_header(
                    "Langkah 1 - File diunggah ke aplikasi",
                    f"Pengguna mengunggah file <b>{result['original_filename']}</b> dengan tipe "
                    f"<b>{result['original_type']}</b>. Ukuran awal file yang masuk ke sistem adalah "
                    f"<b>{result['original_size_kb']:.2f} KB</b>."
                )
                st.image(result["original_rgb"], caption="File yang diunggah oleh pengguna", use_container_width=True)

                step_header(
                    "Langkah 2 - File dibaca menjadi data gambar digital",
                    f"File dibaca menjadi gambar digital beresolusi "
                    f"<b>{result['width']} x {result['height']}</b> piksel. "
                    f"Di sisi program, gambar sudah menjadi array angka dengan 3 channel warna."
                )
                st.code(f"Shape array gambar: ({result['height']}, {result['width']}, 3)", language="text")

                step_header(
                    "Langkah 3 - Gambar dikonversi ke ruang warna YCrCb",
                    "Gambar diubah ke ruang warna YCrCb agar sistem dapat memisahkan informasi "
                    "kecerahan dan warna. Channel <b>Y</b> menyimpan kecerahan, "
                    "<b>Cr</b> menyimpan informasi warna merah, dan <b>Cb</b> menyimpan informasi warna biru."
                )

                col_y, col_cr, col_cb = st.columns(3)

                with col_y:
                    st.image(channel_to_gray_rgb(result["y"]), caption="Channel Y (Kecerahan)", use_container_width=True)

                with col_cr:
                    st.image(channel_to_colormap(result["cr"]), caption="Channel Cr", use_container_width=True)

                with col_cb:
                    st.image(channel_to_colormap(result["cb"]), caption="Channel Cb", use_container_width=True)

                step_header(
                    "Langkah 4 - Channel Y, Cr, dan Cb dipisahkan",
                    "Ketiga channel diproses secara terpisah. Channel <b>Y</b> dipertahankan karena "
                    "berisi informasi kecerahan. Channel <b>Cr</b> dan <b>Cb</b> akan dikurangi "
                    "resolusinya karena berisi informasi warna."
                )

                step_header(
                    "Langkah 5 - Subsampling dilakukan pada Cr dan Cb",
                    f"Channel Cr dan Cb diperkecil resolusinya dari "
                    f"<b>{result['width']} x {result['height']}</b> menjadi "
                    f"<b>{result['target_w']} x {result['target_h']}</b>. "
                    "Ini adalah inti proses kompresi, yaitu mengurangi detail warna agar data yang disimpan lebih sedikit."
                )

                col_cr_small, col_cb_small = st.columns(2)

                with col_cr_small:
                    st.image(
                        channel_to_colormap(result["cr_small"]),
                        caption=f"Cr setelah diperkecil ({result['target_w']} x {result['target_h']})",
                        use_container_width=True
                    )

                with col_cb_small:
                    st.image(
                        channel_to_colormap(result["cb_small"]),
                        caption=f"Cb setelah diperkecil ({result['target_w']} x {result['target_h']})",
                        use_container_width=True
                    )

                step_header(
                    "Langkah 6 - Cr dan Cb dibesarkan lagi ke ukuran semula",
                    f"Setelah diperkecil, channel Cr dan Cb dibesarkan kembali ke ukuran awal yaitu "
                    f"<b>{result['width']} x {result['height']}</b>. "
                    "Yang kembali penuh hanya ukurannya, sedangkan sebagian detail warna sudah disederhanakan."
                )

                col_cr_restore, col_cb_restore = st.columns(2)

                with col_cr_restore:
                    st.image(
                        channel_to_colormap(result["cr_restored"]),
                        caption="Cr setelah dikembalikan ke ukuran asli",
                        use_container_width=True
                    )

                with col_cb_restore:
                    st.image(
                        channel_to_colormap(result["cb_restored"]),
                        caption="Cb setelah dikembalikan ke ukuran asli",
                        use_container_width=True
                    )

                step_header(
                    "Langkah 7 - Semua channel digabungkan kembali",
                    "Channel Y, Cr, dan Cb digabungkan kembali menjadi satu gambar utuh. "
                    "Pada tahap ini gambar sudah terbentuk kembali, tetapi detail warna pada Cr dan Cb sudah dikurangi."
                )

                merged_preview = cv2.cvtColor(result["merged_ycrcb"], cv2.COLOR_YCrCb2RGB)
                st.image(merged_preview, caption="Preview gambar setelah penggabungan channel", use_container_width=True)

                step_header(
                    "Langkah 8 - Gambar disimpan sebagai JPEG sementara",
                    f"Gambar hasil proses disimpan sementara sebagai JPEG dengan quality "
                    f"<b>{result['quality']}</b>. Ukuran hasil percobaan kompresi adalah "
                    f"<b>{result['compressed_candidate_size_kb']:.2f} KB</b>."
                )

                final_col1, final_col2 = st.columns(2)

                with final_col1:
                    st.image(result["original_rgb"], caption="Sebelum kompresi", use_container_width=True)

                with final_col2:
                    st.image(result["compressed_candidate_rgb"], caption="Hasil percobaan kompresi", use_container_width=True)

                step_header(
                    "Langkah 9 - Sistem mengambil keputusan",
                    f"Keputusan sistem: <b>{result['decision_title']}</b><br><br>"
                    f"{result['reason']}"
                )

            with tab3:
                st.markdown('<div class="section-title">Visual Detail Channel</div>', unsafe_allow_html=True)
                st.write(
                    "Bagian ini membantu menjelaskan secara visual bagaimana channel kecerahan dan warna "
                    "diproses selama kompresi."
                )

                row1a, row1b, row1c = st.columns(3)

                with row1a:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.subheader("Y - Luminance")
                    st.image(channel_to_gray_rgb(result["y"]), use_container_width=True)
                    st.write(
                        "Channel Y menyimpan informasi kecerahan. Channel ini tidak diperkecil "
                        "agar detail utama gambar tetap terjaga."
                    )
                    st.markdown('</div>', unsafe_allow_html=True)

                with row1b:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.subheader("Cr - Komponen Warna")
                    st.image(channel_to_colormap(result["cr"]), use_container_width=True)
                    st.write(
                        "Channel Cr menyimpan perbedaan warna merah. "
                        "Channel ini diperkecil saat proses subsampling."
                    )
                    st.markdown('</div>', unsafe_allow_html=True)

                with row1c:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.subheader("Cb - Komponen Warna")
                    st.image(channel_to_colormap(result["cb"]), use_container_width=True)
                    st.write(
                        "Channel Cb menyimpan perbedaan warna biru. "
                        "Channel ini juga diperkecil saat proses subsampling."
                    )
                    st.markdown('</div>', unsafe_allow_html=True)

            with tab4:
                st.markdown('<div class="section-title">Kesimpulan Otomatis dari Gambar yang Diupload</div>', unsafe_allow_html=True)

                st.markdown('<div class="card">', unsafe_allow_html=True)

                st.write(
                    f"Gambar yang diunggah memiliki ukuran awal **{result['original_size_kb']:.2f} KB** "
                    f"dengan resolusi **{result['width']} x {result['height']} piksel**. "
                    f"Aplikasi mencoba melakukan kompresi menggunakan metode subsampling pada ruang warna YCrCb "
                    f"dan menyimpan hasil percobaan sebagai JPEG dengan quality **{result['quality']}**. "
                    f"Ukuran hasil percobaan kompresi adalah **{result['compressed_candidate_size_kb']:.2f} KB**."
                )

                st.markdown("### Keputusan Sistem")
                st.write(result["reason"])

                if result["decision"] == "compressed_success":
                    st.success(
                        "Pada kasus ini, hasil kompresi digunakan karena ukuran file akhir lebih kecil dari file asli."
                    )
                else:
                    st.warning(
                        "Pada kasus ini, hasil kompresi tidak digunakan. Aplikasi mempertahankan file asli "
                        "karena lebih efisien dibandingkan hasil kompresi."
                    )

                st.write(
                    "Secara konsep, proses yang dilakukan aplikasi ini tetap mengikuti metode subsampling, "
                    "yaitu memisahkan channel Y, Cr, dan Cb, melakukan pengurangan resolusi pada Cr dan Cb, "
                    "lalu menggabungkannya kembali menjadi gambar akhir. Perbedaannya, aplikasi ini menambahkan "
                    "keputusan adaptif agar kompresi hanya dipakai jika benar-benar menghasilkan ukuran file yang lebih kecil."
                )

                st.markdown('</div>', unsafe_allow_html=True)

    # =========================
    # MODE DEKOMPRESI
    # =========================
    else:
        decompress_result = decompress_image(uploaded_file)

        if decompress_result is None:
            st.error("Gagal melakukan dekompresi gambar.")

        else:
            st.markdown('<div class="section-title">Ringkasan Hasil Dekompresi</div>', unsafe_allow_html=True)

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                metric_card("Nama File", decompress_result["filename"], "File yang diunggah")

            with c2:
                metric_card("Ukuran Input", format_kb(decompress_result["input_size_kb"]), "File sebelum decode")

            with c3:
                metric_card("Ukuran Output", format_kb(decompress_result["decompressed_size_kb"]), "Hasil decode PNG")

            with c4:
                metric_card(
                    "Resolusi",
                    f'{decompress_result["width"]} x {decompress_result["height"]}',
                    "Lebar x tinggi piksel"
                )

            st.info(
                "Dekompresi membaca file gambar yang sudah tersimpan, lalu mengubahnya kembali "
                "menjadi susunan piksel agar dapat ditampilkan. Jika file berasal dari JPEG, "
                "kualitas asli tidak bisa kembali sempurna karena JPEG bersifat lossy."
            )

            tab1, tab2, tab3 = st.tabs([
                "Hasil Dekompresi",
                "Langkah-Langkah Dekompresi",
                "Kesimpulan"
            ])

            with tab1:
                st.markdown('<div class="section-title">Gambar Hasil Dekompresi</div>', unsafe_allow_html=True)

                st.image(
                    decompress_result["decoded_rgb"],
                    caption="Gambar setelah file di-decode",
                    use_container_width=True
                )

                st.download_button(
                    label="Download Hasil Dekompresi sebagai PNG",
                    data=decompress_result["decompressed_bytes"],
                    file_name="decompressed_image.png",
                    mime="image/png"
                )

            with tab2:
                st.markdown('<div class="section-title">Langkah-Langkah Proses Dekompresi</div>', unsafe_allow_html=True)

                for step in decompress_result["steps"]:
                    step_header(step["title"], step["desc"])

                st.image(
                    decompress_result["decoded_rgb"],
                    caption="Output akhir setelah decoding",
                    use_container_width=True
                )

            with tab3:
                st.markdown('<div class="section-title">Kesimpulan Dekompresi</div>', unsafe_allow_html=True)

                st.markdown('<div class="card">', unsafe_allow_html=True)

                st.write(
                    f"File **{decompress_result['filename']}** berhasil dibaca ulang oleh aplikasi. "
                    f"File input berukuran **{decompress_result['input_size_kb']:.2f} KB** dan setelah "
                    f"di-decode menjadi gambar dengan resolusi **{decompress_result['width']} x "
                    f"{decompress_result['height']} piksel**."
                )

                st.warning(
                    "Dekompresi tidak berarti mengembalikan gambar ke kualitas awal sebelum kompresi. "
                    "Jika gambar sebelumnya dikompresi dengan metode lossy seperti JPEG dan subsampling, "
                    "sebagian informasi gambar sudah hilang dan tidak dapat dikembalikan secara sempurna."
                )

                st.write(
                    "Pada aplikasi ini, dekompresi dilakukan dengan membaca data bytes dari file, "
                    "mengubahnya menjadi array NumPy, melakukan decoding menggunakan OpenCV, "
                    "lalu mengubah format warna BGR menjadi RGB agar gambar dapat ditampilkan dengan benar."
                )

                st.markdown('</div>', unsafe_allow_html=True)