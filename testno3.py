import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder
import numpy as np
from fpdf import FPDF, XPos, YPos
from fpdf.fonts import FontFace

# --- Bagian 1: Memuat dan Menggabungkan Data ---
print("Langkah 1: Memuat dan Menggabungkan Data...")

# Ganti dengan nama file CSV Anda yang sebenarnya
try:
    orders_df = pd.read_excel('Product Orders.xlsx', header=1)
    products_df = pd.read_csv('Product List.csv')
    dividends_df = pd.read_csv('Product Dividend Schedules.csv')
except FileNotFoundError as e:
    print(f"Error: {e}. Pastikan file CSV berada di folder yang sama atau berikan path yang benar.")
    exit()

# Menggabungkan data menjadi satu DataFrame utama
# 1. Gabungkan orders dengan products
merged_df = pd.merge(
    orders_df, 
    products_df, 
    left_on='Product', 
    right_on='Product Code', 
    how='left'
)

# 2. Gabungkan hasilnya dengan dividends
merged_df = pd.merge(
    merged_df, 
    dividends_df, 
    left_on='Product Code', 
    right_on='Fund Code', 
    how='left'
)

# Bagian untuk memuat dan menggabungkan 'clients.csv' telah dihapus.

print("Data berhasil dimuat dan digabungkan.")
print("-" * 30)

# --- Bagian BARU: Pembersihan Data 'Placement Amount (RM)' ---
print("Membersihkan kolom 'Placement Amount (RM)'...")
# 1. Hapus koma dan ubah menjadi tipe data numerik
merged_df['Placement Amount (RM)'] = merged_df['Placement Amount (RM)'].astype(str).str.replace(',', '')
merged_df['Placement Amount (RM)'] = pd.to_numeric(merged_df['Placement Amount (RM)'], errors='coerce')

# Hapus baris yang mungkin gagal diubah (menjadi NaN)
merged_df.dropna(subset=['Placement Amount (RM)'], inplace=True)
print("Pembersihan data selesai.")

# --- Bagian 2: Collaborative Filtering ---
print("Langkah 2: Membangun Model Collaborative Filtering...")

# Membuat matriks interaksi: Client ID vs Product, dengan nilai Placement Amount
interaction_matrix = merged_df.pivot_table(
    index='Client ID', 
    columns='Product Name', 
    values='Placement Amount (RM)'
).fillna(0)

# Menghitung kemiripan antar klien (user-based similarity)
client_similarity = cosine_similarity(interaction_matrix)
client_similarity_df = pd.DataFrame(client_similarity, index=interaction_matrix.index, columns=interaction_matrix.index)

def get_collaborative_recommendations(client_id, top_n=5):
    """Memberikan rekomendasi berdasarkan klien yang paling mirip."""
    if client_id not in client_similarity_df.index:
        print(f"Warning: Client ID {client_id} tidak ditemukan dalam data transaksi.")
        return pd.Series(dtype='float64')
        
    similar_clients = client_similarity_df[client_id].sort_values(ascending=False)[1:]
    similar_clients_investments = interaction_matrix.loc[similar_clients.index]
    
    recommendation_scores = similar_clients_investments.apply(
        lambda row: row * similar_clients.loc[row.name], 
        axis=1
    ).sum()
    
    owned_products = interaction_matrix.loc[client_id][interaction_matrix.loc[client_id] > 0].index
    recommendation_scores = recommendation_scores.drop(owned_products, errors='ignore')
    
    return recommendation_scores.nlargest(top_n)

print("Model Collaborative Filtering siap.")
print("-" * 30)


# --- Bagian 3: Content-Based Filtering ---
print("Langkah 3: Membangun Model Content-Based Filtering...")

# Membuat profil fitur untuk setiap produk
product_features = products_df.join(
    dividends_df.set_index('Fund Code'), on='Product Code', rsuffix='_dividen'
).drop_duplicates(subset=['Product Code']).set_index('Product Code')

# Membersihkan data dari baris yang mungkin kosong setelah join
product_features.dropna(subset=['Structure Type', 'Frequency Of Payout'], inplace=True)

features_to_encode = ['Structure Type', 'Frequency Of Payout']
encoder = OneHotEncoder(handle_unknown='ignore')
encoded_features = encoder.fit_transform(product_features[features_to_encode])

product_similarity = cosine_similarity(encoded_features)
product_similarity_df = pd.DataFrame(product_similarity, index=product_features.index, columns=product_features.index)

def get_content_based_recommendations(client_id, top_n=5):
    """Memberikan rekomendasi berdasarkan kemiripan produk yang pernah dibeli."""
    client_investments = merged_df[merged_df['Client ID'] == client_id]['Product Code'].dropna().unique()
    
    if len(client_investments) == 0:
        return pd.Series(dtype='float64')

    # Filter product similarity matrix agar hanya berisi produk yang dimiliki klien
    valid_investments = [inv for inv in client_investments if inv in product_similarity_df.index]
    if not valid_investments:
        return pd.Series(dtype='float64')

    similar_products = product_similarity_df.loc[valid_investments].mean().sort_values(ascending=False)
    
    recommendations = similar_products.drop(valid_investments, errors='ignore')
    
    product_mapping = products_df.set_index('Product Code')['Product Name']
    recommendations.index = recommendations.index.map(product_mapping)
    recommendations.dropna(inplace=True) # Hapus jika ada nama produk yang hilang
    
    return recommendations.nlargest(top_n)

print("Model Content-Based Filtering siap.")
print("-" * 30)

def buat_laporan_pdf(client_id, owned_investments, hybrid_recs_df):
    pdf = FPDF()
    pdf.add_page()
    heading_style = FontFace(emphasis="B")

    # Judul
    pdf.set_font('Helvetica', 'B', 16)
    pdf.cell(0, 10, 'Laporan Rekomendasi Investasi', new_x=XPos.LMARGIN, new_y=YPos.NEXT, align='C')
    pdf.set_font('Helvetica', '', 12)
    pdf.cell(0, 10, f'Klien: {client_id}', new_x=XPos.LMARGIN, new_y=YPos.NEXT, align='C')
    pdf.ln(10)

    # Portofolio Saat Ini
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 10, 'Portofolio Saat Ini:', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font('Helvetica', '', 10)
    for product in owned_investments:
        pdf.cell(0, 5, f'- {product}', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(5)

    # Tabel Rekomendasi Gabungan (Hybrid)
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 10, 'Top 5 Rekomendasi Produk Baru', new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    if hybrid_recs_df.empty:
        pdf.set_font('Helvetica', '', 10)
        pdf.cell(0, 10, 'Tidak ada rekomendasi.', border=1, align='C')
    else:
        table_data = []
        for product_name, row in hybrid_recs_df.iterrows():
            product_info = f"{product_name}\n(Skor: {row['Skor']:.2f})"
            analysis_text = row['Alasan']
            table_data.append([product_info, analysis_text])
        
        pdf.set_font("Helvetica", size=9)
        with pdf.table(col_widths=(60, 120), text_align="LEFT", borders_layout="HORIZONTAL_LINES", headings_style=heading_style) as table:
            headings = table.row()
            headings.cell("Produk", align='CENTER')
            headings.cell("Alasan Rekomendasi", align='CENTER')
            for row_data in table_data:
                row = table.row()
                row.cell(row_data[0])
                row.cell(row_data[1])

    file_name = f"Laporan_Rekomendasi_No3_{client_id}.pdf"
    pdf.output(file_name)
    print("\n" + "="*50 + "\n")
    print(f"✅ Laporan PDF berhasil dibuat: {file_name}")


# --- Bagian 4 (MODIFIKASI FINAL): Hybrid Recommendation dengan Alasan Detail ---
print("Langkah 4: Menjalankan Sistem Rekomendasi Hibrida...")

# --- FUNGSI BARU: Hybrid Recommendation dengan Alasan Formal Lengkap (3-4 Kalimat) ---
def get_hybrid_recommendations(client_id, top_n=5, w_collab=0.6, w_content=0.4):
    """
    Menggabungkan hasil rekomendasi Collaborative Filtering dan Content-Based Filtering,
    lalu menghasilkan output rekomendasi dengan alasan formal (3-4 kalimat).
    """

    # Ambil hasil awal dari kedua metode
    collab_recs = get_collaborative_recommendations(client_id, top_n * 2)
    content_recs = get_content_based_recommendations(client_id, top_n * 2)

    # Normalisasi skor collaborative
    if not collab_recs.empty:
        collab_recs = (collab_recs - collab_recs.min()) / (collab_recs.max() - collab_recs.min()) if collab_recs.max() > collab_recs.min() else collab_recs.fillna(0)

    # Normalisasi skor content-based
    if not content_recs.empty:
        content_recs = (content_recs - content_recs.min()) / (content_recs.max() - content_recs.min()) if content_recs.max() > content_recs.min() else content_recs.fillna(0)

    # Hitung skor gabungan
    hybrid_scores = (collab_recs * w_collab).add(content_recs * w_content, fill_value=0)
    top_recs_scores = hybrid_scores.nlargest(top_n)

    # Buat alasan untuk setiap produk rekomendasi
    reasons = []

    # Mapping nama ke product code
    product_name_to_code = products_df.set_index('Product Name')['Product Code']

    # Ambil produk yang dimiliki klien
    client_investments = merged_df[merged_df['Client ID'] == client_id]['Product Code'].dropna().unique()
    valid_owned = [inv for inv in client_investments if inv in product_similarity_df.index]

    for product_name, score in top_recs_scores.items():
        score_collab = collab_recs.get(product_name, 0)
        score_content = content_recs.get(product_name, 0)

        # Ambil kode produk rekomendasi
        rec_code = product_name_to_code.get(product_name)

        # Default alasan jika data terbatas
        fallback_reason = (
            f"Produk ini menunjukkan potensi yang baik berdasarkan pola investasi pengguna lain yang serupa. "
            f"Dengan dana kelolaan yang stabil, produk ini layak dipertimbangkan sebagai penambahan portofolio Anda."
        )

        # Jika content lebih dominan
        if score_content * w_content > score_collab * w_collab and rec_code in product_similarity_df.index and valid_owned:
            # Cari produk yang paling mirip
            similarity = product_similarity_df.loc[valid_owned, rec_code]
            most_similar_code = similarity.idxmax()
            owned_name = products_df.loc[products_df['Product Code'] == most_similar_code, 'Product Name'].iloc[0]

            # Ambil detail karakteristik
            rec_chars = product_features.loc[rec_code]
            structure = rec_chars.get('Structure Type', 'tidak diketahui')
            payout = rec_chars.get('Frequency Of Payout', 'tidak diketahui')

            # Ambil Fund Size langsung dari products_df
            fund_size = products_df.loc[products_df['Product Code'] == rec_code, 'Fund Size (RM)'].iloc[0]

            reason = (
                f"Direkomendasikan karena memiliki struktur investasi dan frekuensi pembagian dividen yang serupa dengan '{owned_name}' yang telah Anda miliki. "
                f"Karakteristik produk ini menunjukkan konsistensi pada preferensi penempatan dana Anda sebelumnya. "
                f"Dengan dana kelolaan sebesar RM {fund_size}, produk ini menunjukkan kestabilan yang baik di pasar. "
                f"Produk ini layak dipertimbangkan untuk memperkuat portofolio Anda tanpa keluar dari profil risiko yang ada."
            )

        # Jika collaborative lebih dominan
        elif score_collab * w_collab > score_content * w_content:
            # Ambil Fund Size langsung dari products_df
            fund_size = products_df.loc[products_df['Product Code'] == rec_code, 'Fund Size (RM)'].iloc[0]

            reason = (
                f"Direkomendasikan karena produk ini banyak diminati oleh investor dengan profil penempatan dana yang mirip dengan Anda. "
                f"Tingkat popularitasnya di kalangan investor serupa menunjukkan tingkat kepercayaan yang tinggi. "
                f"Dengan dana kelolaan sebesar RM {fund_size}, produk ini menunjukkan kestabilan dan kredibilitas yang kuat. "
                f"Produk ini dapat menjadi pilihan strategis untuk memperluas portofolio Anda."
            )

        else:
            reason = fallback_reason

        reasons.append(reason)

    result_df = pd.DataFrame({'Skor': top_recs_scores, 'Alasan': reasons})
    return result_df

# --- Contoh Penggunaan (Tidak perlu diubah, akan otomatis menampilkan alasan baru) ---
if not orders_df.empty:
    target_client_id = orders_df['Client ID'].iloc[0] 
    
    print(f"\n✨ Rekomendasi Investasi untuk Client ID: {target_client_id} ✨\n")

    owned_investments = merged_df[merged_df['Client ID'] == target_client_id]['Product Name'].dropna().unique()
    print("Produk yang sudah dimiliki:")
    for p in owned_investments:
        print(f"- {p}")
    print("\n----------------------------------")

    final_recommendations = get_hybrid_recommendations(target_client_id, top_n=5)

    print("Top 5 Rekomendasi Produk Baru:")
    if final_recommendations.empty:
        print("Tidak dapat memberikan rekomendasi. Klien mungkin baru atau datanya kurang.")
    else:
        for product_name, row in final_recommendations.iterrows():
            score = row['Skor']
            reason = row['Alasan']
            print(f"\n- {product_name} (Skor: {score:.2f})")
            print(f"  └─ alasan: {reason}")

        buat_laporan_pdf(
        client_id=target_client_id,
        owned_investments=owned_investments,
        hybrid_recs_df=final_recommendations)
else:
    print("File 'Product Orders.xlsx' kosong, tidak ada data untuk diproses.")
