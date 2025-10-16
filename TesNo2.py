import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder
import numpy as np
from fpdf import FPDF 
from datetime import datetime

# --- Bagian 1: Memuat dan Menggabungkan Data ---
print("Langkah 1: Memuat dan Menggabungkan Data...")
try:
    orders_df = pd.read_excel('Product Orders.xlsx', header=1) 
    products_df = pd.read_csv('Product List.csv')
    dividends_df = pd.read_csv('Product Dividend Schedules.csv')
except FileNotFoundError as e:
    print(f"Error: {e}. Pastikan file berada di folder yang sama.")
    exit()

merged_df = pd.merge(orders_df, products_df, left_on='Product', right_on='Product Code', how='left')
merged_df = pd.merge(merged_df, dividends_df, left_on='Product Code', right_on='Fund Code', how='left', suffixes=('', '_dividen'))
print("Data berhasil dimuat dan digabungkan.")
print("-" * 30)

# Pembersihan Data 'Placement Amount (RM)'
print("Membersihkan kolom 'Placement Amount (RM)'...")
merged_df['Placement Amount (RM)'] = merged_df['Placement Amount (RM)'].astype(str).str.replace(',', '')
merged_df['Placement Amount (RM)'] = pd.to_numeric(merged_df['Placement Amount (RM)'], errors='coerce')
merged_df.dropna(subset=['Placement Amount (RM)'], inplace=True)
print("Pembersihan data selesai.")
print("-" * 30)

# --- Bagian 2: Collaborative Filtering (Model Produk Terbaik) ---
print("Langkah 2: Membangun Model Collaborative Filtering...")
interaction_matrix = merged_df.pivot_table(index='Client ID', columns='Product Name', values='Placement Amount (RM)').fillna(0)
client_similarity = cosine_similarity(interaction_matrix)
client_similarity_df = pd.DataFrame(client_similarity, index=interaction_matrix.index, columns=interaction_matrix.index)

def get_collaborative_recommendations(client_id, top_n=5):
    if client_id not in client_similarity_df.index: return pd.Series(dtype='float64')
    similar_clients = client_similarity_df[client_id].sort_values(ascending=False)[1:]
    similar_clients_investments = interaction_matrix.loc[similar_clients.index]
    recommendation_scores = similar_clients_investments.apply(lambda row: row * similar_clients.loc[row.name], axis=1).sum()
    return recommendation_scores.nlargest(top_n)

print("Model Collaborative Filtering siap.")
print("-" * 30)


# --- Bagian 3: Content-Based Filtering (Model Produk Terbaik) ---
print("Langkah 3: Membangun Model Content-Based Filtering...")
product_features = products_df.join(dividends_df.set_index('Fund Code'), on='Product Code', rsuffix='_dividen').drop_duplicates(subset=['Product Code']).set_index('Product Code')
product_features.dropna(subset=['Structure Type', 'Frequency Of Payout'], inplace=True)
encoder = OneHotEncoder(handle_unknown='ignore')
encoded_features = encoder.fit_transform(product_features[['Structure Type', 'Frequency Of Payout']])
product_similarity = cosine_similarity(encoded_features)
product_similarity_df = pd.DataFrame(product_similarity, index=product_features.index, columns=product_features.index)

def get_content_based_recommendations(client_id, top_n=5):
    client_investments = merged_df[merged_df['Client ID'] == client_id]['Product Code'].dropna().unique()
    if len(client_investments) == 0: return pd.Series(dtype='float64')
    valid_investments = [inv for inv in client_investments if inv in product_similarity_df.index]
    if not valid_investments: return pd.Series(dtype='float64')
    similar_products = product_similarity_df.loc[valid_investments].mean().sort_values(ascending=False)
    product_mapping = products_df.set_index('Product Code')['Product Name']
    recommendations = similar_products
    recommendations.index = recommendations.index.map(product_mapping)
    recommendations.dropna(inplace=True)
    return recommendations.nlargest(top_n)

print("Model Content-Based Filtering siap.")
print("-" * 30)

# --- FUNGSI BARU UNTUK MEMBUAT PDF ---
from fpdf.enums import XPos, YPos
from fpdf.fonts import FontFace
def buat_laporan_pdf(client_id, owned_investments, content_recs, collab_recs, hybrid_recs):
    pdf = FPDF()
    pdf.add_page()
    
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

    # Helper function untuk membuat tabel sederhana
    def buat_tabel(title, data, headers):
        pdf.set_font('Helvetica', 'B', 12)
        pdf.cell(0, 10, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        
        # --- PERBAIKAN 1: Buat objek FontFace ---
        heading_style = FontFace(emphasis="B")
        
        with pdf.table(col_widths=(120, 50), text_align="LEFT", headings_style=heading_style) as table:
            headings = table.row()
            for header in headers:
                headings.cell(header, align='CENTER')
            
            if not data:
                row = table.row()
                row.cell('Tidak ada rekomendasi.', colspan=2, align='C')
            else:
                for row_data in data:
                    row = table.row()
                    row.cell(str(row_data[0]))
                    row.cell(str(row_data[1]), align='R')
        pdf.ln(5)

    data_content = [(prod, f"{score:.2f}") for prod, score in content_recs.items()]
    buat_tabel('1. Berdasarkan Histori Personal (Content-Based)', data_content, ['Produk', 'Skor Kemiripan'])
    data_collab = [(prod, f"{score:.0f}") for prod, score in collab_recs.items()]
    buat_tabel('2. Berdasarkan Tren Pasar (Collaborative)', data_collab, ['Produk', 'Skor Popularitas'])

    # Tabel Rekomendasi Gabungan (Hybrid)
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 10, '3. Rekomendasi Gabungan (Hybrid) - Pilihan Terbaik', new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    if not hybrid_recs:
        pdf.set_font('Helvetica', '', 10)
        pdf.cell(0, 10, 'Tidak ada rekomendasi.', border=1, align='C')
    else:
        table_data = []
        for rec in hybrid_recs:
            # ... (logika untuk menyiapkan data tabel tidak berubah)
            owned_tag = "[DIMILIKI]" if rec['Is Owned'] else "[PELUANG BARU]"
            product_info = f"{rec['Product']} {owned_tag}\n(Skor: {rec['Skor']:.2f})"
            val_collab = rec['Percent Collab'].iloc[0] if isinstance(rec['Percent Collab'], pd.Series) else rec['Percent Collab']
            val_content = rec['Percent Content'].iloc[0] if isinstance(rec['Percent Content'], pd.Series) else rec['Percent Content']
            reason_collab = f"Tren ({val_collab:.0f}%): {rec['Reason Collab']}"
            reason_content = f"Histori ({val_content:.0f}%): {rec['Reason Content']}"
            analysis_text = f"{reason_collab}\n{reason_content}"
            table_data.append([product_info, analysis_text])
            
        pdf.set_font("Helvetica", size=9)
        # --- PERBAIKAN 2: Buat objek FontFace ---
        heading_style_hybrid = FontFace(emphasis="B")

        with pdf.table(col_widths=(70, 110), text_align="LEFT", borders_layout="HORIZONTAL_LINES", headings_style=heading_style_hybrid) as table:
            headings = table.row()
            headings.cell("Produk", align='CENTER')
            headings.cell("Analisis Rekomendasi", align='CENTER')

            for row_data in table_data:
                row = table.row()
                row.cell(row_data[0])
                row.cell(row_data[1])

    # Simpan file PDF
    file_name = f"Laporan_Rekomendasi_No2_{client_id}.pdf"
    pdf.output(file_name)
    print("\n" + "="*50 + "\n")
    print(f"✅ Laporan PDF berhasil dibuat: {file_name}")
    print("="*50)

# --- Bagian 4: Fungsi Hybrid Recommendation (Tidak diubah) ---
def get_hybrid_recommendations(client_id, owned_products_list, top_n=5, w_collab=0.6, w_content=0.4):
    collab_recs = get_collaborative_recommendations(client_id, top_n * 5)
    content_recs = get_content_based_recommendations(client_id, top_n * 5)
    
    if not collab_recs.empty:
        collab_recs = (collab_recs - collab_recs.min()) / (collab_recs.max() - collab_recs.min()) if collab_recs.max() > collab_recs.min() else collab_recs.fillna(0)
    if not content_recs.empty:
        content_recs = (content_recs - content_recs.min()) / (content_recs.max() - content_recs.min()) if content_recs.max() > content_recs.min() else content_recs.fillna(0)
        
    hybrid_scores = (collab_recs * w_collab).add(content_recs * w_content, fill_value=0)
    top_recs_scores = hybrid_scores.nlargest(top_n)

    analysis_results = []
    product_name_to_code = products_df.set_index('Product Name')['Product Code']
    
    for product, total_score in top_recs_scores.items():
        is_owned = product in owned_products_list
        score_collab, contrib_collab = collab_recs.get(product, 0), collab_recs.get(product, 0) * w_collab
        score_content, contrib_content = content_recs.get(product, 0), content_recs.get(product, 0) * w_content
        percent_collab, percent_content = (contrib_collab / total_score * 100) if total_score > 0 else 0, (contrib_content / total_score * 100) if total_score > 0 else 0
        if is_owned:
            reason_collab = "Pilihan Anda terbukti tepat, produk ini tetap populer di kalangan investor serupa."
            reason_content = "Sangat sesuai dengan profil investasi inti dan preferensi historis Anda."
        else:
            reason_collab = "Populer di kalangan investor lain dengan profil mirip Anda."
            rec_product_code = product_name_to_code.get(product)
            client_investments = merged_df[merged_df['Client ID'] == client_id]['Product Code'].dropna().unique()
            valid_investments = [inv for inv in client_investments if inv in product_similarity_df.index]
            if valid_investments and rec_product_code in product_similarity_df.columns:
                similarity_to_owned = product_similarity_df.loc[valid_investments, rec_product_code]
                most_similar_owned_code = similarity_to_owned.idxmax()
                most_similar_owned_name = products_df.loc[products_df['Product Code'] == most_similar_owned_code, 'Product Name'].iloc[0]
                rec_chars = product_features.loc[rec_product_code]
                reason_content = f"Peluang baru yang mirip dengan '{most_similar_owned_name}' Anda (Jenis: {rec_chars['Structure Type']}, Payout: {rec_chars['Frequency Of Payout']})."
            else:
                reason_content = "Peluang baru yang cocok dengan preferensi Anda."
        analysis_results.append({
            "Product": product, "Skor": total_score, "Is Owned": is_owned,
            "Reason Collab": reason_collab, "Percent Collab": percent_collab,
            "Reason Content": reason_content, "Percent Content": percent_content
        })
    return analysis_results

# --- Contoh Penggunaan (MODIFIKASI: Output dipisah menjadi 3 bagian) ---
if not orders_df.empty:
    target_client_id = orders_df['Client ID'].iloc[0] 
    print(f"\n✨ Analisis Rekomendasi Lengkap untuk Client ID: {target_client_id} ✨\n")
    owned_investments = merged_df[merged_df['Client ID'] == target_client_id]['Product Name'].dropna().unique()
    print("Produk yang sudah dimiliki:")
    for p in owned_investments: print(f"- {p}")
    print("\n" + "="*50 + "\n")
    # Panggil semua fungsi rekomendasi

    # --- 1. Panggil dan tampilkan rekomendasi berdasarkan HISTORI PERSONAL ---
    print("1. Rekomendasi Berdasarkan Histori Personal Anda (Content-Based)")
    print("   (Produk dengan karakteristik paling mirip portofolio Anda)")
    content_recommendations = get_content_based_recommendations(target_client_id, top_n=5)
    if content_recommendations.empty:
        print("   -> Tidak ada rekomendasi berbasis konten.")
    else:
        for product, score in content_recommendations.items():
            owned_tag = "[DIMILIKI]" if product in owned_investments else ""
            print(f"   - {product} {owned_tag} (Skor Kemiripan: {score:.2f})")
    print("\n" + "="*50 + "\n")

    # --- 2. Panggil dan tampilkan rekomendasi berdasarkan TREN PASAR ---
    print("2. Rekomendasi Berdasarkan Tren Pasar (Collaborative Filtering)")
    print("   (Produk yang populer di kalangan investor serupa Anda)")
    collab_recommendations = get_collaborative_recommendations(target_client_id, top_n=5)
    if collab_recommendations.empty:
        print("   -> Tidak ada rekomendasi berbasis tren.")
    else:
        for product, score in collab_recommendations.items():
            owned_tag = "[DIMILIKI]" if product in owned_investments else ""
            print(f"   - {product} {owned_tag} (Skor Popularitas: {score:.0f})")
    print("\n" + "="*50 + "\n")

    # --- 3. Panggil dan tampilkan rekomendasi GABUNGAN (HYBRID) ---
    print("3. Rekomendasi Gabungan (Hybrid) - Pilihan Terbaik untuk Anda")
    hybrid_recommendations = get_hybrid_recommendations(target_client_id, owned_investments, top_n=5)
    if not hybrid_recommendations:
        print("   -> Tidak dapat memberikan rekomendasi.")
    else:
        for rec in hybrid_recommendations:
            owned_tag = "[DIMILIKI - SARAN TOP-UP]" if rec['Is Owned'] else "[PELUANG BARU]"
            print(f"\n- {rec['Product']} {owned_tag} (Skor Total: {rec['Skor']:.2f})")
            print("  └─ Analisis Rekomendasi:")
            
            # --- PERBAIKAN DI DUA BARIS DI BAWAH INI ---
            # Ganti .item() menjadi .iloc[0] untuk mengambil nilai pertama jika ada duplikat
            if (rec['Percent Collab'] > 0).any(): 
                # Cek jika itu Series, ambil iloc[0], jika tidak, gunakan seperti biasa
                val_collab = rec['Percent Collab'].iloc[0] if isinstance(rec['Percent Collab'], pd.Series) else rec['Percent Collab']
                print(f"     ▶ (Tren) Kontribusi {val_collab:.0f}%: {rec['Reason Collab']}")

            if (rec['Percent Content'] > 0).any(): 
                # Cek jika itu Series, ambil iloc[0], jika tidak, gunakan seperti biasa
                val_content = rec['Percent Content'].iloc[0] if isinstance(rec['Percent Content'], pd.Series) else rec['Percent Content']
                print(f"     ▶ (Histori) Kontribusi {val_content:.0f}%: {rec['Reason Content']}")

        buat_laporan_pdf(
        client_id=target_client_id,
        owned_investments=owned_investments,
        content_recs=content_recommendations,
        collab_recs=collab_recommendations,
        hybrid_recs=hybrid_recommendations)

else:
    print("File 'Product Orders.xlsx' kosong, tidak ada data untuk diproses.")
