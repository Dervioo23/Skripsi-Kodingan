import json
import re
from datetime import datetime
from collections import Counter
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
import subprocess
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

# ============================================================================
# KONFIGURASI
# ============================================================================

# File input dan output (relative to project root)
INPUT_FILE = 'C:/Kodingan Skripsi2/data/raw/result2.json'
OUTPUT_FILE = 'C:/Kodingan Skripsi2/data/processed/transaksi_final2.xlsx'
# Kode produk yang DIPERTAHANKAN (Produk Digital)
KODE_DIPERTAHANKAN = {
    # Pulsa
    'T',    # Telkomsel
    'TT',   # Telkomsel
    'AX',   # Axis
    'TR',   # Tri
    'I',    # Indosat
    'X',    # XL
    'SF',   # Smartfren
    
    # Token PLN
    'PLN',
    
    # Paket Nelpon
    'TELP',
    
    # E-Wallet
    'DN',   # Dana
    'GJC',  # GoPay Customer
    'GJD',  # GoPay Driver
    'MAX',  # Maxim
    'SHP',  # ShopeePay
    'OVO',  # OVO
    'LA',   # LinkAja
    
    # Top Up Game
    'CPH',  # Higgs Domino
    'GHD',  # Higgs Domino Koin
    'FF',   # Free Fire
    'FFM',  # Free Fire Member
    'ML',   # Mobile Legends
}

# Mapping kategori produk dengan nama lengkap
KATEGORI_PRODUK = {
    'DN': 'E-Wallet Dana',
    'PLN': 'Token PLN',
    'T': 'Pulsa Telkomsel',
    'TT': 'Pulsa Telkomsel',
    'CPH': 'Top Up Game Higgs Domino',
    'MAX': 'E-Wallet Maxim',
    'AX': 'Pulsa Axis',
    'GJC': 'E-Wallet GoPay Customer',
    'TELP': 'Paket Nelpon',
    'TR': 'Pulsa Tri',
    'I': 'Pulsa Indosat',
    'FF': 'Top Up Game Free Fire',
    'SHP': 'E-Wallet ShopeePay',
    'OVO': 'E-Wallet OVO',
    'X': 'Pulsa XL',
    'GJD': 'E-Wallet GoPay Driver',
    'GHD': 'Top Up Game Higgs Domino Koin',
    'SF': 'Pulsa Smartfren',
    'ML': 'Top Up Game Mobile Legends',
    'LA': 'E-Wallet LinkAja',
    'FFM': 'Top Up Game Free Fire Member'
}

# Mapping hari Indonesia
HARI_MAP = {
    'Monday': 'Senin', 'Tuesday': 'Selasa', 'Wednesday': 'Rabu',
    'Thursday': 'Kamis', 'Friday': 'Jumat', 'Saturday': 'Sabtu', 'Sunday': 'Minggu'
}

# ============================================================================
# FUNGSI UTAMA
# ============================================================================

def load_data(filename):
    """Load data dari file JSON"""
    print(f"[1/5] Loading data dari {filename}...")
    with open(filename, 'r', encoding='utf-8') as f:
        data = json.load(f)
    messages = data.get('messages', [])
    print(f"      Total pesan: {len(messages):,}")
    return messages

def extract_text(text_content):
    """Ekstrak text dari format Telegram yang bisa berupa string atau list"""
    if isinstance(text_content, str):
        return text_content
    elif isinstance(text_content, list):
        full_text = ''
        for item in text_content:
            if isinstance(item, str):
                full_text += item
            elif isinstance(item, dict):
                full_text += item.get('text', '')
        return full_text
    return ''

def filter_sukses_dengan_saldo(messages):
    """Filter transaksi sukses yang memiliki pola pengurangan saldo"""
    print("[2/5] Filtering transaksi sukses dengan pengurangan saldo...")
    
    # Pattern untuk mendeteksi pengurangan saldo
    saldo_pattern = re.compile(
        r'saldo\s+awal\s+([\d.,]+)\s*-\s*([\d.,]+)\s*=\s*([\d.,]+)',
        re.IGNORECASE
    )
    
    sukses_transactions = []
    
    for msg in messages:
        if msg.get('from_id') == 'user252271997':  # Messages from the bot
            full_text = extract_text(msg.get('text', ''))
            
            if 'SUKSES' in full_text.upper():
                match = saldo_pattern.search(full_text)
                if match:
                    saldo_awal_str = match.group(1).replace('.', '').replace(',', '')
                    potongan_str = match.group(2).replace('.', '').replace(',', '')
                    saldo_akhir_str = match.group(3).replace('.', '').replace(',', '')
                    
                    try:
                        sukses_transactions.append({
                            'id': msg.get('id'),
                            'date': msg.get('date'),
                            'text': full_text,
                            'saldo_awal': int(saldo_awal_str),
                            'potongan': int(potongan_str),
                            'saldo_akhir': int(saldo_akhir_str)
                        })
                    except ValueError:
                        continue
    
    print(f"      Transaksi sukses dengan saldo: {len(sukses_transactions):,}")
    return sukses_transactions

def filter_produk_digital(transaksi):
    """Filter hanya transaksi produk digital"""
    print("[3/5] Filtering produk digital...")
    
    # Pattern untuk kode produk
    product_pattern = re.compile(r'SUKSES:\s*([A-Z]+)\d*\s+ke', re.IGNORECASE)
    
    filtered = []
    kode_counter = Counter()
    
    for trx in transaksi:
        text = trx['text']
        match = product_pattern.search(text)
        
        if match:
            kode = match.group(1).upper()
            if kode in KODE_DIPERTAHANKAN:
                trx['kode_produk'] = kode
                filtered.append(trx)
                kode_counter[kode] += 1
    
    print(f"      Transaksi produk digital: {len(filtered):,}")
    
    # Tampilkan breakdown
    print("\n      Breakdown per kategori:")
    kategori_count = Counter()
    for kode, count in kode_counter.items():
        kategori_count[KATEGORI_PRODUK.get(kode, 'Lainnya')] += count
    for kat, count in sorted(kategori_count.items(), key=lambda x: x[1], reverse=True):
        print(f"        - {kat}: {count:,}")
    
    return filtered

def restructure_data(transaksi):
    """Restructure data ke format kolom akhir"""
    print("\n[4/5] Restructuring data...")
    
    # Pattern untuk ekstrak detail
    trx_pattern = re.compile(r'SUKSES:\s*([A-Z]+\d*)\s+ke\s+(\S+)\s+SN:\s*([^,]+)', re.IGNORECASE)
    hari_pattern = re.compile(r'@(\w+)[/,]', re.IGNORECASE)
    
    hasil = []
    
    for trx in transaksi:
        text = trx['text']
        date_str = trx['date']
        
        # Parse tanggal dan waktu
        try:
            dt = datetime.fromisoformat(date_str)
            tanggal = dt.strftime('%Y-%m-%d')
            waktu = dt.strftime('%H:%M:%S')
            hari_en = dt.strftime('%A')
            hari = HARI_MAP.get(hari_en, hari_en)
        except:
            tanggal, waktu, hari = '', '', ''
        
        # Coba ekstrak hari dari text
        hari_match = hari_pattern.search(text)
        if hari_match:
            hari_text = hari_match.group(1).capitalize()
            if hari_text in HARI_MAP.values():
                hari = hari_text
        
        # Ekstrak detail transaksi
        trx_match = trx_pattern.search(text)
        if trx_match:
            kode_transaksi = trx_match.group(1).upper()
            nomor_transaksi = trx_match.group(2)
            nomor_seri = trx_match.group(3).strip()
            
            kode_produk_match = re.match(r'^([A-Z]+)', kode_transaksi)
            kode_produk = kode_produk_match.group(1) if kode_produk_match else kode_transaksi
        else:
            kode_transaksi, kode_produk, nomor_transaksi, nomor_seri = '', '', '', ''
        
        # Dapatkan kategori produk
        kategori_produk = KATEGORI_PRODUK.get(kode_produk, '')
        
        hasil.append({
            'Tanggal': tanggal,
            'Waktu': waktu,
            'Hari': hari,
            'Kategori_Produk': kategori_produk,
            'Kode_Produk': kode_produk,
            'Kode_Transaksi': kode_transaksi,
            'Nomor_Transaksi': nomor_transaksi,
            'Nomor_Seri': nomor_seri,
            'Saldo': trx['saldo_awal'],
            'Harga_Jual': trx['potongan']
        })
    
    print(f"      Data siap: {len(hasil):,} baris")
    return hasil

def save_to_excel(data, filename):
    """Simpan data ke file Excel dengan formatting"""
    print(f"\n[5/5] Menyimpan ke {filename}...")
    
    wb = Workbook()
    ws = wb.active
    ws.title = "Transaksi Produk Digital"
    
    # Header
    headers = ['Tanggal', 'Waktu', 'Hari', 'Kategori_Produk', 'Kode_Produk', 'Kode_Transaksi', 
               'Nomor_Transaksi', 'Nomor_Seri', 'Saldo', 'Harga_Jual']
    
    # Style untuk header
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_alignment = Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )
    
    # Tulis header
    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border
    
    # Tulis data
    for row_idx, row_data in enumerate(data, 2):
        for col_idx, header in enumerate(headers, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=row_data.get(header, ''))
            cell.border = thin_border
            
            # Format angka
            if header in ['Saldo', 'Harga_Jual']:
                cell.number_format = '#,##0'
                cell.alignment = Alignment(horizontal="right")
            elif header in ['Tanggal', 'Waktu', 'Hari', 'Kode_Produk', 'Kode_Transaksi']:
                cell.alignment = Alignment(horizontal="center")
            elif header == 'Kategori_Produk':
                cell.alignment = Alignment(horizontal="left")
    
    # Auto-fit column width
    column_widths = {
        'A': 12,  # Tanggal
        'B': 10,  # Waktu
        'C': 10,  # Hari
        'D': 30,  # Kategori_Produk
        'E': 12,  # Kode_Produk
        'F': 15,  # Kode_Transaksi
        'G': 20,  # Nomor_Transaksi
        'H': 40,  # Nomor_Seri
        'I': 15,  # Saldo
        'J': 12,  # Harga_Jual
    }
    
    for col_letter, width in column_widths.items():
        ws.column_dimensions[col_letter].width = width
    
    # Freeze pane
    ws.freeze_panes = 'A2'
    
    # Simpan
    wb.save(filename)
    print(f"      File berhasil disimpan: {filename}")
    print(f"      Total: {len(data):,} transaksi")

def main():
    """Fungsi utama"""
    print("=" * 60)
    print("EKSTRAKSI TRANSAKSI PRODUK DIGITAL")
    print("=" * 60)
    print()
    
    # Step 1: Load data
    messages = load_data(INPUT_FILE)
    
    # Step 2: Filter sukses dengan saldo
    sukses = filter_sukses_dengan_saldo(messages)
    
    # Step 3: Filter produk digital
    produk_digital = filter_produk_digital(sukses)
    
    # Step 4: Restructure data
    hasil = restructure_data(produk_digital)
    
    # Step 5: Save to Excel
    save_to_excel(hasil, OUTPUT_FILE)
    
    print()
    print("=" * 60)
    print("SELESAI!")
    print("=" * 60)
    
    # Hitung total nilai
    total_nilai = sum(row['Harga_Jual'] for row in hasil)
    print(f"\nRingkasan:")
    print(f"  - Total Transaksi: {len(hasil):,}")
    print(f"  - Total Nilai: Rp {total_nilai:,}")
    print(f"  - Output: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
