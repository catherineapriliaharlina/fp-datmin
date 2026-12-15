"""Gabungkan bab-bab di docs/laporan/ menjadi satu laporan Word (dan PDF bila Microsoft Word terpasang).

Jalankan dari folder multimodal-salary-prediction:
    python scripts/build_laporan.py          # .docx saja
    python scripts/build_laporan.py --pdf    # .docx + .pdf (perlu Microsoft Word di Windows)

Butuh: pip install pypandoc_binary python-docx pillow
Output: docs/laporan/Laporan_Final_Kelompok9.docx (dan .pdf)

Isi: sampul, abstrak, daftar isi/tabel/gambar (field Word), Bab I–VIII, daftar pustaka, lampiran.
Halaman depan bernomor romawi, Bab I dimulai dari halaman 1.
"""
import argparse
import re
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import pypandoc
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LAP = ROOT / "docs" / "laporan"
OUT = LAP / "Laporan_Final_Kelompok9.docx"

BAB = ["bab1_pendahuluan.md", "bab2_data.md", "bab3_rq1.md", "bab4_rq2.md", "bab5_rq3.md",
       "bab6_rq4.md", "bab7_aplikasi.md", "bab8_kesimpulan.md"]
FILE_MATEMATIKA = {"bab5_rq3.md"}  # satu-satunya bab yang memakai rumus $...$

JUDUL = "Multimodal Salary Prediction: Fusi Teks dan Atribut Tabular untuk Prediksi Gaji dari Lowongan LinkedIn"
ANGGOTA = [("Catherine Aprilia H", "5054251012"), ("Fauzan Tamma H.K", "5054251035"),
           ("Rayyan Muhtar Ali", "5054251051")]
DOSEN = ["Dini Adni Navastara, S.Kom., M.Sc.", "Aldinata Rizky Revanda, S.Kom., M.Kom."]
REPO = "https://github.com/catherineapriliaharlina/fp-datmin"
APP = "https://fp-datmin-7frdvmaxugxfwzsflwhkuw.streamlit.app/"

LEBAR_TEKS_CM = 14.0   # A4 21 cm - margin kiri 4 - kanan 3
TINGGI_MAKS_CM = 15.5

FONT = "Times New Roman"


# ---------------------------------------------------------------- markdown
def blok_gaya(gaya: str, isi: str) -> str:
    return f'::: {{custom-style="{gaya}"}}\n{isi}\n:::\n'


def raw(xml: str) -> str:
    return f"```{{=openxml}}\n{xml}\n```\n"


def field(instr: str, placeholder: str) -> str:
    return raw(
        '<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
        f'<w:r><w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f'<w:r><w:t>{placeholder}</w:t></w:r>'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')


def escape_dolar(teks: str) -> str:
    """$ mata uang -> \\$ agar tidak dibaca sebagai rumus; isi `kode` dibiarkan."""
    bagian = re.split(r"(`[^`\n]*`)", teks)
    return "".join(b if b.startswith("`") else re.sub(r"(?<!\\)\$(?=\d)", r"\\$", b) for b in bagian)


def escape_dolar_bab_rumus(teks: str) -> str:
    """Di bab yang memakai rumus: escape hanya $ mata uang (angka ribuan Indonesia, mis. $42.640)."""
    bagian = re.split(r"(`[^`\n]*`)", teks)
    pola = re.compile(r"(?<![\\$])\$(?=\d{1,3}(?:\.\d{3})+(?![\d,]*\s*[\\=<>+\-]|[\d.,]*\$))")
    return "".join(b if b.startswith("`") else pola.sub(r"\\$", b) for b in bagian)


def lebar_gambar(path: Path) -> float:
    w, h = Image.open(path).size
    return round(min(LEBAR_TEKS_CM, TINGGI_MAKS_CM * w / h), 1)


def olah_bab(nama: str) -> str:
    t = (LAP / nama).read_text(encoding="utf-8").replace("\r\n", "\n")
    # daftar pustaka per bab dibuang; dipakai daftar pustaka gabungan
    t = re.split(r"\n## (?:Daftar Pustaka|Referensi)\s*\n", t)[0]
    # tautan relatif ke berkas repo -> teks biasa
    t = re.sub(r"(?<!!)\[([^\]]+)\]\((?!https?:)[^)]+\)", r"\1", t)
    t = escape_dolar_bab_rumus(t) if nama in FILE_MATEMATIKA else escape_dolar(t)

    keluar = []
    for baris in t.split("\n"):
        m = re.match(r"^!\[[^\]]*\]\(([^)]+)\)\s*$", baris)
        if m:
            p = (LAP / m.group(1)).resolve()
            keluar.append(f"![]({m.group(1)}){{width={lebar_gambar(p)}cm}}")  # relatif thd docs/laporan (--resource-path)
        elif baris.startswith("**Gambar "):
            keluar.append(blok_gaya("Keterangan Gambar", baris))
        elif baris.startswith("**Tabel "):
            keluar.append(blok_gaya("Keterangan Tabel", baris))
        else:
            keluar.append(baris)
    return "\n".join(keluar).strip() + "\n"


def daftar_pustaka() -> str:
    t = (LAP / "daftar_pustaka.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    t = t.split("\n## Bacaan tambahan")[0]
    t = re.sub(r"^# Daftar Pustaka\s*\n+.*?\n(?=## )", "", t, flags=re.S)  # buang paragraf pengantar
    t = t.replace("## Referensi\n", "")
    return "# DAFTAR PUSTAKA\n\n" + t.strip() + "\n"


def halaman_depan() -> str:
    s = [blok_gaya("Sampul Kecil", "LAPORAN FINAL PROJECT"),
         blok_gaya("Sampul Kecil", "Data Mining (N)"),
         blok_gaya("Sampul Judul", JUDUL),
         blok_gaya("Sampul", "Disusun oleh:"),
         blok_gaya("Sampul Tebal", "Kelompok 9")]
    s += [blok_gaya("Sampul", f"{n} ({nrp})") for n, nrp in ANGGOTA]
    s += [blok_gaya("Sampul Jarak", "Dosen Pengampu:")]
    s += [blok_gaya("Sampul", d) for d in DOSEN]
    s += [blok_gaya("Sampul Bawah", "REKAYASA KECERDASAN ARTIFISIAL"), blok_gaya("Sampul Tebal", "2026")]

    abstrak = (LAP / "abstrak.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    abstrak = escape_dolar(re.sub(r"^# ABSTRAK\s*\n", "", abstrak))
    s += [blok_gaya("Judul Depan", "ABSTRAK"), abstrak]
    s += [blok_gaya("Judul Depan", "DAFTAR ISI"),
          field(r'TOC \o "1-2" \h \z \u', "Klik kanan lalu Update Field untuk menampilkan daftar isi.")]
    s += [blok_gaya("Judul Depan", "DAFTAR TABEL"),
          field(r'TOC \h \z \t "Keterangan Tabel,1"', "Klik kanan lalu Update Field.")]
    s += [blok_gaya("Judul Depan", "DAFTAR GAMBAR"),
          field(r'TOC \h \z \t "Keterangan Gambar,1"', "Klik kanan lalu Update Field.")]
    s += [blok_gaya("Penanda Bagian", "AKHIR-HALAMAN-DEPAN")]
    return "\n".join(s)


def lampiran() -> str:
    return ("# LAMPIRAN\n\n"
            "**Lampiran A. Repositori kode.** Seluruh skrip, notebook, konfigurasi, dan hasil analisis tersedia di "
            f"<{REPO}>. Data mentah berukuran besar tidak disertakan dan dapat diunduh dari sumber [D1] dan [D2].\n\n"
            f"**Lampiran B. Aplikasi Gaji Wajar.** Aplikasi dapat diakses di <{APP}>.\n")


def susun_markdown() -> str:
    bagian = [halaman_depan()] + [olah_bab(b) for b in BAB] + [daftar_pustaka(), lampiran()]
    return "\n\n".join(bagian)


# ---------------------------------------------------------------- gaya Word
def atur_font(style, size=12, bold=None, italic=None, color=True):
    f = style.font
    f.name, f.size = FONT, Pt(size)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        rfonts.attrib.pop(qn(a), None)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color:
        f.color.rgb = RGBColor(0, 0, 0)


def gaya_paragraf(doc, nama, base="Normal"):
    st = doc.styles
    try:
        return st[nama]
    except KeyError:
        s = st.add_style(nama, WD_STYLE_TYPE.PARAGRAPH)
        s.base_style = st[base]
        return s


def buat_reference(path: Path):
    data = subprocess.run([pypandoc.get_pandoc_path(), "--print-default-data-file", "reference.docx"],
                          capture_output=True, check=True).stdout
    path.write_bytes(data)
    doc = Document(path)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin, sec.top_margin, sec.right_margin, sec.bottom_margin = Cm(4), Cm(3), Cm(3), Cm(3)

    for nama in ("Normal", "Body Text", "First Paragraph"):
        s = gaya_paragraf(doc, nama)
        atur_font(s, 12)
        pf = s.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        pf.space_before, pf.space_after = Pt(0), Pt(6)
        if nama != "Normal":
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    h = {"Heading 1": 14, "Heading 2": 12, "Heading 3": 12}
    for nama, size in h.items():
        s = doc.styles[nama]
        atur_font(s, size, bold=True, italic=False)
        pf = s.paragraph_format
        pf.space_before, pf.space_after = Pt(12 if nama != "Heading 1" else 0), Pt(12 if nama == "Heading 1" else 6)
        pf.keep_with_next = True
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        if nama == "Heading 1":
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.page_break_before = True
    atur_font(doc.styles["Heading 3"], 12, bold=True, italic=True)

    s = gaya_paragraf(doc, "Compact")
    atur_font(s, 10)
    s.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    s.paragraph_format.space_after = Pt(2)
    s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    for nama, align, keep in (("Keterangan Tabel", WD_ALIGN_PARAGRAPH.CENTER, True),
                              ("Keterangan Gambar", WD_ALIGN_PARAGRAPH.CENTER, False)):
        s = gaya_paragraf(doc, nama)
        atur_font(s, 11)
        pf = s.paragraph_format
        pf.alignment, pf.keep_with_next = align, keep
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.space_before, pf.space_after = Pt(6), Pt(10)

    sampul = {"Sampul": (12, False, 0), "Sampul Tebal": (12, True, 0), "Sampul Kecil": (14, True, 0),
              "Sampul Judul": (16, True, 60), "Sampul Jarak": (12, False, 36), "Sampul Bawah": (12, True, 120)}
    for nama, (size, bold, before) in sampul.items():
        s = gaya_paragraf(doc, nama)
        atur_font(s, size, bold=bold)
        pf = s.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.space_before, pf.space_after = Pt(before), Pt(6 if nama != "Sampul Judul" else 60)

    s = gaya_paragraf(doc, "Judul Depan")
    atur_font(s, 14, bold=True)
    s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s.paragraph_format.page_break_before = True
    s.paragraph_format.space_after = Pt(12)
    gaya_paragraf(doc, "Penanda Bagian")

    for nama in ("Hyperlink",):
        try:
            doc.styles[nama].font.color.rgb = RGBColor(0x1F, 0x4E, 0x8C)
        except KeyError:
            pass
    doc.save(path)


# ---------------------------------------------------------------- pasca-olah
def field_page(paragraph):
    for jenis, isi in (("begin", None), ("instr", " PAGE "), ("separate", None), ("text", "1"), ("end", None)):
        r = OxmlElement("w:r")
        if jenis == "instr":
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = isi
        elif jenis == "text":
            e = OxmlElement("w:t")
            e.text = isi
        else:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), jenis)
        r.append(e)
        paragraph._p.append(r)


def set_pgnum(sectpr, fmt, start=None):
    for old in sectpr.findall(qn("w:pgNumType")):
        sectpr.remove(old)
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:fmt"), fmt)
    if start:
        pg.set(qn("w:start"), str(start))
    sectpr.append(pg)


def border_tabel(tbl):
    tblpr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for sisi in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{sisi}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:color"), "808080")
        b.append(e)
    for old in tblpr.findall(qn("w:tblBorders")):
        tblpr.remove(old)
    tblpr.append(b)
    w = tblpr.find(qn("w:tblW"))
    if w is None:
        w = OxmlElement("w:tblW")
        tblpr.append(w)
    w.set(qn("w:type"), "pct")
    w.set(qn("w:w"), "5000")
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # lebar kolom tetap dari pandoc dibuang; Word menghitung ulang sesuai isi
    lay = tblpr.find(qn("w:tblLayout"))
    if lay is None:
        lay = OxmlElement("w:tblLayout")
        tblpr.append(lay)
    lay.set(qn("w:type"), "autofit")
    for tcw in tbl._tbl.iter(qn("w:tcW")):
        tcw.set(qn("w:type"), "auto")
        tcw.set(qn("w:w"), "0")
    for gc in tbl._tbl.iter(qn("w:gridCol")):
        gc.attrib.pop(qn("w:w"), None)
    # baris judul tabel tebal + diulang di halaman berikut
    if tbl.rows:
        trpr = tbl.rows[0]._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:tblHeader"))
        for cell in tbl.rows[0].cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.bold = True


def pasca_olah(path: Path):
    doc = Document(path)
    body = doc.element.body

    # 1) pisah halaman depan (romawi) dan isi (arab) dengan section break
    penanda = next(p for p in doc.paragraphs if p.text.strip() == "AKHIR-HALAMAN-DEPAN")
    akhir_sectpr = body.find(qn("w:sectPr"))
    depan = deepcopy(akhir_sectpr)
    for e in depan.findall(qn("w:footerReference")) + depan.findall(qn("w:headerReference")):
        depan.remove(e)
    set_pgnum(depan, "lowerRoman", 1)
    tp = OxmlElement("w:titlePg")  # sampul tanpa nomor halaman
    depan.append(tp)
    for t in list(penanda._p):
        if t.tag != qn("w:pPr"):
            penanda._p.remove(t)
    penanda._p.get_or_add_pPr().append(depan)
    set_pgnum(akhir_sectpr, "decimal", 1)

    doc.save(path)
    doc = Document(path)
    for i, sec in enumerate(doc.sections):
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.left_margin, sec.top_margin, sec.right_margin, sec.bottom_margin = Cm(4), Cm(3), Cm(3), Cm(3)
        sec.footer.is_linked_to_previous = False
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field_page(p)
        if i == 0:
            sec.different_first_page_header_footer = True

    # 2) gambar di tengah dan menempel ke keterangannya
    for p in doc.paragraphs:
        if p._p.findall(".//" + qn("w:drawing")):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.first_line_indent = Cm(0)

    # 3) tabel bergaris, lebar penuh
    for tbl in doc.tables:
        border_tabel(tbl)

    # 4) minta Word memperbarui field (daftar isi) saat dibuka
    settings = doc.settings.element
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    settings.append(upd)

    doc.core_properties.title = JUDUL
    doc.core_properties.author = "Kelompok 9"
    doc.save(path)


def ke_pdf_dengan_word(docx: Path) -> Path:
    pdf = docx.with_suffix(".pdf")
    ps = f"""
$ErrorActionPreference = 'Stop'
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {{
  $d = $w.Documents.Open('{docx}')
  foreach ($t in $d.Tables) {{ $t.AllowAutoFit = $true; $t.AutoFitBehavior(1); $t.AutoFitBehavior(2) }}
  $d.Fields.Update() | Out-Null
  foreach ($t in $d.TablesOfContents) {{ $t.Update() | Out-Null }}
  $d.Repaginate()
  foreach ($t in $d.TablesOfContents) {{ $t.UpdatePageNumbers() | Out-Null }}
  $d.Save()
  $d.SaveAs2('{pdf}', 17)
  $d.Close(0)
}} finally {{ $w.Quit() }}
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    return pdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="perbarui daftar isi dan ekspor PDF lewat Microsoft Word")
    ap.add_argument("--md", action="store_true", help="simpan juga markdown gabungan (untuk pemeriksaan)")
    a = ap.parse_args()

    md = susun_markdown()
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "reference.docx"
        buat_reference(ref)
        src = Path(tmp) / "laporan.md"
        src.write_text(md, encoding="utf-8")
        if a.md:
            (Path(tmp).parent / "laporan_gabungan.md").write_text(md, encoding="utf-8")
        pypandoc.convert_file(str(src), "docx", format="markdown+tex_math_single_backslash", outputfile=str(OUT),
                              extra_args=[f"--reference-doc={ref}", f"--resource-path={LAP}"])
    pasca_olah(OUT)
    print("Word:", OUT.relative_to(ROOT))
    if a.pdf:
        print("PDF :", ke_pdf_dengan_word(OUT).relative_to(ROOT))


if __name__ == "__main__":
    sys.exit(main())
