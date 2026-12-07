"""Uji asap aplikasi Gaji Wajar dengan Streamlit AppTest.

Jalankan dari folder multimodal-salary-prediction:
    python tests/test_app.py
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def cek(at, langkah):
    assert not at.exception, f"{langkah}: {at.exception}"
    print(f"OK  {langkah}")


def main():
    at = AppTest.from_file(APP, default_timeout=240).run()
    cek(at, "halaman Cek gaji (keadaan isi iklan)")

    # isi form manual
    at.text_input[0].input("Senior Data Analyst")
    at.text_area[0].input("We need a Senior Data Analyst with SQL, Python, Tableau and A/B testing experience. " * 4)
    at.button(key="FormSubmitter:iklan_form-Hitung gaji wajar").click().run()
    cek(at, "submit form -> keadaan hasil")
    assert any("Gaji wajar" in str(h.proto) for h in at.get("html")), "angka utama tidak tampil"

    # tawaran
    at.text_input(key="tawaran").input("120.000").run()
    cek(at, "isi tawaran")
    html = " ".join(str(h.proto) for h in at.get("html"))
    assert any(v in html for v in ("Masih wajar", "Di bawah rentang wajar", "Di atas rentang wajar")), "vonis tidak tampil"

    # simulasi skill
    if at.checkbox:
        at.checkbox[0].check().run()
        cek(at, "centang simulasi skill")

    # ubah iklan -> contoh 1-klik
    at.button(key="ubah_atas").click().run()
    cek(at, "kembali ke keadaan isi iklan")
    for nama in ("Perawat", "Quant Researcher", "Data Analyst"):
        at.button(key=f"contoh_{nama}").click().run()
        cek(at, f"contoh 1-klik: {nama}")
        at.button(key="ubah_atas").click().run()

    at.switch_page("halaman/cari_profesi.py").run()
    cek(at, "halaman Cari profesi")
    for profesi in ("Data Analyst", "Registered Nurse", "Paralegal"):
        at.text_input(key="cari_profesi").input(profesi).run()
        cek(at, f"cari profesi: {profesi}")
        html = " ".join(str(h.proto) for h in at.get("html"))
        assert "Posisi yang berkaitan" in html and "Yang biasanya diminta" in html and "Soft skill" in html, "hasil cari profesi tidak tampil"
    at.switch_page("halaman/hasil_penelitian.py").run()
    cek(at, "halaman Hasil penelitian")
    html = " ".join(str(h.proto) for h in at.get("html"))
    assert "Pertanyaan 2" in html and "Pertanyaan 3" in html, "grafik RQ2/RQ3 tidak tampil"
    assert not any("Cari profesi" in str(h.proto) and "Profesi apa" in str(h.proto) for h in at.get("html"))
    print("SEMUA LULUS")


if __name__ == "__main__":
    main()
