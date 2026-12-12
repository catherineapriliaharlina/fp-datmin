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
        html = " ".join(str(h.proto) for h in at.get("html"))
        assert "Punya tawaran?" in html, f"tawaran iklan sebelumnya masih terpakai di contoh {nama}"
        at.button(key="ubah_atas").click().run()

    # cukup nama posisi (isi iklan kosong), lewat form
    at.text_input[0].input("Data Analyst")
    at.text_area[0].input("")
    at.button(key="FormSubmitter:iklan_form-Hitung gaji wajar").click().run()
    cek(at, "cukup nama posisi lewat form")
    html = " ".join(str(h.proto) for h in at.get("html"))
    assert "Gaji wajar" in html and "Posisi yang berkaitan" in html and "Soft skill" in html, "hasil/profil tidak tampil"
    assert any("hanya dari nama posisi" in str(i.proto) for i in at.info), "catatan tanpa isi iklan tidak tampil"
    assert "disebut di deskripsimu" not in html, "tanpa deskripsi tapi menyebut 'deskripsimu'"
    at.button(key="ubah_atas").click().run()
    for nama in ("Registered Nurse", "Accountant"):
        at.button(key=f"judul_{nama}").click().run()
        cek(at, f"tombol cepat nama posisi: {nama}")
        at.button(key="ubah_atas").click().run()

    # hasil penelitian: 4 sub-halaman lewat node
    at.switch_page("halaman/hasil_penelitian.py").run()
    cek(at, "halaman Hasil penelitian (RQ1)")
    for n in (2, 3, 4, 1):
        at.button(key=f"rq_node_{n}").click().run()
        cek(at, f"node RQ{n}")
        html = " ".join(str(h.proto) for h in at.get("html"))
        assert f"Pertanyaan penelitian {n}" in html, f"isi RQ{n} tidak tampil"
        for m in {1, 2, 3, 4} - {n}:
            assert f">Pertanyaan penelitian {m}<" not in html, f"RQ{m} ikut tampil di sub-halaman RQ{n}"
    at.button(key="rq_next").click().run()
    cek(at, "tombol berikutnya")
    print("SEMUA LULUS")


if __name__ == "__main__":
    main()
