# Tes unit dan integrasi untuk website/backend/main.py
# Cara pakai: taruh di website/backend, lalu jalankan: pytest test_backend.py -v
import os
import sys
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.environ.get("BACKEND_DIR", os.path.dirname(os.path.abspath(__file__))))
import main

client = TestClient(main.app)
FOTO = os.environ.get("FOTO_DIR", "foto_tes")  # isi: A.jpg sampai Z.jpg


def tangan_palsu(label, geser=0.0, skala=1.0):
    titik = [NS(x=geser + skala * (0.1 + i * 0.01), y=geser + skala * (0.2 + i * 0.02)) for i in range(21)]
    return NS(landmark=titik), NS(classification=[NS(label=label)])


def hasil_palsu(*tangan):
    return NS(multi_hand_landmarks=[t[0] for t in tangan] or None,
              multi_handedness=[t[1] for t in tangan])


# Unit test
def test_u1_tanpa_tangan():
    assert main.extract_coordinates(hasil_palsu()) == (None, None)

def test_u2_satu_tangan_84_fitur():
    fitur, _ = main.extract_coordinates(hasil_palsu(tangan_palsu("Left")))
    assert len(fitur) == 84
    assert fitur[42:] == [0.0] * 42

def test_u3_dua_tangan_nilai_0_sampai_1():
    fitur, _ = main.extract_coordinates(hasil_palsu(tangan_palsu("Left"), tangan_palsu("Right", 0.3)))
    assert len(fitur) == 84
    assert min(fitur) >= 0 and max(fitur) <= 1

def test_u4_posisi_dan_jarak_tidak_berpengaruh():
    a, _ = main.extract_coordinates(hasil_palsu(tangan_palsu("Left")))
    b, _ = main.extract_coordinates(hasil_palsu(tangan_palsu("Left", 0.2, 0.5)))
    assert np.allclose(a, b)

def test_u5_output_model():
    p = main.model.predict(np.zeros((1, 84), dtype=np.float32), verbose=0)
    assert p.shape == (1, 26)
    assert abs(p.sum() - 1) < 1e-4


# Integration test
def kirim(isi):
    return client.post("/predict", files={"file": ("f.jpg", isi, "image/jpeg")}).json()

def test_i1_api_jalan():
    assert client.get("/").status_code == 200

def test_i2_file_bukan_gambar():
    assert kirim(b"bukan gambar")["success"] is False

def test_i3_foto_tanpa_tangan():
    ok, buf = cv2.imencode(".jpg", np.full((480, 640, 3), 128, np.uint8))
    r = kirim(buf.tobytes())
    assert r["success"] is True and r["detected"] is False

@pytest.mark.skipif(not os.path.isdir(FOTO), reason="folder foto_tes tidak disertakan")
@pytest.mark.parametrize("huruf", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
def test_i4_huruf(huruf):
    isi = open(os.path.join(FOTO, huruf + ".jpg"), "rb").read()
    for _ in range(3):  # tiga frame, seperti kamera yang menyala
        r = kirim(isi)
    assert r["prediction"] == huruf
