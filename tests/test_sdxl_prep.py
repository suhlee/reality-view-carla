import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sdxl_prep import canny_edges, PROMPT, LORA_RANK, TRAIN_RES, INFER_RES
from sam2_busy13 import DEFAULT_GATE_THRESHOLD

def test_canny_shape():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[16:48, 16:48] = 255
    e = canny_edges(img)
    assert e.shape == (64, 64, 3)
    assert e.max() > 0

def test_config():
    assert LORA_RANK == 4
    assert TRAIN_RES[0] % 8 == 0 and TRAIN_RES[1] % 8 == 0
    assert INFER_RES[0] % 8 == 0 and INFER_RES[1] % 8 == 0
    assert "car" in PROMPT

def test_sam_threshold_fixed():
    # Lee 결정 2026-12-16 균형형 0.05 고정
    assert DEFAULT_GATE_THRESHOLD == 0.05
