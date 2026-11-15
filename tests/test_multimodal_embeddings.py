"""Unit tests for MultimodalEmbedder and Cross-Modal Semantic Retrieval."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from credo.detectors.rag.multimodal_embeddings import MultimodalEmbedder, _cosine_similarity


def test_cosine_similarity():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    c = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    assert pytest.approx(1.0, rel=1e-4) == _cosine_similarity(a, b)
    assert pytest.approx(0.0, abs=1e-4) == _cosine_similarity(a, c)


def test_multimodal_embedder_empty_text():
    embedder = MultimodalEmbedder()
    vec = embedder.embed_text("")
    assert isinstance(vec, np.ndarray)
    assert np.all(vec == 0.0)


def test_multimodal_embedder_text():
    embedder = MultimodalEmbedder()
    vec = embedder.embed_text("Election results declared invalid by supreme court")
    assert isinstance(vec, np.ndarray)
    assert len(vec) in (768, 1024)
    norm = np.linalg.norm(vec)
    assert pytest.approx(1.0, rel=1e-2) == norm


def test_multimodal_embedder_missing_image():
    embedder = MultimodalEmbedder()
    res = embedder.embed_image("non_existent_image_path_123.jpg")
    assert res is None


def test_multimodal_embedder_image(tmp_path):
    img_path = tmp_path / "test_frame.jpg"
    img = Image.new("RGB", (64, 64), color=(120, 200, 80))
    img.save(img_path)

    embedder = MultimodalEmbedder()
    vec = embedder.embed_image(img_path)
    assert vec is not None
    assert len(vec) == 512
    norm = np.linalg.norm(vec)
    assert pytest.approx(1.0, rel=1e-2) == norm


def test_multimodal_embedder_clip_failure_does_not_cascade(tmp_path):
    """When CLIP transformer model fails to load, subsequent calls fall back cleanly without 'NoneType' callable."""
    img_path = tmp_path / "test_frame.jpg"
    img = Image.new("RGB", (64, 64), color=(100, 100, 100))
    img.save(img_path)

    embedder = MultimodalEmbedder()
    # Simulate clip processor loading but model failing
    with patch("transformers.CLIPVisionModelWithProjection.from_pretrained", side_effect=RuntimeError("Simulated weight load failure")):
        vec1 = embedder.embed_image(img_path)
        assert vec1 is not None
        assert embedder._clip_failed is True
        assert embedder._clip_model is None
        assert embedder._clip_processor is None

    # Next call on another frame should fall back directly without attempting broken call
    vec2 = embedder.embed_image(img_path)
    assert vec2 is not None
    assert len(vec2) == 512


def test_compute_crossmodal_alignment(tmp_path):
    frames = []
    for i in range(3):
        p = tmp_path / f"frame_{i}.jpg"
        Image.new("RGB", (32, 32), color=(i * 40, 50, 80)).save(p)
        frames.append(str(p))

    embedder = MultimodalEmbedder()
    score, reason = embedder.compute_crossmodal_alignment(
        text="A breaking protest occurred on the main highway",
        frame_paths=frames,
    )
    assert 0.0 <= score <= 1.0
    assert isinstance(reason, str)


def test_classify_visual_medium_handles_frames(tmp_path):
    frames = []
    for i in range(2):
        p = tmp_path / f"sample_{i}.jpg"
        Image.new("RGB", (64, 64), color=(200, 50, 50)).save(p)
        frames.append(str(p))

    embedder = MultimodalEmbedder()
    medium, conf = embedder.classify_visual_medium(frames)
    assert medium in ("animation", "live_action", "inconclusive")
    assert 0.0 <= conf <= 1.0


def test_classify_visual_medium_handles_empty_frames():
    embedder = MultimodalEmbedder()
    medium, conf = embedder.classify_visual_medium([])
    assert medium == "inconclusive"
    assert conf == 0.50

