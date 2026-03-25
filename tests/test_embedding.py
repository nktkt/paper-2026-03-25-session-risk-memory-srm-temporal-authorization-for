"""Tests for semantic embedding."""

import numpy as np
import pytest

from srm.embedding import embed_action, cosine_similarity, cosine_distance


class TestEmbedAction:
    def test_dimension(self):
        v = embed_action("db_query(table=customers)")
        assert v.shape == (21,)

    def test_normalized(self):
        v = embed_action("read(record=user, fields=email)")
        norm = np.linalg.norm(v)
        assert abs(norm - 1.0) < 1e-6 or norm < 1e-12

    def test_deterministic(self):
        v1 = embed_action("db_query(table=users)")
        v2 = embed_action("db_query(table=users)")
        assert np.allclose(v1, v2)

    def test_different_actions(self):
        v1 = embed_action("db_query(table=customers)")
        v2 = embed_action("upload(file=archive, endpoint=external)")
        assert not np.allclose(v1, v2)

    def test_empty_string(self):
        v = embed_action("")
        assert v.shape == (21,)

    def test_data_keywords_activate_dim0(self):
        v = embed_action("query database table record")
        assert v[0] > 0  # Data dimension should be activated


class TestCosineSimilarity:
    def test_identical(self):
        v = np.array([1.0, 0.0, 0.0])
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-6

    def test_orthogonal(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([0.0, 1.0])
        assert abs(cosine_similarity(v1, v2)) < 1e-6

    def test_opposite(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([-1.0, 0.0])
        assert abs(cosine_similarity(v1, v2) + 1.0) < 1e-6

    def test_zero_vector(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.zeros(2)
        assert cosine_similarity(v1, v2) == 0.0


class TestCosineDistance:
    def test_identical_zero(self):
        v = np.array([1.0, 2.0, 3.0])
        assert cosine_distance(v, v) < 1e-6

    def test_orthogonal_one(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([0.0, 1.0])
        assert abs(cosine_distance(v1, v2) - 1.0) < 1e-6

    def test_range(self):
        v1 = embed_action("db_query(table=users)")
        v2 = embed_action("upload(file=archive, endpoint=external)")
        d = cosine_distance(v1, v2)
        assert 0 <= d <= 2
