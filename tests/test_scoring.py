import numpy as np
import pytest

from fase_mri.scoring import (
    MU_GEN,
    MU_IMP,
    anon_score,
    cosine_similarity,
    cosine_similarity_matrix,
)


def test_anon_score_anchors():
    assert anon_score(MU_GEN) == pytest.approx(0.0)
    assert anon_score(MU_IMP) == pytest.approx(1.0)
    assert anon_score((MU_GEN + MU_IMP) / 2) == pytest.approx(0.5)


def test_anon_score_clipping():
    assert anon_score(1.0) == 0.0
    assert anon_score(-1.0) == 1.0
    assert anon_score(1.0, clip=False) < 0.0
    assert anon_score(-1.0, clip=False) > 1.0


def test_anon_score_array():
    scores = anon_score(np.array([MU_GEN, MU_IMP]))
    np.testing.assert_allclose(scores, [0.0, 1.0], atol=1e-12)


def test_anon_score_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        anon_score(0.5, mu_gen=0.1, mu_imp=0.2)


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [2, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 3]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_cosine_similarity_matrix_matches_pairwise():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(4, 8)).astype(np.float32)
    matrix = cosine_similarity_matrix(vectors)
    assert matrix.shape == (4, 4)
    for i in range(4):
        for j in range(4):
            assert matrix[i, j] == pytest.approx(
                cosine_similarity(vectors[i], vectors[j]), abs=1e-5
            )
