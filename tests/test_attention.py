import numpy as np


def test_softmax_is_stable_and_rows_sum_to_one(load_script):
    attention = load_script("phase3_transformers/src/01_attention_from_scratch.py")
    values = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -999.0, -998.0]])

    probabilities = attention.softmax(values, axis=1)

    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(2))


def test_attention_head_preserves_sequence_and_normalizes_weights(load_script):
    multi_head = load_script(
        "phase3_transformers/exercices/01_multi_head_attention_numpy.py"
    )

    output, weights = multi_head.attention_tete(multi_head.X, head_index=0)

    assert output.shape == (multi_head.seq_len, multi_head.head_dim)
    assert weights.shape == (multi_head.seq_len, multi_head.seq_len)
    np.testing.assert_allclose(weights.sum(axis=1), np.ones(multi_head.seq_len))
