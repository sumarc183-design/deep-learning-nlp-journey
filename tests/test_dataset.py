def test_phase2_dataset_is_balanced_and_aligned(load_script):
    dataset = load_script("phase2_nlp_classique/src/dataset.py")

    assert len(dataset.PHRASES) == len(dataset.LABELS)
    assert len(dataset.PHRASES_TEST) == len(dataset.LABELS_TEST)
    assert dataset.LABELS.count(1) == dataset.LABELS.count(0)
    assert set(dataset.LABELS) == {0, 1}


def test_camembert_test_dataset_is_larger_balanced_and_unseen(load_script):
    dataset = load_script("phase2_nlp_classique/src/dataset.py")

    assert len(dataset.PHRASES_VALIDATION_CAMEMBERT) == 10
    assert len(dataset.PHRASES_VALIDATION_CAMEMBERT) == len(
        dataset.LABELS_VALIDATION_CAMEMBERT
    )
    assert dataset.LABELS_VALIDATION_CAMEMBERT.count(1) == 5
    assert dataset.LABELS_VALIDATION_CAMEMBERT.count(0) == 5
    assert len(dataset.PHRASES_TEST_CAMEMBERT) == 20
    assert len(dataset.PHRASES_TEST_CAMEMBERT) == len(dataset.LABELS_TEST_CAMEMBERT)
    assert dataset.LABELS_TEST_CAMEMBERT.count(1) == 10
    assert dataset.LABELS_TEST_CAMEMBERT.count(0) == 10
    assert set(dataset.PHRASES).isdisjoint(dataset.PHRASES_VALIDATION_CAMEMBERT)
    assert set(dataset.PHRASES).isdisjoint(dataset.PHRASES_TEST_CAMEMBERT)
    assert set(dataset.PHRASES_VALIDATION_CAMEMBERT).isdisjoint(
        dataset.PHRASES_TEST_CAMEMBERT
    )
