"""The comparability guard refuses tables that mix experiments (P6).

A 96 px and a 224 px result, or a plaintext and a ciphertext result, are
different experiments. The guard makes the refusal explicit instead of leaving
the mistake to a reader of the table.
"""

from __future__ import annotations

import pytest

from cryptovit.evaluation.provenance import ComparabilityError, assert_comparable


def _record(spec="cifar10_96", scheme="v1", dataset="cifar10"):
    return {
        "model": {"input_spec": spec},
        "cipher": {"scheme": scheme},
        "data": {"dataset": dataset},
    }


def test_identical_records_are_comparable():
    shared = assert_comparable([_record(), _record()])
    assert shared == {"model.input_spec": "cifar10_96", "cipher.scheme": "v1"}


def test_mixed_input_specs_are_refused():
    with pytest.raises(ComparabilityError, match="model.input_spec"):
        assert_comparable([_record("cifar10_96"), _record("cifar10_224")])


def test_mixed_ciphers_are_refused():
    with pytest.raises(ComparabilityError, match="cipher.scheme"):
        assert_comparable([_record(scheme="v1"), _record(scheme="block2")])


def test_an_unknown_cipher_cannot_be_compared():
    with pytest.raises(ComparabilityError, match="unknown value"):
        assert_comparable([_record(scheme="v1"), _record(scheme=None)])


def test_a_missing_key_is_refused():
    record = _record()
    record["model"].pop("input_spec")
    with pytest.raises(ComparabilityError, match="model.input_spec"):
        assert_comparable([record])


def test_an_empty_table_is_refused():
    with pytest.raises(ComparabilityError, match="no records"):
        assert_comparable([])


def test_extra_keys_can_be_checked():
    shared = assert_comparable(
        [_record(), _record()],
        keys=("data.dataset", "model.input_spec"),
    )
    assert shared["data.dataset"] == "cifar10"
    with pytest.raises(ComparabilityError, match="data.dataset"):
        assert_comparable(
            [_record(dataset="cifar10"), _record(dataset="dermamnist")],
            keys=("data.dataset",),
        )
