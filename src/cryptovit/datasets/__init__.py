"""cryptovit.datasets
==================
Dataset management for CryptoViT.

Public API
----------
``get_dataloaders``            - Build train/val/test DataLoaders.
``build_train_transform``      - Training augmentation pipeline.
``build_eval_transform``       - Deterministic evaluation transform.
``compute_dataset_stats``      - Empirical per-channel mean/std.
``get_class_names``            - Ordered class label list.
``EncryptedCIFARDataset``      - Encrypted CIFAR dataset wrapper.
``generate_encrypted_dataset`` - Pre-generate encrypted dataset to disk.
``PrecomputedEncryptedCIFAR``  - Manifest-backed ciphertext dataset (P4).
``InputSpec``                  - Geometry and normalisation of one experiment (P5).
``get_input_spec``             - Resolve a registered input specification.
``spec_for_geometry``          - The single specification for a geometry.

The export list is the union of the ananjan list and the demo list, plus the P5
input specifications.
"""

from cryptovit.datasets.cifar_dataset import (
    build_eval_transform,
    build_train_transform,
    compute_dataset_stats,
    get_class_names,
    get_dataloaders,
    get_split_indices,
)
from cryptovit.datasets.encrypted_dataset import (
    EncryptedCIFARDataset,
    build_encrypted_loaders,
    build_encrypted_transform,
    generate_encrypted_dataset,
)
from cryptovit.datasets.precomputed_encrypted import (
    PrecomputedEncryptedCIFAR,
    key_embedding_ring,
    load_manifest,
    sha256_indices,
)
from cryptovit.datasets.specs import (
    AmbiguousInputSpecError,
    GeometryMismatchError,
    InputSpec,
    InputSpecError,
    UnknownInputSpecError,
    get_input_spec,
    input_spec_names,
    register_input_spec,
    spec_for_geometry,
    spec_from_config,
    specs_for_geometry,
)

__all__ = [
    "get_dataloaders",
    "get_split_indices",
    "build_encrypted_loaders",
    "build_encrypted_transform",
    "build_train_transform",
    "build_eval_transform",
    "compute_dataset_stats",
    "get_class_names",
    "EncryptedCIFARDataset",
    "generate_encrypted_dataset",
    "PrecomputedEncryptedCIFAR",
    "key_embedding_ring",
    "load_manifest",
    "sha256_indices",
    "InputSpec",
    "InputSpecError",
    "UnknownInputSpecError",
    "GeometryMismatchError",
    "AmbiguousInputSpecError",
    "register_input_spec",
    "input_spec_names",
    "get_input_spec",
    "specs_for_geometry",
    "spec_for_geometry",
    "spec_from_config",
]
