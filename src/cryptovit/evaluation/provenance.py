"""Checkpoint provenance and the comparability guard (P6).

This module answers three questions:

1. What model, input specification, cipher and data produced a checkpoint?
   `provenance_from_run_metadata` reads the recorded metadata of an existing run.
2. Is a checkpoint usable for analysis or serving? A sidecar record plus the
   checks in `cryptovit.models.registry` make the answer explicit.
3. May two records appear in one comparison table? `assert_comparable` refuses a
   mix of input specifications, ciphers, datasets or protocols.

A sidecar is written next to nothing: existing `.pt` files are never changed.
The `--experiments-root`/`--output-root` command writes JSON files under a new
directory and records the checkpoint hashes before and after.

No classification, encryption or security claim is made here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from cryptovit.datasets.specs import InputSpec, get_input_spec
from cryptovit.models.registry import (
    MODEL_FAMILIES,
    ProvenanceMismatchError,
    architecture_from_config,
    conditioning_record_for_family,
    family_for_model_name,
    load_checkpoint_with_provenance,
    model_summary,
    validate_conditioning_provenance,
)

__all__ = [
    "ComparabilityError",
    "ProvenanceError",
    "SCHEMA_VERSION",
    "assert_comparable",
    "build_model_provenance",
    "checkpoint_sha256",
    "derive_cipher_scheme",
    "input_spec_for_run",
    "provenance_from_run_metadata",
    "read_provenance",
    "validate_provenance",
    "validate_run_provenance",
    "write_provenance",
    "write_run_provenance",
]

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

# The recorded v1 pipeline in `src/cryptovit/encryption/encrypt.py` and the
# original Phase 1 notes: pixel permutation, then DNA-XOR diffusion, then a
# chained byte XOR. A run that records exactly these stages is v1. Anything else
# stays None until its own evidence names it.
V1_PIPELINE = ("pixel_permutation", "dna_xor_diffusion", "chained_byte_xor")

_MEDMNIST_NAMES = {
    "dermamnist",
    "pathmnist",
    "bloodmnist",
    "pneumoniamnist",
    "octmnist",
    "breastmnist",
    "organamnist",
    "tissuemnist",
    "retinamnist",
}


class ProvenanceError(ValueError):
    """A provenance record is incomplete or inconsistent."""


class ComparabilityError(ProvenanceError):
    """Two records may not be compared in one table."""


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_spec_for_run(
    dataset_name: str,
    image_size: int,
    patch_size: int = 16,
    channels: int = 3,
) -> InputSpec:
    """Name the registered specification of one run.

    The 224 px geometry is shared by three specifications, so the dataset name
    selects one. A recorded ``-encrypted`` suffix names the same input geometry;
    the cipher is recorded separately in the cipher block. An unknown
    combination raises; nothing is substituted.
    """
    name = str(dataset_name).lower().strip()
    for suffix in ("-encrypted", "_encrypted"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    key = (int(image_size), int(patch_size), int(channels))
    if key == (96, 16, 3) and name == "cifar10":
        return get_input_spec("cifar10_96")
    if key == (224, 16, 3):
        if name == "cifar10":
            return get_input_spec("cifar10_224")
        if name in _MEDMNIST_NAMES:
            return get_input_spec("medmnist_224")
        if name == "medmix":
            return get_input_spec("medmix_224")
    raise ProvenanceError(
        f"no registered input spec for dataset {dataset_name!r} at "
        f"{image_size}px/patch {patch_size}/{channels}ch."
    )


def derive_cipher_scheme(metadata: Mapping) -> Tuple[Optional[str], str]:
    """Return ``(scheme, evidence)`` for one run's recorded encryption block."""
    encryption = metadata.get("encryption")
    if not encryption:
        return None, "plaintext run: no encryption block recorded"
    if not isinstance(encryption, Mapping):
        raise ProvenanceError("encryption block is not a mapping.")

    recorded = encryption.get("scheme")
    if recorded:
        return str(recorded), "recorded: encryption.scheme"

    pipeline = tuple(encryption.get("pipeline") or ())
    if encryption.get("system") == "hyperchaotic_4d" and pipeline == V1_PIPELINE:
        return "v1", "derived: recorded pipeline equals the v1 stages"
    return None, f"unrecognised encryption block: {dict(encryption)}"


def _model_block(metadata: Mapping) -> Mapping:
    config = metadata.get("config") or {}
    for candidate in (config.get("model"), metadata.get("model")):
        if candidate:
            return candidate
    raise ProvenanceError("run metadata has no model block.")


def _architecture_from_metadata(metadata: Mapping) -> Dict[str, object]:
    block = dict(_model_block(metadata))
    name = block.get("name")
    family = family_for_model_name(str(name)).name

    arch: Dict[str, object] = {"family": family}
    fields = (
        "image_size",
        "patch_size",
        "in_channels",
        "num_classes",
        "embed_dim",
        "depth",
        "num_heads",
        "mlp_ratio",
        "dropout",
        "attn_dropout",
        "drop_path_rate",
        "pool",
    )
    if MODEL_FAMILIES[family].key_conditioned:
        fields = fields + ("hidden_dim", "key_embed_dim", "key_contract")

    missing = []
    for field in fields:
        if field == "in_channels":
            value = block.get("in_channels", 3)
        elif field == "key_contract":
            if "key_contract" in block:
                value = block.get("key_contract")
            elif family == "cryptovit_legacy":
                value = "optional"
            else:
                value = None
        else:
            value = block.get(field)
        if value is None:
            missing.append(field)
        else:
            arch[field] = value
    if missing:
        raise ProvenanceError(
            f"model block for {name!r} does not record {missing}; "
            "the architecture cannot be rebuilt exactly."
        )
    return arch


def _dataset_name(metadata: Mapping) -> str:
    metrics = metadata.get("test_metrics") or {}
    name = metrics.get("dataset_name")
    if not name:
        config = metadata.get("config") or {}
        name = (config.get("dataset") or {}).get("name")
    if not name:
        raise ProvenanceError("run metadata has no dataset name.")
    return str(name)


def _resolve_path(recorded: str, project_root: Optional[Path]) -> Optional[Path]:
    if not recorded:
        return None
    path = Path(recorded)
    if path.is_absolute():
        return path
    if project_root is None:
        return None
    return project_root / path


def provenance_from_run_metadata(
    metadata: Mapping,
    checkpoint_path: Path,
    project_root: Optional[Path] = None,
    experiment_name: Optional[str] = None,
) -> Dict[str, object]:
    """Build one sidecar record from a run's `run_metadata.json`.

    Every value is read from the metadata or computed from the file. A value that
    cannot be read stays ``None`` with a warning, except geometry, model family
    and checkpoint path, which must be present.
    """
    if not isinstance(metadata, Mapping):
        raise ProvenanceError("run metadata must be a mapping.")
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")

    arch = _architecture_from_metadata(metadata)
    dataset = _dataset_name(metadata)
    spec = input_spec_for_run(
        dataset,
        int(arch["image_size"]),
        int(arch["patch_size"]),
        int(arch["in_channels"]),
    )
    scheme, scheme_evidence = derive_cipher_scheme(metadata)
    if "encrypted" in dataset.lower() and scheme is None:
        raise ProvenanceError(
            f"dataset name {dataset!r} says encrypted but no cipher scheme was recorded."
        )

    recorded_hash = metadata.get("best_checkpoint_sha256")
    actual_hash = checkpoint_sha256(path)
    warnings: List[str] = []

    recorded_best = metadata.get("best_checkpoint")
    if recorded_best:
        recorded_best_path = _resolve_path(str(recorded_best), project_root)
        if recorded_best_path is not None and recorded_best_path.name != path.name:
            warnings.append(
                "metadata best_checkpoint is a different file than this sidecar's checkpoint"
            )
    if recorded_hash and recorded_hash != actual_hash:
        warnings.append(
            f"recorded SHA-256 {str(recorded_hash)[:16]}... differs from the file "
            f"{actual_hash[:16]}..."
        )

    config = metadata.get("config") or {}
    config_encryption = config.get("encryption") or {}
    if config_encryption.get("enabled") is False and "encrypted" in dataset.lower():
        warnings.append(
            "config.encryption.enabled is false but the dataset name says encrypted; "
            "the run-level encryption block is used"
        )

    key_policy = metadata.get("key_policy") or {}
    key_ids = key_policy.get("key_ids") or []
    fingerprints = [entry.get("fingerprint") for entry in key_ids if isinstance(entry, Mapping)]
    metrics = metadata.get("test_metrics") or {}
    total_params = metadata.get("total_parameters")

    record: Dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": {
            "path": str(path),
            "sha256": actual_hash,
            "recorded_sha256": recorded_hash,
            "bytes": path.stat().st_size,
        },
        "model": {
            "name": str(_model_block(metadata).get("name")),
            "family": arch["family"],
            "input_spec": spec.name,
            "params": int(total_params) if total_params is not None else None,
            "image_size": int(arch["image_size"]),
            "patch_size": int(arch["patch_size"]),
            "tokens": int(spec.tokens),
            "num_classes": int(arch["num_classes"]),
            "architecture": arch,
            "key_conditioning": conditioning_record_for_family(arch["family"]),
        },
        "cipher": {
            "scheme": scheme,
            "scheme_evidence": scheme_evidence,
            "system": (metadata.get("encryption") or {}).get("system"),
            "key_policy": key_policy.get("mode"),
            "key_fingerprints": fingerprints,
            "held_out_test_sets": key_policy.get("held_out_test_sets") or [],
        },
        "data": {
            "dataset": dataset,
            "manifest_sha256": metadata.get("data_manifest_sha256"),
            "split_indices_sha256": metadata.get("split_indices_sha256"),
            "split_source": metadata.get("split_source"),
            "samples_per_split": metadata.get("samples_per_split"),
            "limit_per_split": metadata.get("limit_per_split"),
        },
        "run": {
            "experiment": experiment_name or path.parent.parent.name,
            "protocol": key_policy.get("mode") or "plaintext",
            "seed": metadata.get("seed"),
            "epochs_completed": metadata.get("epochs_completed"),
            "best_epoch": metadata.get("best_epoch"),
            "created_utc": metadata.get("created_utc"),
            "smoke": bool(metadata.get("smoke", False)),
            "git_commit": metadata.get("git_commit") or metadata.get("git_head"),
        },
        "metrics": {
            "test_accuracy": metrics.get("accuracy"),
            "test_balanced_accuracy": metrics.get("balanced_accuracy"),
        },
        "warnings": warnings,
        "generated": {
            "by": "cryptovit.evaluation.provenance",
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }
    validate_provenance(record)
    return record


def validate_run_provenance(record: Mapping) -> None:
    """Check the run-level fields: model, cipher, data and run. No checkpoint."""
    if not isinstance(record, Mapping):
        raise ProvenanceError(f"provenance must be a mapping; got {type(record).__name__}")
    for section in ("model", "cipher", "data", "run"):
        if not isinstance(record.get(section), Mapping):
            raise ProvenanceError(f"provenance has no {section} block.")

    model = record["model"]
    for field in ("family", "input_spec", "params", "architecture"):
        if field not in model:
            raise ProvenanceError(f"provenance.model.{field} is required.")
    if model["family"] not in MODEL_FAMILIES:
        raise ProvenanceError(f"unknown model family {model['family']!r}.")
    if model["params"] is None:
        raise ProvenanceError("provenance.model.params is required.")
    get_input_spec(str(model["input_spec"]))

    if "scheme" not in record["cipher"]:
        raise ProvenanceError("provenance.cipher.scheme is required (None for plaintext).")
    if "protocol" not in record["run"]:
        raise ProvenanceError("provenance.run.protocol is required.")
    try:
        validate_conditioning_provenance(record)
    except ProvenanceMismatchError as exc:
        raise ProvenanceError(str(exc)) from exc


def validate_provenance(record: Mapping) -> None:
    """Check a full record: the run-level fields plus the checkpoint file record."""
    validate_run_provenance(record)
    if not isinstance(record.get("checkpoint"), Mapping):
        raise ProvenanceError("provenance has no checkpoint block.")
    if not record["checkpoint"].get("path"):
        raise ProvenanceError("provenance.checkpoint.path is required.")
    if not record["checkpoint"].get("sha256"):
        raise ProvenanceError("provenance.checkpoint.sha256 is required.")


def build_model_provenance(
    model,
    cfg,
    *,
    input_spec: str,
    cipher: Mapping,
    data: Mapping,
    run: Mapping,
    metrics: Optional[Mapping] = None,
) -> Dict[str, object]:
    """Build a run-level provenance record for a new training run."""
    get_input_spec(str(input_spec))
    summary = model_summary(model)
    record = {
        "schema_version": SCHEMA_VERSION,
        "model": {
            "name": str(cfg.model.name),
            "family": summary["family"],
            "input_spec": str(input_spec),
            "params": summary["params"],
            "image_size": summary["image_size"],
            "patch_size": summary["patch_size"],
            "tokens": summary["tokens"],
            "num_classes": summary["num_classes"],
            "architecture": architecture_from_config(cfg),
            "key_conditioning": conditioning_record_for_family(summary["family"]),
        },
        "cipher": dict(cipher),
        "data": dict(data),
        "run": dict(run),
        "metrics": dict(metrics or {}),
    }
    validate_run_provenance(record)
    return record


def write_provenance(record: Mapping, path: Path) -> Path:
    """Write one validated record as JSON. Never touches a `.pt` file."""
    validate_provenance(record)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def read_provenance(path: Path) -> Dict[str, object]:
    """Read and validate one provenance or sidecar file."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"provenance file not found: {target}")
    record = json.loads(target.read_text(encoding="utf-8"))
    validate_provenance(record)
    return record


def write_run_provenance(record: Mapping, run_dir: Path) -> Path:
    """Write the run-level `provenance.json` of a new training run."""
    validate_run_provenance(record)
    target = Path(run_dir) / "provenance.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def _lookup(record: Mapping, dotted: str):
    value = record
    for part in dotted.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ComparabilityError(f"record has no {dotted}.")
        value = value[part]
    return value


def assert_comparable(
    records: Sequence[Mapping],
    keys: Iterable[str] = ("model.input_spec", "cipher.scheme"),
) -> Dict[str, object]:
    """Refuse a comparison across different specs, ciphers or datasets.

    A missing or ``None`` value is refused, because an unknown value cannot be
    shown to be equal. Returns the shared values when all records agree.
    """
    if not records:
        raise ComparabilityError("no records to compare.")
    keys = tuple(keys)
    shared: Dict[str, object] = {}
    for key in keys:
        values = []
        for index, record in enumerate(records):
            value = _lookup(record, key)
            if value is None:
                raise ComparabilityError(
                    f"record {index} has no {key}; an unknown value cannot be compared."
                )
            values.append(value)
        unique = sorted({str(v) for v in values})
        if len(unique) > 1:
            raise ComparabilityError(f"records mix {key}: {unique}. Split the table by {key}.")
        shared[key] = values[0]
    return shared


def _experiments_root_from_args(value: Optional[str]) -> Path:
    if value:
        return Path(value)
    return Path("experiments")


def _iter_run_metadata(experiments_root: Path):
    for meta_path in sorted(experiments_root.glob("*/run_metadata.json")):
        yield meta_path.parent, json.loads(meta_path.read_text(encoding="utf-8"))


def _sidecar_name(checkpoint_path: Path) -> str:
    return checkpoint_path.name + ".provenance.json"


def _generate(experiments_root: Path, output_root: Path) -> List[Path]:
    project_root = experiments_root.parent
    written: List[Path] = []
    for run_dir, metadata in _iter_run_metadata(experiments_root):
        best_name = Path(str(metadata.get("best_checkpoint") or "")).name
        for checkpoint in sorted(run_dir.glob("checkpoints/*.pt")):
            record = provenance_from_run_metadata(
                metadata, checkpoint, project_root=project_root, experiment_name=run_dir.name
            )
            if checkpoint.name != best_name:
                record["metrics"] = {"test_accuracy": None, "test_balanced_accuracy": None}
                record["run"]["checkpoint_role"] = "intermediate"
            else:
                record["run"]["checkpoint_role"] = "best"
            target = output_root / run_dir.name / "checkpoints" / _sidecar_name(checkpoint)
            written.append(write_provenance(record, target))
    return written


def _verify(experiments_root: Path, output_root: Path) -> Tuple[int, int]:
    checked = failed = 0
    for run_dir, _metadata in _iter_run_metadata(experiments_root):
        for checkpoint in sorted(run_dir.glob("checkpoints/*.pt")):
            sidecar = output_root / run_dir.name / "checkpoints" / _sidecar_name(checkpoint)
            record = read_provenance(sidecar)
            checked += 1
            if record["checkpoint"]["sha256"] != checkpoint_sha256(checkpoint):
                failed += 1
                logger.error("hash mismatch: %s", checkpoint)
                continue
            load_checkpoint_with_provenance(checkpoint, record, strict=True)
    return checked, failed


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write or verify checkpoint provenance sidecars without changing any .pt file."
    )
    parser.add_argument("--experiments-root", default=None)
    parser.add_argument("--output-root", default="provenance")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    experiments_root = _experiments_root_from_args(args.experiments_root)
    output_root = Path(args.output_root)
    if not experiments_root.exists():
        parser.error(f"experiments root not found: {experiments_root}")

    if args.verify:
        checked, failed = _verify(experiments_root, output_root)
        print(f"verified {checked} sidecars, {failed} failed")
        return 1 if failed else 0

    written = _generate(experiments_root, output_root)
    print(f"wrote {len(written)} sidecars under {output_root}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
