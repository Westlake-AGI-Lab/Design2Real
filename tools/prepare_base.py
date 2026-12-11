"""CPU-only selection of official Diffusers Ref2VA assets into a new directory.

No torch, tensor loading, network access, copying of weights, or modification of
source files. ``transformer_ref`` is mandatory: ``transformer`` is never used as
a fallback. A recorded revision is provenance supplied by the caller, not a
claim that this offline script authenticated the download.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

SCHEMA = "h3-official-ref2va-selection.v1"
SHARED = ("vae", "audio_vae", "text_encoder", "tokenizer", "processor", "scheduler", "audio_scheduler")
INDEX = "diffusion_pytorch_model.safetensors.index.json"


def _file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Required nonempty file is missing: {path}")
    return path


def _json(path):
    value = json.loads(_file(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _indexed_weights(directory, index_name):
    index = _json(directory / index_name)
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Missing nonempty weight_map: {directory / index_name}")
    shards = set()
    for key, filename in mapping.items():
        if not isinstance(key, str) or not key or not isinstance(filename, str) or not filename:
            raise ValueError("Each weight_map entry needs nonempty string tensor and shard names")
        relative = PurePosixPath(filename)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in filename
                or str(relative) != filename or relative.suffix != ".safetensors"):
            raise ValueError(f"Unsafe or noncanonical shard name: {filename!r}")
        # HF snapshots legitimately symlink files into a shared blob store.
        # Validate index names rather than forbidding those storage symlinks.
        _file(directory / filename)
        shards.add(filename)
    return sorted(shards)


def _shared_assets(source):
    for name in SHARED:
        directory = source / name
        if not directory.is_dir():
            raise ValueError(f"Missing shared component directory: {directory}")
        if name in {"vae", "audio_vae", "text_encoder"}:
            _json(directory / "config.json")
            index = "model.safetensors.index.json" if name == "text_encoder" else INDEX
            single = "model.safetensors" if name == "text_encoder" else "diffusion_pytorch_model.safetensors"
            if (directory / index).exists():
                _indexed_weights(directory, index)
            else:
                _file(directory / single)
        elif name in {"scheduler", "audio_scheduler"}:
            _json(directory / "scheduler_config.json")
        else:
            _json(directory / "tokenizer_config.json")
            _json(directory / "tokenizer.json")
            if name == "processor":
                _json(directory / "preprocessor_config.json")


def prepare_base(source, out, *, revision=None, source_repo="MiniMaxAI/MiniMax-H3"):
    """Validate official mixed assets and exclusively create a symlink view.

    Returns the saved provenance receipt. All weight shards are checked for
    existence/size, not decoded or fully hashed here. Distributed training later
    hashes every frozen-transformer shard before loading. This selection does
    not prove equivalence to an independently converted historical checkpoint.
    """
    source = Path(source).expanduser().resolve(strict=True)
    out = Path(out).expanduser().absolute()
    # lexists also catches a dangling symlink; never follow/replace an old out.
    if os.path.lexists(out):
        raise FileExistsError(f"Output already exists; refusing to overwrite: {out}")
    out = out.resolve(strict=False)
    if source == out or source in out.parents:
        raise ValueError("Output must be outside the source tree; source stays read-only")
    if not source.is_dir():
        raise ValueError("Source must be the official mixed Diffusers repository root")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ValueError("revision must be a nonempty string when provided")
    if not isinstance(source_repo, str) or not source_repo.strip():
        raise ValueError("source_repo must be nonempty")
    transformer = source / "transformer_ref"
    if not transformer.is_dir():
        raise ValueError("Missing transformer_ref/: do not pass FL2VA, transformer/, or legacy raw Ref2VA weights")
    if (source / "transformer").exists() and transformer.samefile(source / "transformer"):
        raise ValueError("transformer_ref aliases transformer (FL2VA); refusing ambiguous branch selection")
    marker = source / "local-conversion.json"
    if marker.exists() and _json(marker).get("transformer_variant") not in {None, "Ref2VA"}:
        raise ValueError("Source conversion marker identifies a non-Ref2VA model")
    config = _json(transformer / "config.json")
    if config.get("_class_name") != "MiniMaxH3Transformer3DModel":
        raise ValueError("transformer_ref is not the expected Diffusers MiniMaxH3 transformer")
    shards = _indexed_weights(transformer, INDEX)
    _shared_assets(source)
    links = {"transformer": transformer, **{name: source / name for name in SHARED}}
    if (source / "LICENSE").is_file():
        _file(source / "LICENSE")
        links["LICENSE"] = source / "LICENSE"
    receipt = dict(
        schema=SCHEMA, transformer_variant="Ref2VA", operation="select_official_diffusers_symlinks",
        source=str(source), destination=str(out), source_repo=source_repo,
        source_revision=revision, revision_provenance="caller_supplied_not_authenticated_offline",
        source_paths={name: str(path.resolve()) for name, path in links.items()},
        source_config_sha256=_sha256(transformer / "config.json"),
        source_index_sha256=_sha256(transformer / INDEX),
        source_shards=shards, source_shard_count=len(shards),
        source_shard_bytes=sum((transformer / name).stat().st_size for name in shards),
        weights_copied=False, tensor_data_loaded=False, full_weight_hash_verified=False,
        historical_converted_base_equivalence="not_verified",
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    # Exclusive mkdir prevents replacing an output created after validation.
    # On a later failure remove only paths created by this invocation.
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    created = []
    try:
        for name, path in links.items():
            link = out / name
            link.symlink_to(path, target_is_directory=path.is_dir())
            created.append(link)
        receipt_path = out / "local-conversion.json"
        with receipt_path.open("x", encoding="utf-8") as handle:
            created.append(receipt_path)
            json.dump(receipt, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        try:
            out.rmdir()
        except OSError:
            pass  # Do not delete unrelated content created by another process.
        raise
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Downloaded official mixed Diffusers root")
    parser.add_argument("--out", required=True, type=Path, help="New dedicated Ref2VA directory; must not exist")
    parser.add_argument("--revision", help="Exact HF commit SHA used for the download (recommended)")
    parser.add_argument("--source-repo", default="MiniMaxAI/MiniMax-H3")
    args = parser.parse_args()
    receipt = prepare_base(args.source, args.out, revision=args.revision, source_repo=args.source_repo)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
