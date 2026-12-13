"""Package the evaluated legacy weights, or verify and restore them without ML dependencies."""

import argparse
import hashlib
import json
import platform
import re
import shutil
from contextlib import ExitStack, nullcontext
from importlib.metadata import distribution, version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
ARCHIVE = ROOT / "docs/checkpoints.zip"
ENCODER = "style_encoder_subset.pt"
ADAPTER = {"config.json", "style.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"}
BASE = "stanford-crfm/music-small-800k"
ANTICIPATION = "https://github.com/jthickstun/anticipation.git"
PACKAGES = ("torch", "transformers", "peft", "accelerate", "safetensors", "huggingface_hub", "anticipation",
            "numpy", "scikit-learn", "pretty_midi", "mido", "protobuf")


def _evidence():
    audit = json.loads((RESULTS / "revalidation.json").read_text())
    transfer = json.loads((RESULTS / "transfer.json").read_text())
    if audit["encoder_epoch"] != 8 or "step_400" not in audit:
        raise ValueError("Expected the epoch-8, step-400 revalidation")
    records = [row for row in transfer["rows"] if row["system"] in ("ours", "ours_no_style")]
    if not any(row["system"] == "ours" for row in records):
        raise ValueError("No conditioned generation records")
    model = records[0]["generation"]["model"]
    if (set(model) != ADAPTER or model["style.pt"] != audit["adapter_sha256"]
            or model["adapter/adapter_model.safetensors"] != audit["lora_sha256"]):
        raise ValueError("Generation and revalidation adapter records disagree")
    for row in records:
        generation = row["generation"]
        encoder = audit["encoder_sha256"] if row["system"] == "ours" else None
        if generation["model"] != model or generation["encoder_sha256"] != encoder:
            raise ValueError(f"Inconsistent checkpoint for {row['pair']}: {row['system']}")
    hashes = {ENCODER: audit["encoder_sha256"], **{f"amt-style/{name}": sha for name, sha in model.items()}}
    return {"sha256": hashes, "encoder_epoch": audit["encoder_epoch"], "adapter_step": 400,
            "adapter_step_source": "docs/results/revalidation.json#step_400", "base_model": BASE}


def _environment():
    from huggingface_hub import try_to_load_from_cache

    source = json.loads(distribution("anticipation").read_text("direct_url.json") or "{}")
    commit = source.get("vcs_info", {}).get("commit_id", "")
    if source.get("url") != ANTICIPATION or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Install anticipation from the Git source in requirements.txt before packaging")
    cached = try_to_load_from_cache(BASE, "config.json")
    if not isinstance(cached, str) or not re.fullmatch("[0-9a-f]{40}", Path(cached).parent.name):
        raise ValueError(f"No cached revision of {BASE} found")
    return {"python": platform.python_version(), "packages": {name: version(name) for name in PACKAGES},
            "anticipation": {"url": ANTICIPATION, "commit": commit}, "cached_base_revision": Path(cached).parent.name}


def _checked_copy(source, target, name, expected):
    digest = hashlib.sha256()
    while chunk := source.read(256 * 1024):
        digest.update(chunk)
        if target is not None:
            target.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")


def _build(path, evidence):
    manifest = {**evidence, "packaging_environment": _environment()}
    with ZipFile(path, "w") as archive:
        for name, expected in sorted(evidence["sha256"].items()):
            with (ROOT / "checkpoints" / name).open("rb") as source, archive.open(ZipInfo(name), "w") as target:
                _checked_copy(source, target, name, expected)
        archive.writestr(ZipInfo("manifest.json"), json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _verify(path, evidence, destination=None):
    hashes = evidence["sha256"]
    with ZipFile(path) as archive, ExitStack() as cleanup:
        if sorted(archive.namelist()) != sorted([*hashes, "manifest.json"]):
            raise ValueError("Unexpected, missing or duplicate ZIP members")
        raw = archive.read("manifest.json")
        manifest = json.loads(raw)
        if any(manifest.get(key) != value for key, value in evidence.items()):
            raise ValueError("Checkpoint manifest differs from archived results")
        if destination is not None:
            destination.mkdir()
            cleanup.callback(shutil.rmtree, destination)
            (destination / "manifest.json").write_bytes(raw)
        for name, expected in hashes.items():
            with archive.open(name) as source:
                output = nullcontext()
                if destination is not None:
                    (destination / name).parent.mkdir(parents=True, exist_ok=True)
                    output = (destination / name).open("xb")
                with output as target:
                    _checked_copy(source, target, name, expected)
        cleanup.pop_all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true", help="verify docs/checkpoints.zip against the published results")
    action.add_argument("--extract", type=Path, metavar="DIR", help="verify and extract into a new directory")
    args = parser.parse_args()
    evidence = _evidence()
    if args.verify or args.extract is not None:
        if args.extract is not None and args.extract.exists():
            parser.error(f"{args.extract} already exists; choose a new directory")
        _verify(ARCHIVE, evidence, args.extract)
    else:
        with TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp) / ARCHIVE.name
            _build(path, evidence)
            path.replace(ARCHIVE)
    print(f"Verified {len(evidence['sha256'])} checkpoint files: encoder epoch 8, adapter step 400")


if __name__ == "__main__":
    main()
