"""Checkpoint catalogue, download, verification, and provenance helpers for Project Mochi."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable, Optional, Tuple, Dict, Any


DEFAULT_HF_REPO = "anicka/mochlings"
DEFAULT_HF_REVISION = "d93f05159c57d62368168e39810e050cde55eff7"
# The distributed default. Promoted to mvp-0.11 only after its atomic Hub
# publication completed and the immutable release commit was recorded.
LATEST_CHECKPOINT_ID = "mvp-0.11"

# Bumped whenever the semantics of cached experiment metrics change (metric
# definitions, gate criteria, evaluation inputs). Cached result files stamped
# with an older version are recomputed instead of silently reused.
METRICS_SEMANTICS_VERSION = "4"

# Upstream ancestor model pinned identities
DEFAULT_ANCESTOR_REPO = "qyxu1994/instanton-childes-heavy"
DEFAULT_ANCESTOR_REVISION = "46b523640cdf264b18f0683d71ca9fd8dd40a064"
DEFAULT_ANCESTOR_HASH = "a46ef8a6c119f733"


@dataclass(frozen=True)
class CheckpointSpec:
    checkpoint_id: str
    hf_repo: str
    hf_commit: str
    filename: str
    expected_sha256: str
    expected_ancestor_repo: str
    expected_ancestor_revision: str
    expected_ancestor_hash: str
    schema_version: str
    action_vocabulary: Tuple[str, ...]
    local_path: str
    description: str


CHECKPOINT_CATALOG: Dict[str, CheckpointSpec] = {
    "dialogue-20261011": CheckpointSpec(
        checkpoint_id="dialogue-20261011",
        hf_repo="anicka/mochlings",
        hf_commit="8487ac245c3893b7a2d7a27410b5559134e629a2",
        filename="childes_dialogue_20261011_bridge.pt",
        expected_sha256="45574dd8746715d7fe7777e902076a70be74cde4c0d0491c90844c1469e13e84",
        expected_ancestor_repo=DEFAULT_ANCESTOR_REPO,
        expected_ancestor_revision=DEFAULT_ANCESTOR_REVISION,
        expected_ancestor_hash=DEFAULT_ANCESTOR_HASH,
        schema_version="experimental-dialogue-20261011",
        action_vocabulary=("look", "approach", "retreat", "eat", "push", "wait"),
        local_path="checkpoints/experimental/childes_dialogue_20261011_bridge.pt",
        description="Experimental grounded dialogue; unfamiliar-conversation and care gates failed; opt-in only",
    ),
    "mvp-0.7b": CheckpointSpec(
        checkpoint_id="mvp-0.7b",
        hf_repo="anicka/mochlings",
        hf_commit="d93f05159c57d62368168e39810e050cde55eff7",
        filename="childes_mvp07b_bridge.pt",
        expected_sha256="e23ea741d66170298dd16b78b823ceb9006311622d83a22d7364156d1d621235",
        expected_ancestor_repo="qyxu1994/instanton-childes-heavy",
        expected_ancestor_revision="46b523640cdf264b18f0683d71ca9fd8dd40a064",
        expected_ancestor_hash="a46ef8a6c119f733",
        schema_version="0.7b",
        action_vocabulary=("look", "approach", "retreat", "eat", "wait"),
        local_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        description="MVP-0.7b working-state + episodic-memory sensorimotor bridge (historical 5-action)",
    ),
    "mvp-0.10": CheckpointSpec(
        checkpoint_id="mvp-0.10",
        hf_repo="anicka/mochlings",
        hf_commit="d93f05159c57d62368168e39810e050cde55eff7",
        filename="childes_mvp010_bridge.pt",
        expected_sha256="768e476750af3b449ab6739a9801883f29f66532535b6f8ccc9c1c7fc59cb922",
        expected_ancestor_repo="qyxu1994/instanton-childes-heavy",
        expected_ancestor_revision="46b523640cdf264b18f0683d71ca9fd8dd40a064",
        expected_ancestor_hash="a46ef8a6c119f733",
        schema_version="1.0",
        action_vocabulary=("look", "approach", "retreat", "eat", "push", "wait"),
        local_path="checkpoints/grounding/childes_mvp010_bridge.pt",
        description="MVP-0.10 caretaker + PUSH + language-conditioned motor bridge (6-action)",
    ),
    "mvp-0.11": CheckpointSpec(
        checkpoint_id="mvp-0.11",
        hf_repo="anicka/mochlings",
        hf_commit="df4a18ac71a883885fd43cb77e7b423c2cd2f164",
        filename="childes_mvp011_bridge.pt",
        expected_sha256="03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb",
        expected_ancestor_repo="qyxu1994/instanton-childes-heavy",
        expected_ancestor_revision="46b523640cdf264b18f0683d71ca9fd8dd40a064",
        expected_ancestor_hash="a46ef8a6c119f733",
        schema_version="1.1",
        action_vocabulary=("look", "approach", "retreat", "eat", "push", "wait"),
        local_path="checkpoints/grounding/childes_mvp011_bridge.pt",
        description="MVP-0.11 environment-dynamics bridge (6-action; event-based novelty, need-modulated reward)",
    ),
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics_provenance_stamp(
    checkpoint_paths: "list[str | Path]" = (),
    **extra: Any,
) -> Dict[str, Any]:
    """Provenance stamp binding a cached metrics file to its inputs.

    A cached result may only be reused when its stamp matches the stamp computed
    from the current checkpoints, metric semantics version, and any dataset
    fingerprints passed as ``extra``.
    """
    stamp: Dict[str, Any] = {
        "metrics_semantics_version": METRICS_SEMANTICS_VERSION,
        "checkpoint_sha256": {
            str(Path(p)): sha256_file(p) for p in checkpoint_paths
        },
    }
    stamp.update(extra)
    return stamp


def suite_content_digest(samples: Any) -> str:
    """Digest of the actual evaluation samples, not just their count.

    Serializes each sample (via ``to_dict`` when available) in canonical
    JSON order, so equal-size splits with different observations, memories,
    dialogue, or labels produce different digests.
    """
    digest = hashlib.sha256()
    for s in samples:
        payload = s.to_dict() if hasattr(s, "to_dict") else s
        digest.update(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))
    return digest.hexdigest()


def model_effective_digest(model: Any, extra: Optional[Dict[str, Any]] = None) -> str:
    """Digest of the live evaluated model's effective state.

    Binds cached results to the object that actually produced them (its
    weights AND evaluation-relevant configuration), independent of any
    neighboring checkpoint file.
    """
    digest = hashlib.sha256()
    state = model.state_dict()
    for key in sorted(state.keys()):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    if extra:
        digest.update(json.dumps(extra, sort_keys=True, default=str).encode("utf-8"))
    return digest.hexdigest()


def model_config_fingerprint(model: Any) -> Dict[str, Any]:
    """Evaluation-relevant runtime configuration of a controller.

    Binds memory settings, action validity/exploration, and prefix/ancestor
    configuration alongside the live tensor state.
    """
    config: Dict[str, Any] = {}
    for attr in (
        "memory_enabled", "memory_min_similarity", "max_retrieved_memories",
        "device",
    ):
        value = getattr(model, attr, None)
        if value is not None and not hasattr(value, "state_dict"):
            config[attr] = str(value)
    context = getattr(model, "context", None)
    if context is not None:
        config["context_max_tokens"] = context.max_tokens
    ancestor_config = getattr(getattr(model, "model", None), "config", None)
    if ancestor_config is not None:
        config["ancestor_config"] = ancestor_config.to_dict()
        # Transformers excludes the selected attention backend from to_dict.
        config["ancestor_attention_backend"] = getattr(ancestor_config, "_attn_implementation", None)
    supported = getattr(model, "supported_verbs", None)
    if supported is not None:
        config["supported_verbs"] = [str(v) for v in supported]

    selector = getattr(model, "action_selector", None)
    if selector is not None:
        selector_config = {}
        for attr in (
            "contact_threshold", "reach_distance", "p_base",
            "w_curiosity", "w_hunger", "w_harmful", "p_max",
        ):
            value = getattr(selector, attr, None)
            if value is not None:
                selector_config[attr] = value
        if selector_config:
            config["action_selector"] = selector_config

    encoder = getattr(model, "encoder", None)
    if encoder is not None:
        for attr in ("max_entities", "max_distance"):
            value = getattr(encoder, attr, None)
            if value is not None:
                config[f"encoder_{attr}"] = value

    return config


def load_stamped_result(path: str | Path, expected_stamp: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Load a cached JSON result only if its provenance stamp matches exactly."""
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("provenance") != expected_stamp:
        return None
    return data


def save_stamped_result(path: str | Path, result: Dict[str, Any], stamp: Dict[str, Any]) -> None:
    """Persist a metrics result together with its provenance stamp."""
    payload = dict(result)
    payload["provenance"] = stamp
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def checkpoint_identity(path: str | Path, *, content: Optional[bytes] = None) -> Dict[str, str]:
    """Identify bytes, independent of their local filename."""
    digest = hashlib.sha256(content).hexdigest() if content is not None else sha256_file(path)
    for named in CHECKPOINT_CATALOG.values():
        if Path(path).name == named.filename and digest != named.expected_sha256:
            raise ValueError(f"Canonical checkpoint {path} does not match expected SHA-256 for {named.checkpoint_id}")
    spec = next((s for s in CHECKPOINT_CATALOG.values() if s.expected_sha256 == digest), None)
    return {"checkpoint_id": spec.checkpoint_id if spec else "explicit", "sha256": digest}


def _default_download(*, repo_id: str, filename: str, revision: str) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as err:
        raise RuntimeError(
            "huggingface_hub is required to fetch missing Mochi checkpoints. "
            "Install the project dependencies with 'pip install -e .'."
        ) from err

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        repo_type="model",
    )


def resolve_checkpoint(
    *,
    explicit_path: str | Path | None = None,
    checkpoint_id: str = LATEST_CHECKPOINT_ID,
    repo_id: Optional[str] = None,
    revision: Optional[str] = None,
    repo_root: str | Path | None = None,
    allow_download: bool = True,
    download_fn: Optional[Callable[..., str]] = None,
) -> Path:
    """Resolve a bridge checkpoint with strict cryptographic verification.

    Explicit paths are strict: if the caller names a path and it does not exist,
    resolution fails rather than substituting another checkpoint.

    Named catalogue checkpoints represent canonical immutable artifacts:
    1. If present locally, the SHA-256 digest is checked against the trusted
       catalogue digest. Mismatches are rejected as corrupted/substituted.
    2. If missing or corrupted, and downloads are allowed, the exact artifact is
       fetched into a temporary file, verified against expected SHA-256, and
       installed via atomic replacement.
    3. The provenance sidecar records the immutable revision and verified hash.
    """
    root = Path(repo_root) if repo_root is not None else Path.cwd()

    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            raise FileNotFoundError(
                f"Explicit checkpoint path does not exist: {path}. "
                "No fallback checkpoint will be substituted."
            )
        if any(path.name == spec.filename for spec in CHECKPOINT_CATALOG.values()):
            checkpoint_identity(path)
        return path

    if checkpoint_id not in CHECKPOINT_CATALOG:
        known = ", ".join(sorted(CHECKPOINT_CATALOG))
        raise ValueError(f"Unknown checkpoint id '{checkpoint_id}'. Known ids: {known}")

    spec = CHECKPOINT_CATALOG[checkpoint_id]
    local_path = root / spec.local_path

    # Target repository and revision default to the pinned immutable values
    target_repo = repo_id or spec.hf_repo
    target_revision = revision or spec.hf_commit

    # Check existing local file integrity
    if local_path.exists():
        observed_sha = sha256_file(local_path)
        if observed_sha == spec.expected_sha256:
            # Verified local match
            return local_path
        # Corrupted or substituted local file
        if not allow_download:
            raise ValueError(
                f"Local checkpoint at '{local_path}' does not match expected SHA-256 for '{checkpoint_id}'. "
                f"Expected {spec.expected_sha256}, got {observed_sha}. "
                "Offline mode forbids redownloading the canonical artifact."
            )

    # File is missing or corrupted and redownload is permitted
    if not allow_download:
        raise FileNotFoundError(
            f"Required checkpoint '{checkpoint_id}' is missing at {local_path}. "
            "Offline mode forbids downloading it."
        )

    downloader = download_fn or _default_download

    # Download to temporary location in target parent directory to guarantee atomic same-filesystem replacement
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=local_path.parent, delete=False, suffix=".tmp") as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        try:
            cached_path = Path(
                downloader(
                    repo_id=target_repo,
                    filename=spec.filename,
                    revision=target_revision,
                )
            )
        except Exception as err:
            raise FileNotFoundError(
                f"Required checkpoint '{checkpoint_id}' is missing or corrupted locally and could not "
                f"be fetched from Hugging Face repo '{target_repo}' at revision '{target_revision}' "
                f"(expected file '{spec.filename}'). No older bridge will be used."
            ) from err

        shutil.copy2(cached_path, tmp_path)
        downloaded_sha = sha256_file(tmp_path)

        if downloaded_sha != spec.expected_sha256:
            raise ValueError(
                f"Downloaded artifact for '{checkpoint_id}' failed SHA-256 verification. "
                f"Expected {spec.expected_sha256}, got {downloaded_sha}. Refusing to install."
            )

        # Atomic replacement into canonical local path
        local_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp_path, local_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    # Write verified provenance sidecar
    provenance = {
        "checkpoint_id": checkpoint_id,
        "description": spec.description,
        "repo_id": target_repo,
        "requested_revision": target_revision,
        # hf_hub_download returns .../snapshots/<immutable commit>/<filename>.
        # Custom downloaders may not provide that information: do not invent it.
        "resolved_commit": (
            Path(cached_path).parent.name if Path(cached_path).parent.parent.name == "snapshots"
            else target_revision if len(target_revision) == 40 and all(c in "0123456789abcdef" for c in target_revision)
            else None
        ),
        "filename": spec.filename,
        "local_path": str(local_path),
        "expected_sha256": spec.expected_sha256,
        "observed_sha256": downloaded_sha,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "ancestor_repo": spec.expected_ancestor_repo,
        "ancestor_revision": spec.expected_ancestor_revision,
        "ancestor_hash": spec.expected_ancestor_hash,
        "schema_version": spec.schema_version,
        "action_vocabulary": list(spec.action_vocabulary),
    }
    provenance_path = local_path.with_suffix(local_path.suffix + ".provenance.json")
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return local_path
