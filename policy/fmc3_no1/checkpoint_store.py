"""Local availability of the per-task checkpoints and the PaliGemma tokenizer.

Kept free of JAX/openpi imports so tools/fetch_checkpoints.py can use it to prefetch everything before an
evaluation. ``cfg`` is the deploy_policy.yml dict (plus overrides); ``entry`` is ``cfg['task_models'][task]``.

Hugging Face layout (one model repo, pinned by ``hf_revision``; below ``hf_subfolder`` when it is set):
    <task>/<train_config_name>/<model_name>/<checkpoint_id>/params/...        (orbax/OCDBT, loaded as bfloat16)
    <task>/<train_config_name>/<model_name>/<checkpoint_id>/assets/<asset_id>/norm_stats.json
    tokenizer/paligemma_tokenizer.model
The same layout is used below the local cache directory. checkpoints.sha256 lists the sha256 of each of these files
(``sha256sum -c`` format, relative to the cache directory). A checkpoint is only used once all its files match; the
result is remembered in <cache>/.verified/<task>.json and checked again whenever a file changes.
"""

import fnmatch
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent
SHA256_LIST = POLICY_DIR / "checkpoints.sha256"
TOKENIZER_FILE = "paligemma_tokenizer.model"
TOKENIZER_REL = f"tokenizer/{TOKENIZER_FILE}"
TOKENIZER_MD5 = "1420adc9856720a559e8a87284b195e2"  # same file as gs://big_vision/paligemma_tokenizer.model
REPO_TOKENIZER = POLICY_DIR / "tokenizer" / TOKENIZER_FILE  # shipped with the code (Gemma terms: LICENSE_GEMMA.txt)
DOWNLOAD_ATTEMPTS = 5


class DownloadError(RuntimeError):
    """A download failure that retrying cannot fix (repository, revision or file not accessible)."""


def is_auto(value):
    return value is None or (isinstance(value, str) and value.strip().lower() in ("", "auto", "none", "null"))


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hf_source(cfg):
    repo, revision = cfg.get("hf_repo"), cfg.get("hf_revision")
    if is_auto(repo) or is_auto(revision):
        return None, None
    return str(repo), str(revision)


def cache_dir(cfg):
    base = cfg.get("checkpoint_cache_dir")
    if is_auto(base):
        base = os.environ.get("FMC3_NO1_CHECKPOINT_DIR")
    return Path(base).expanduser().resolve() if not is_auto(base) else POLICY_DIR / "checkpoints"


def relpath(task, entry):
    return f"{task}/{entry['train_config_name']}/{entry['model_name']}/{entry['checkpoint_id']}"


def expected_sha256(prefix):
    """{path relative to the cache directory: sha256} for the files below prefix, from checkpoints.sha256."""
    table = {}
    for line in SHA256_LIST.read_text().splitlines():
        if line.strip():
            sha, rel = line.split(maxsplit=1)
            rel = rel.lstrip("*")
            if rel == prefix or rel.startswith(prefix + "/"):
                table[rel] = sha
    if not table:
        raise KeyError(f"{SHA256_LIST.name} has no entries for {prefix}")
    return table


def check_checkpoint(ckpt_dir, entry):
    """None if ckpt_dir looks complete (file count, total size, norm_stats sha256), otherwise the reason."""
    params = Path(ckpt_dir) / "params"
    if not params.is_dir():
        return f"{params} does not exist"
    files = [p for p in params.rglob("*") if p.is_file()]
    if entry.get("params_files") and len(files) != int(entry["params_files"]):
        return f"{params} has {len(files)} files, expected {entry['params_files']}"
    if entry.get("params_bytes"):
        size = sum(p.stat().st_size for p in files)
        if size != int(entry["params_bytes"]):
            return f"{params} has {size} bytes, expected {entry['params_bytes']}"
    stats = sorted((Path(ckpt_dir) / "assets").rglob("norm_stats.json"))
    if len(stats) != 1:
        return f"expected exactly one norm_stats.json below {Path(ckpt_dir) / 'assets'}, found {len(stats)}"
    if entry.get("norm_stats_sha256") and digest(stats[0], "sha256") != entry["norm_stats_sha256"]:
        return f"{stats[0]} does not match norm_stats_sha256 in deploy_policy.yml"
    return None


def verify_sha256(root, task, rel, log=print, force=False):
    """Files below root/rel (relative to root) that are missing or differ from checkpoints.sha256.

    Hashing 12 GB takes a minute or less; a match is remembered in root/.verified/<task>.json together with the size
    and mtime of every file, so later runs only hash again after a file has changed (or with force).
    """
    table = expected_sha256(rel)
    stats = {p: [(root / p).stat().st_size, (root / p).stat().st_mtime_ns] for p in table if (root / p).is_file()}
    record = {"rel": rel, "sha256": table, "stat": stats}
    marker = root / ".verified" / f"{task}.json"
    try:
        if not force and len(stats) == len(table) and json.loads(marker.read_text()) == record:
            return []
    except (OSError, ValueError):
        pass
    log(f"checking the sha256 of {len(table)} files below {root / rel}")
    bad = [p for p, sha in table.items() if p not in stats or digest(root / p, "sha256") != sha]
    if not bad:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            tmp = marker.with_name(f".{marker.name}.{os.getpid()}")
            tmp.write_text(json.dumps(record))
            os.replace(tmp, marker)
        except OSError:  # read-only cache: hash again next time
            pass
    return bad


def _download_state_dir(root, scope):
    """Where huggingface_hub keeps the .metadata and .incomplete files for local_dir downloads below scope."""
    return root / ".cache" / "huggingface" / "download" / scope


def _drop_partial_files(root, scope):
    state = _download_state_dir(root, scope)
    if state.is_dir():
        for p in state.rglob("*.incomplete"):
            p.unlink(missing_ok=True)


def _discard(root, rels, log):
    """Delete downloaded files that failed the sha256 check, so that the next download fetches them again."""
    for rel in rels:
        path = root / rel
        if path.is_symlink() or (path.exists() and not path.resolve().is_relative_to(root.resolve())):
            raise RuntimeError(f"{path} does not match {SHA256_LIST.name} and was not downloaded here; "
                               "replace it or point FMC3_NO1_CHECKPOINT_DIR at another directory")
        path.unlink(missing_ok=True)
        meta = _download_state_dir(root, rel)
        for p in (meta.with_name(meta.name + ".metadata"), meta.with_name(meta.name + ".lock")):
            p.unlink(missing_ok=True)
    log(f"removed {len(rels)} file(s) that did not match {SHA256_LIST.name}, e.g. {rels[0]}")


def _download(cfg, root, scope, patterns, log):
    """Download the files of the pinned revision matching patterns into root, retrying transient errors.

    Transfers use plain HTTPS unless HF_HUB_DISABLE_XET is set explicitly: it also works through an HF_ENDPOINT
    mirror (xet transfers go to Hugging Face's own storage host) and needs no extra chunk cache. Partial files are
    deleted before every attempt: resuming a partial file left by an interrupted xet transfer yields a corrupted file.
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import (GatedRepoError, OfflineModeIsEnabled, RepositoryNotFoundError,
                                        RevisionNotFoundError)

    repo, revision = hf_source(cfg)
    sub = "" if is_auto(cfg.get("hf_subfolder")) else str(cfg["hf_subfolder"]).strip("/")
    if sub:  # the files are below sub/ in the repository and land below sub/ in root first, then move up
        scope, patterns = f"{sub}/{scope}", [f"{sub}/{p}" for p in patterns]
    last = None
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        _drop_partial_files(root, scope)
        try:
            files = [s.rfilename for s in HfApi().model_info(repo, revision=revision, timeout=60).siblings]
            if not any(fnmatch.fnmatch(f, p) for f in files for p in patterns):
                raise DownloadError(f"{repo}@{revision} has no files matching {patterns}")
            snapshot_download(repo_id=repo, revision=revision, local_dir=str(root), allow_patterns=patterns,
                              etag_timeout=60)
            if sub:
                for p in sorted((root / sub).rglob("*")):
                    if p.is_file():
                        dest = root / p.relative_to(root / sub)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(p, dest)
                shutil.rmtree(root / sub, ignore_errors=True)
            return
        except DownloadError:
            raise
        except GatedRepoError as exc:
            raise DownloadError(f"{repo} is gated: its files cannot be downloaded without an approved Hugging Face "
                                f"login (the repository has to be public for anonymous downloads). {exc}") from exc
        except (RepositoryNotFoundError, RevisionNotFoundError) as exc:
            raise DownloadError(f"{repo}@{revision} is not accessible (wrong name or revision, or private): "
                                f"{exc}") from exc
        except OfflineModeIsEnabled as exc:
            raise DownloadError(f"HF_HUB_OFFLINE is set, so the missing files cannot be downloaded: {exc}") from exc
        except Exception as exc:  # connection errors, timeouts, 5xx
            last = exc
            if attempt < DOWNLOAD_ATTEMPTS:
                log(f"download attempt {attempt} failed ({type(exc).__name__}: {exc}); retrying in {30 * attempt} s")
                time.sleep(30 * attempt)
    raise RuntimeError(f"downloading {patterns} from {repo} failed {DOWNLOAD_ATTEMPTS} times; last error: {last!r}")


def _check_free_space(root, task, entry, ckpt_dir):
    have = sum(p.stat().st_size for p in Path(ckpt_dir).rglob("*") if p.is_file()) if Path(ckpt_dir).is_dir() else 0
    need = int(entry.get("params_bytes") or 0) - have
    free = shutil.disk_usage(root).free
    if need > 0 and free < need + 2 * 10**9:
        raise RuntimeError(f"not enough free space for the {task} checkpoint in {root}: about {need / 1e9:.1f} GB "
                           f"more is needed, {free / 1e9:.1f} GB is free. Set FMC3_NO1_CHECKPOINT_DIR to a "
                           "directory on a larger disk.")


def _local_state(root, task, rel, entry, ckpt_dir, log):
    """[] when every file of the checkpoint matches checkpoints.sha256, else the files that do not (None: no directory)."""
    bad = verify_sha256(root, task, rel, log) if ckpt_dir.is_dir() else None
    if bad == [] and check_checkpoint(ckpt_dir, entry) is not None:
        bad = verify_sha256(root, task, rel, log, force=True)  # the record was stale: hash every file again
    return bad


def _describe(bad, ckpt_dir):
    return (f"{len(bad)} file(s) missing or not matching {SHA256_LIST.name}, e.g. {bad[0]}" if bad
            else f"{ckpt_dir} does not exist")


def ensure_checkpoint(cfg, task, entry, log=print, download=True):
    """Return the checkpoint directory for task once every file matches checkpoints.sha256.

    download=False (the evaluation): nothing is fetched, a missing or damaged checkpoint is an error.
    download=True (download_checkpoints.sh): the pinned Hugging Face revision is downloaded as needed.
    """
    root = cache_dir(cfg)
    rel = relpath(task, entry)
    ckpt_dir = root / rel
    if not download:
        bad = _local_state(root, task, rel, entry, ckpt_dir, log)
        if bad == []:
            return _checked_layout(task, ckpt_dir, entry)
        raise FileNotFoundError(f"checkpoint for {task}: {_describe(bad, ckpt_dir)}. The evaluation does not download "
                                f"anything: download the checkpoints first (bash policy/{POLICY_DIR.name}/"
                                "download_checkpoints.sh), or set FMC3_NO1_CHECKPOINT_DIR to the directory holding them")
    from filelock import FileLock

    (root / ".locks").mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".locks" / f"{task}.lock")):  # one download per task, also across processes
        bad = _local_state(root, task, rel, entry, ckpt_dir, log)
        if bad == []:
            return _checked_layout(task, ckpt_dir, entry)
        if hf_source(cfg)[0] is None:
            raise FileNotFoundError(f"checkpoint for {task}: {_describe(bad, ckpt_dir)}; no Hugging Face source is "
                                    "configured (hf_repo / hf_revision in deploy_policy.yml)")
        for _ in range(2):  # a second pass fetches again what failed the sha256 check
            if bad:
                _discard(root, bad, log)
            _check_free_space(root, task, entry, ckpt_dir)
            log(f"downloading {rel}/ from {cfg['hf_repo']}@{str(cfg['hf_revision'])[:12]} to {root} "
                f"(about {int(entry.get('params_bytes') or 0) / 1e9:.1f} GB)")
            _download(cfg, root, rel, [f"{rel}/params/*", f"{rel}/assets/*"], log)
            bad = verify_sha256(root, task, rel, log)
            if not bad:
                log(f"{task}: all files match {SHA256_LIST.name}")
                return _checked_layout(task, ckpt_dir, entry)
        raise RuntimeError(f"checkpoint for {task} is not usable after downloading: {_describe(bad, ckpt_dir)}")


def _checked_layout(task, ckpt_dir, entry):
    problem = check_checkpoint(ckpt_dir, entry)  # e.g. extra files left in params/ by something else
    if problem is not None:
        raise RuntimeError(f"checkpoint for {task}: {problem}; delete {ckpt_dir} and run again")
    return ckpt_dir


def openpi_cache_dir():
    """Same rule as openpi.shared.download.get_cache_dir()."""
    return Path(os.getenv("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser().resolve()


def tokenizer_path():
    return openpi_cache_dir() / "big_vision" / TOKENIZER_FILE


def tokenizer_ok(path=None):
    path = Path(path) if path is not None else tokenizer_path()
    return path.is_file() and digest(path, "md5") == TOKENIZER_MD5


def ensure_tokenizer(cfg, log=print, download=True):
    """Put the PaliGemma tokenizer into openpi's cache; True once it is there.

    openpi would otherwise download it from gs://big_vision. The copy shipped with this policy (tokenizer/) is used,
    else the one that comes with the checkpoints (<checkpoint dir>/tokenizer/, as in the Hugging Face repo).
    download=False (the evaluation): no copy is an error; download=True (download_checkpoints.sh): as a last resort it
    is downloaded from the Hugging Face repo.
    """
    if tokenizer_ok():
        return True
    root = cache_dir(cfg)
    local = next((p for p in (REPO_TOKENIZER, root / TOKENIZER_REL) if tokenizer_ok(p)), None)
    if local is None:
        if not download or hf_source(cfg)[0] is None:
            raise FileNotFoundError(f"PaliGemma tokenizer (md5 {TOKENIZER_MD5}) found in none of {tokenizer_path()}, "
                                    f"{REPO_TOKENIZER}, {root / TOKENIZER_REL}")
        from filelock import FileLock

        (root / ".locks").mkdir(parents=True, exist_ok=True)
        with FileLock(str(root / ".locks" / "tokenizer.lock")):
            if not tokenizer_ok(root / TOKENIZER_REL):
                _download(cfg, root, "tokenizer", [TOKENIZER_REL], log)
        local = root / TOKENIZER_REL
        if not tokenizer_ok(local):
            raise RuntimeError(f"{local} does not have md5 {TOKENIZER_MD5}")
    target = tokenizer_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{TOKENIZER_FILE}.{os.getpid()}")
    shutil.copyfile(local, tmp)
    os.replace(tmp, target)
    log(f"PaliGemma tokenizer cached at {target}")
    return True
