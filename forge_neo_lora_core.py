"""Standalone Krea2 LoRA processing core.

Vendored from https://github.com/dbodik-git/forge-neo-krea2-lora-tools/.
"""

import os
import gc
import math
import tempfile
from collections import Counter

import torch
import safetensors
import safetensors.torch

LORA_OUTPUT_SUFFIX = "_stripped"
SVD_OUTPUT_SUFFIX = "_SVD_r{rank}"
LORA_RISK_THRESHOLD_PCT = 10.0
KREA2_LORA_SIGNATURE = "diffusion_model.txtfusion."
# Krea2 checkpoints/LoRAs exist in multiple key-layout variants.  The
# SVD path accepts only these known Krea2 layouts rather than treating any
# arbitrary LoRA containing A/B pairs as Krea2.
KREA2_LAYOUT_PREFIXES = (
    "diffusion_model.blocks.",
    "diffusion_model.txtfusion.",
    "transformer.transformer_blocks.",
    "transformer.text_fusion.",
)
KREA2_LORA_STRIP_PREFIXES_RAW = ("blocks", "first", "last_linear", "last.linear", "tmlp_", "tproj_1")
KREA2_LORA_STRIP_PREFIXES = tuple("diffusion_model." + name for name in KREA2_LORA_STRIP_PREFIXES_RAW)
KREA2_AUX_PREFIXES = tuple("diffusion_model." + name for name in ("first", "last_linear", "last.linear", "tmlp_", "tproj_1"))
KREA2_LORA_PROFILES = {
    "Max (txtfusion only)": KREA2_LORA_STRIP_PREFIXES,
    "Balanced (keep 50% diffusion blocks)": "__sample_blocks_50__",
    "Compact (keep 25% diffusion blocks)": "__sample_blocks_25__",
    "Light (aux only)": KREA2_AUX_PREFIXES,
}


def _noop_logger(_message):
    pass


_A_SUFFIXES = (".lora_A.weight", ".lora_down.weight", ".lora_A.default.weight")
_B_SUFFIXES = (".lora_B.weight", ".lora_up.weight", ".lora_B.default.weight")
_PAIR_SUFFIXES = tuple(zip(_A_SUFFIXES, _B_SUFFIXES))
_ALPHA_SUFFIXES = (".alpha", ".lora_alpha")


def _pair_stem(a_key):
    for suffix in _A_SUFFIXES:
        if a_key.endswith(suffix):
            return a_key[:-len(suffix)]
    raise ValueError(f"Unrecognized LoRA A/down key: {a_key}")


ALPHA_MODES = ("match_rank", "keep_ratio", "preserve_alpha")


def _prepare_output(model_path, output_path, dry_run):
    """Refuse the source path and (unless dry-run) any existing output, before heavy work."""
    if os.path.normcase(os.path.abspath(output_path)) == os.path.normcase(os.path.abspath(model_path)):
        raise ValueError("Output path must not be the source file.")
    if not dry_run and os.path.exists(output_path):
        raise FileExistsError(f"Output already exists; it will not be overwritten:\n{output_path}")


def _save_atomic(tensors, output_path, metadata):
    """Write to a temp file next to the output, check its keys, then move it into place.

    A failed or interrupted save never leaves a partial file at output_path, and an
    output that appeared in the meantime is not overwritten.
    """
    fd, temp = tempfile.mkstemp(prefix=os.path.basename(output_path) + ".", suffix=".tmp",
                                dir=os.path.dirname(output_path) or ".")
    os.close(fd)
    try:
        safetensors.torch.save_file(tensors, temp, metadata=metadata)
        with safetensors.safe_open(temp, framework="pt", device="cpu") as check:
            saved_keys = set(check.keys())
        if saved_keys != set(tensors):
            raise RuntimeError("Serialized keys differ from in-memory keys; output not written.")
        # Publish atomically without replacing an existing destination.
        # On Windows, os.rename() is atomic on the same volume and raises if
        # the destination already exists (also works on ordinary SMB shares).
        # POSIX rename may replace an existing file, so use link/unlink there:
        # link creation is atomic and fails if another process won the race.
        if os.name == "nt":
            os.rename(temp, output_path)
        else:
            try:
                os.link(temp, output_path)
                os.unlink(temp)
            except OSError:
                # Filesystem without hard links (exFAT/FAT32, some network shares).
                if os.path.exists(output_path):
                    raise FileExistsError(f"Output already exists; it will not be overwritten:\n{output_path}")
                os.rename(temp, output_path)
        temp = None
    finally:
        if temp is not None and os.path.exists(temp):
            os.remove(temp)


def _fmt_alpha(value):
    value = float(value)
    return str(int(round(value))) if abs(value - round(value)) < 1e-9 else f"{value:.8g}"


def read_pair_alphas(handle, pairs, metadata, source_rank):
    """Alpha of every A/B pair: {a_key: (alpha_tensor_key_or_None, alpha_value)}.

    A per-module ``.alpha`` / ``.lora_alpha`` tensor wins; otherwise the file-level
    ``ss_network_alpha`` metadata; otherwise alpha = rank (scale 1).
    """
    keys = set(handle.keys())
    result = {}
    for a_key, _b_key in pairs:
        stem = _pair_stem(a_key)
        alpha_key = next((stem + suffix for suffix in _ALPHA_SUFFIXES if stem + suffix in keys), None)
        if alpha_key is None:
            result[a_key] = (None, float(source_rank))
            continue
        tensor = handle.get_tensor(alpha_key)
        if tensor.numel() != 1:
            raise RuntimeError(f"Alpha tensor must be a scalar: {alpha_key}")
        value = float(tensor.float().reshape(-1)[0].item())
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"Invalid alpha value {value} at {alpha_key}.")
        result[a_key] = (alpha_key, value)
    return result


def metadata_alpha_mismatch(pair_alphas, metadata, source_rank):
    """Return the metadata alpha if alpha-less pairs exist and it disagrees with alpha = rank."""
    if not any(k is None for k, _v in pair_alphas.values()):
        return None
    try:
        meta_alpha = float((metadata or {}).get("ss_network_alpha"))
    except (TypeError, ValueError):
        return None
    if math.isfinite(meta_alpha) and abs(meta_alpha - source_rank) > 1e-9:
        return meta_alpha
    return None


def _mb(v):
    return v / (1024 * 1024)


# Byte size per element for the dtype spellings we might see back from
# safetensors' get_slice().get_dtype() -- covers both the safetensors-native
# short names (F32, BF16, ...) and torch-style names (float32, bfloat16, ...)
# in case that differs across safetensors/torch versions.
_DTYPE_BYTE_SIZES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
    "FLOAT64": 8, "FLOAT32": 4, "FLOAT16": 2, "BFLOAT16": 2,
    "INT64": 8, "INT32": 4, "INT16": 2, "INT8": 1, "UINT8": 1,
}


def _slice_dtype_and_itemsize(tensor_slice):
    """Return (dtype_name, bytes_per_element) for a safe_open().get_slice()
    object using only header metadata -- no tensor payload is read from disk.

    This is what makes byte-size / dtype reporting on a multi-GB LoRA fast:
    get_tensor(key) has to read and materialize that tensor's full data,
    while get_slice(key) only reads the (shape, dtype) recorded in the
    safetensors header. Falls back to loading the tensor just this once if a
    safetensors version ever reports a dtype spelling outside the table
    above, so this can never silently mis-size a tensor.
    """
    dtype_name = str(tensor_slice.get_dtype()).replace("torch.", "")
    itemsize = _DTYPE_BYTE_SIZES.get(dtype_name.upper())
    if itemsize is not None:
        return dtype_name, itemsize
    tensor = tensor_slice[:]
    return str(tensor.dtype).replace("torch.", ""), tensor.element_size()


def _slice_nbytes_and_dtype(tensor_slice):
    """Total byte size and dtype name of a get_slice() object, from shape
    metadata alone (see _slice_dtype_and_itemsize)."""
    dtype_name, itemsize = _slice_dtype_and_itemsize(tensor_slice)
    numel = 1
    for dim in tensor_slice.get_shape():
        numel *= int(dim)
    return numel * itemsize, dtype_name


def _sample_block_keep_set(total_blocks, fraction):
    if total_blocks <= 0:
        return set()
    keep_count = max(1, int(round(total_blocks * fraction)))
    if keep_count >= total_blocks:
        return set(range(total_blocks))
    picks = []
    for i in range(keep_count):
        idx = int(round(i * (total_blocks - 1) / max(1, keep_count - 1))) if keep_count > 1 else 0
        if idx not in picks:
            picks.append(idx)
    for idx in range(total_blocks):
        if len(picks) >= keep_count:
            break
        if idx not in picks:
            picks.append(idx)
    return set(sorted(picks[:keep_count]))


def _resolve_krea2_profile(profile, keys):
    name = str(profile or "Max (txtfusion only)")
    aliases = {
        "max": "Max (txtfusion only)",
        "balanced": "Balanced (keep 50% diffusion blocks)",
        "compact": "Compact (keep 25% diffusion blocks)",
        "light": "Light (aux only)",
    }
    name = aliases.get(name.strip().lower(), name)
    block_prefix = "diffusion_model.blocks."
    block_ids = set()
    for key in keys:
        if key.startswith(block_prefix):
            token = key[len(block_prefix):].split('.', 1)[0]
            if token.isdigit():
                block_ids.add(int(token))
    total_blocks = (max(block_ids) + 1) if block_ids else 0

    if name == "Balanced (keep 50% diffusion blocks)":
        keep = _sample_block_keep_set(total_blocks, 0.50)
        def should_strip(key):
            if key.startswith(block_prefix):
                token = key[len(block_prefix):].split('.', 1)[0]
                return token.isdigit() and int(token) not in keep
            return any(key.startswith(p) for p in KREA2_AUX_PREFIXES)
        return name, should_strip, total_blocks, keep

    if name == "Compact (keep 25% diffusion blocks)":
        keep = _sample_block_keep_set(total_blocks, 0.25)
        def should_strip(key):
            if key.startswith(block_prefix):
                token = key[len(block_prefix):].split('.', 1)[0]
                return token.isdigit() and int(token) not in keep
            return any(key.startswith(p) for p in KREA2_AUX_PREFIXES)
        return name, should_strip, total_blocks, keep

    if name == "Light (aux only)":
        def should_strip(key):
            return any(key.startswith(p) for p in KREA2_AUX_PREFIXES)
        return name, should_strip, total_blocks, set()

    def should_strip(key):
        return any(key.startswith(p) for p in KREA2_LORA_STRIP_PREFIXES)
    return "Max (txtfusion only)", should_strip, total_blocks, set()


def inspect_krea2_lora(path, profile="Max (txtfusion only)", log=_noop_logger):
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"LoRA not found: {path}")
    try:
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            metadata = f.metadata() or {}
        profile_name, should_strip, block_count, keep_blocks = _resolve_krea2_profile(profile, keys)
        is_krea2 = any(k.startswith(KREA2_LORA_SIGNATURE) for k in keys)
        total_bytes = strip_bytes = keep_count = strip_count = 0
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                # Only byte-size accounting is needed here, so read shape/
                # dtype from the header (see _slice_nbytes_and_dtype) instead
                # of loading each tensor's actual payload -- on a large LoRA
                # this turns a full-file read into an instant metadata scan.
                nbytes, _ = _slice_nbytes_and_dtype(f.get_slice(key))
                total_bytes += nbytes
                if should_strip(key):
                    strip_count += 1
                    strip_bytes += nbytes
                else:
                    keep_count += 1
        gc.collect()
        return {
            "metadata": metadata, "is_krea2": is_krea2, "profile": profile_name,
            "block_count": block_count, "keep_blocks": keep_blocks,
            "total_count": len(keys), "keep_count": keep_count, "strip_count": strip_count,
            "total_bytes": total_bytes, "strip_bytes": strip_bytes, "keep_bytes": total_bytes - strip_bytes,
        }
    except Exception as exc:
        raise RuntimeError(f"Could not read LoRA '{os.path.basename(path)}': {exc}") from exc


def analyze_krea2_lora(model_path, log=_noop_logger):
    model_path = os.path.abspath(model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"LoRA not found: {model_path}")
    before_bytes = os.path.getsize(model_path)
    group_stats = {}
    key_rows = []
    with safetensors.safe_open(model_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        metadata = f.metadata() or {}
        is_krea2 = any(k.startswith(KREA2_LORA_SIGNATURE) for k in keys)
        total_tensor_bytes = 0
        dtype_counts = Counter()
        for key in keys:
            # This loop used to call f.get_tensor(key) for every tensor in
            # the file just to compute byte sizes -- i.e. a full read of the
            # entire LoRA's data on every "Analyze" click. Shape/dtype from
            # the header is all this needs.
            tensor_bytes, dtype_name = _slice_nbytes_and_dtype(f.get_slice(key))
            total_tensor_bytes += tensor_bytes
            dtype_counts[dtype_name] += 1
            parts = key.split('.')
            group = '.'.join(parts[:3]) if len(parts) >= 3 else ('.'.join(parts[:2]) if len(parts) >= 2 else parts[0])
            stat = group_stats.setdefault(group, {"count": 0, "bytes": 0})
            stat["count"] += 1
            stat["bytes"] += tensor_bytes
            key_rows.append((key, tensor_bytes, dtype_name))
    gc.collect()

    lines = [
        "Krea2 LoRA ANALYSIS", "=" * 72,
        f"File: {os.path.basename(model_path)}",
        f"Size on disk: {_mb(before_bytes):.2f} MB",
        f"Tensors: {len(keys)}",
        f"Tensor bytes: {_mb(total_tensor_bytes):.2f} MB",
        f"Krea2 signature: {'YES' if is_krea2 else 'NO'}",
        "", "Metadata:",
        f"  rank: {metadata.get('ss_network_dim', '?')}",
        f"  alpha: {metadata.get('ss_network_alpha', '?')}",
        "", "Dtype counts:",
    ]
    for dtype, count in sorted(dtype_counts.items()):
        lines.append(f"  {dtype}: {count}")
    lines.extend(["", "Top groups by tensor bytes:"])
    for group, stat in sorted(group_stats.items(), key=lambda x: x[1]["bytes"], reverse=True)[:30]:
        pct = 100.0 * stat["bytes"] / total_tensor_bytes if total_tensor_bytes else 0.0
        lines.append(f"  {group}: {stat['count']} tensors, {_mb(stat['bytes']):.2f} MB ({pct:.2f}%)")
    lines.extend(["", "Largest individual tensors:"])
    for key, tensor_bytes, dtype in sorted(key_rows, key=lambda x: x[1], reverse=True)[:25]:
        lines.append(f"  {_mb(tensor_bytes):.2f} MB  {dtype:<10} {key}")
    if is_krea2:
        lines.extend(["", "Use SVD Resize to reduce LoRA rank while preserving the strongest components."])
    else:
        lines.extend(["", "This file does not contain the expected Krea2 txtfusion signature."])
    status = "\n".join(lines)
    log(status)
    return status


def strip_krea2_lora(model_path, output_suffix=LORA_OUTPUT_SUFFIX, risk_threshold_pct=LORA_RISK_THRESHOLD_PCT,
                     dry_run=False, profile="Max (txtfusion only)", log=_noop_logger):
    model_path = os.path.abspath(model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"LoRA not found: {model_path}")
    suffix = str(output_suffix or LORA_OUTPUT_SUFFIX).strip() or LORA_OUTPUT_SUFFIX
    if not suffix.startswith('_'):
        suffix = '_' + suffix
    before_bytes = os.path.getsize(model_path)
    before_mb = _mb(before_bytes)
    with safetensors.safe_open(model_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
    profile_name, should_strip, block_count, keep_blocks = _resolve_krea2_profile(profile, keys)
    with safetensors.safe_open(model_path, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        total_bytes = strip_bytes = 0
        strip_count = keep_count = 0
        for key in f.keys():
            # Stats-only pre-pass (used for the risk-ratio check and the
            # dry-run report) -- shape/dtype metadata is enough, no need to
            # load every tensor's actual data a second time before the real
            # write loop further down even attempts anything.
            nbytes, _ = _slice_nbytes_and_dtype(f.get_slice(key))
            total_bytes += nbytes
            if should_strip(key):
                strip_count += 1
                strip_bytes += nbytes
            else:
                keep_count += 1
    output_path = os.path.splitext(model_path)[0] + suffix + '.safetensors'
    info = {
        "is_krea2": any(k.startswith(KREA2_LORA_SIGNATURE) for k in keys),
        "total_count": len(keys), "keep_count": keep_count, "strip_count": strip_count,
        "total_bytes": total_bytes, "strip_bytes": strip_bytes, "keep_bytes": total_bytes - strip_bytes,
    }
    if not info["is_krea2"]:
        return (f"Skipped (not Krea2 / no '{KREA2_LORA_SIGNATURE}' tensors found)\n"
                f"Input: {os.path.basename(model_path)}\nOriginal size: {before_mb:.2f} MB\nNo output was created."), None
    _prepare_output(model_path, output_path, dry_run)   # fail before any heavy work
    kept_pct = 100.0 * info["keep_bytes"] / info["total_bytes"] if info["total_bytes"] else 0.0
    risky = kept_pct < float(risk_threshold_pct)
    if profile_name.startswith(('Balanced', 'Compact')):
        log(f"Profile block plan: {block_count} total, {len(keep_blocks)} kept diffusion blocks: {sorted(keep_blocks)}")
    log(f"Krea2 signature found. Tensors: {info['total_count']} total, {info['strip_count']} to strip, {info['keep_count']} to keep")
    log(f"Kept-byte ratio: {kept_pct:.2f}%" + (" [higher fidelity-loss risk]" if risky else ""))
    if dry_run:
        return (f"Dry run OK (no file written)\nInput: {os.path.basename(model_path)}\nOriginal size: {before_mb:.2f} MB\n"
                f"Would remove: {info['strip_count']} tensors\nWould keep: {info['keep_count']} tensors ({kept_pct:.2f}% of tensor bytes)\n"
                f"Risk threshold: {float(risk_threshold_pct):.1f}%" + (" [!] HIGHER FIDELITY-LOSS RISK" if risky else "")), None
    kept_tensors = {}
    try:
        log("Stripping DIT/UNET tensors...")
        total_keys = info["total_count"]
        with safetensors.safe_open(model_path, framework="pt", device="cpu") as f:
            metadata = f.metadata()
            for idx, key in enumerate(f.keys(), start=1):
                tensor = f.get_tensor(key)
                if should_strip(key):
                    del tensor
                    continue
                kept_tensors[key] = tensor
                # Periodic progress line (same "N/M tensors" shape the UI's
                # progress bar already parses for the SVD tool) so large
                # strips don't look stalled for the whole run.
                if idx == 1 or idx == total_keys or idx % 64 == 0:
                    log(f"Strip progress: {idx}/{total_keys} tensors")
        if not kept_tensors:
            raise RuntimeError("Refusing to save an empty LoRA: no tensors remain after stripping.")
        log(f"Saving: {output_path}")
        _save_atomic(kept_tensors, output_path, metadata)
    finally:
        del kept_tensors
        gc.collect()
    after_bytes = os.path.getsize(output_path)
    after_mb = _mb(after_bytes)
    reduction = 100.0 * (1 - after_bytes / before_bytes) if before_bytes else 0.0
    status = (f"Success (Krea2 LoRA stripped)\nProfile: {profile_name}\nInput: {os.path.basename(model_path)}\n"
              f"Original size: {before_mb:.2f} MB\nNew size: {after_mb:.2f} MB ({reduction:.1f}% smaller)\n"
              f"Tensors: removed {info['strip_count']}, kept {info['keep_count']}\nKept-byte ratio: {kept_pct:.2f}%" +
              ("  [!] LOW -- higher risk of fidelity loss; A/B test recommended" if risky else "") +
              f"\nSaved to: {output_path}")
    log(status)
    return status, output_path


def _find_lora_pairs(keys):
    """Find paired PEFT A/B or Kohya down/up factors.

    Both conventions store A/down as (rank, in_features) and B/up as
    (out_features, rank), so the SVD implementation can use one canonical
    matrix orientation without transposing or renaming tensor data.
    """
    key_set = set(keys)
    pairs = []
    for a_suffix, b_suffix in _PAIR_SUFFIXES:
        for key in keys:
            if not key.endswith(a_suffix):
                continue
            b_key = key[:-len(a_suffix)] + b_suffix
            if b_key in key_set:
                pairs.append((key, b_key))
    return pairs


def _krea2_layout_for_pairs(pairs):
    """Return a known Krea2 layout name, or None.

    We deliberately require the A/B pairs to live under known Krea2
    transformer/text-fusion namespaces.  This prevents a generic LoRA with
    ordinary lora_A/lora_B tensors from being accepted merely because it has
    matrix pairs.
    """
    if not pairs:
        return None
    pair_keys = [a for a, _ in pairs]
    has_diffusion = any(
        k.startswith(("diffusion_model.blocks.", "diffusion_model.txtfusion."))
        for k in pair_keys
    )
    has_transformer = any(
        k.startswith(("transformer.transformer_blocks.", "transformer.text_fusion."))
        for k in pair_keys
    )
    # Kohya-style Krea2 exports flatten module paths into underscores.
    has_kohya_unet = any(k.startswith("lora_unet_blocks_") for k in pair_keys)
    has_kohya_txtfusion = any(k.startswith("lora_unet_txtfusion_") for k in pair_keys)

    # A single known namespace is enough; mixed layouts are also accepted.
    families = sum(bool(x) for x in (has_transformer, has_diffusion, has_kohya_unet, has_kohya_txtfusion))
    if families > 1:
        return "krea2/mixed"
    if has_kohya_unet or has_kohya_txtfusion:
        return "krea2/kohya"
    if has_transformer:
        return "krea2/transformer"
    if has_diffusion:
        return "krea2/diffusion_model"
    return None


def _metadata_rank_alpha(metadata, source_rank):
    rank = metadata.get('ss_network_dim')
    alpha = metadata.get('ss_network_alpha')
    try:
        rank = int(rank) if rank is not None else source_rank
    except (TypeError, ValueError):
        rank = source_rank
    if rank != source_rank:
        # Tensor shapes are authoritative for the actual factors.
        rank = source_rank
    return rank, (str(alpha) if alpha is not None else str(source_rank))


def inspect_svd_krea2_lora(model_path):
    model_path = os.path.abspath(model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"LoRA not found: {model_path}")
    with safetensors.safe_open(model_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        metadata = f.metadata() or {}

    pairs = _find_lora_pairs(keys)
    if not pairs:
        raise RuntimeError("No lora_A/lora_B pairs were found.")

    paired_keys = {k for pair in pairs for k in pair}
    factor_suffixes = _A_SUFFIXES + _B_SUFFIXES
    orphans = sorted(k for k in keys
                     if k.endswith(factor_suffixes) and k not in paired_keys)
    if orphans:
        raise RuntimeError(
            f"{len(orphans)} unpaired lora_A/lora_B tensors (for example {orphans[:3]}). "
            "Refusing to resize a file whose A/B factors would end up with different ranks.")

    layout = _krea2_layout_for_pairs(pairs)
    if layout is None:
        raise RuntimeError(
            "LoRA factor pairs were found, but their key layout is not a recognized Krea2 layout. "
            "Expected diffusion_model/transformer namespaces or Kohya lora_unet_blocks_/lora_unet_txtfusion_ keys."
        )

    ranks = []
    dtypes = Counter()
    # This function runs before every SVD-related action (Analyze &
    # recommend rank, SVD dry-run, SVD resize), so it's the single hottest
    # path in the plugin. It only ever needs each pair's SHAPE (for the rank/
    # consistency check) and dtype NAME (informational only, unused
    # elsewhere) -- get_slice() reads both from the safetensors header
    # without loading the tensor payload, unlike get_tensor(). Previously
    # this loaded every A/B pair's full data just to inspect .shape, which
    # is a full read of the entire LoRA's tensor bytes before any real work
    # (or even the rank-recommendation report) could start.
    with safetensors.safe_open(model_path, framework="pt", device="cpu") as f:
        for a_key, b_key in pairs:
            a_slice = f.get_slice(a_key)
            b_slice = f.get_slice(b_key)
            a_shape = tuple(a_slice.get_shape())
            b_shape = tuple(b_slice.get_shape())
            if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != b_shape[1]:
                raise RuntimeError(
                    f"Unsupported LoRA pair shapes: {a_key}: {a_shape}, "
                    f"{b_key}: {b_shape}"
                )
            a_dtype = str(a_slice.get_dtype()).replace("torch.", "").upper()
            b_dtype = str(b_slice.get_dtype()).replace("torch.", "").upper()
            supported_float_dtypes = {
                "F64", "F32", "F16", "BF16",
                "FLOAT64", "FLOAT32", "FLOAT16", "BFLOAT16",
            }
            if a_dtype not in supported_float_dtypes or b_dtype not in supported_float_dtypes:
                raise RuntimeError(
                    f"SVD Resize requires floating-point A/B tensors; got "
                    f"{a_key}: {a_dtype}, {b_key}: {b_dtype}. "
                    "Convert integer/quantized LoRAs to a supported floating dtype first."
                )
            if a_dtype != b_dtype:
                raise RuntimeError(
                    f"SVD Resize requires matching A/B dtypes; got {a_dtype} and {b_dtype} "
                    f"for {a_key} / {b_key}."
                )
            ranks.append(int(a_shape[0]))
            dtypes[a_dtype] += 1

    if len(set(ranks)) != 1:
        raise RuntimeError(f"Mixed LoRA ranks are not supported by this SVD resizer: {sorted(set(ranks))}")

    source_rank = ranks[0]
    meta_rank, meta_alpha = _metadata_rank_alpha(metadata, source_rank)
    # A file can have no metadata (seen in the wild), so report the shape-
    # derived rank and a safe alpha default rather than '?' for processing.
    return {
        "is_krea2": True,
        "keys": keys,
        "metadata": metadata,
        "pairs": pairs,
        "rank": source_rank,
        "dtypes": dict(dtypes),
        "layout": layout,
        "metadata_rank": meta_rank,
        "alpha": meta_alpha,
    }


def svd_resize_krea2_lora(model_path, target_rank, alpha_mode="match_rank", dry_run=False,
                           output_suffix=None, log=_noop_logger, device="auto"):
    """Truncate each Krea2 LoRA A/B pair with an efficient QR+small-SVD decomposition.

    The calculation is performed in float32 and the factors are cast back to the original
    tensor dtype. The LoRA's effective update is ``(alpha / rank) * B @ A``; ``alpha_mode``
    decides how that scale is carried over to the new rank:

    * ``match_rank`` (default): the source scale alpha/rank is folded into the new B factor
      and alpha is set to the new rank (scale 1). Strength is preserved for ANY source alpha.
    * ``keep_ratio``: factors are left unscaled and alpha is multiplied by
      new_rank / source_rank, so alpha/rank (and strength) is unchanged.
    * ``preserve_alpha``: the alpha number is kept as is. Since alpha/rank then changes,
      strength changes by a factor of source_rank / target_rank. Mostly useful for testing.

    Per-module ``.alpha`` / ``.lora_alpha`` tensors are rewritten consistently with the mode.
    """
    model_path = os.path.abspath(model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"LoRA not found: {model_path}")
    info = inspect_svd_krea2_lora(model_path)

    source_rank = info["rank"]
    try:
        target_rank = int(target_rank)
    except Exception as exc:
        raise ValueError("Target rank must be an integer.") from exc
    if target_rank < 1 or target_rank > source_rank:
        raise ValueError(f"Target rank must be between 1 and {source_rank}.")
    if target_rank == source_rank:
        log(f"Target rank equals source rank ({source_rank}); no dimensional reduction will occur.")
    if alpha_mode not in ALPHA_MODES:
        raise ValueError(f"Unknown alpha mode (expected one of {', '.join(ALPHA_MODES)}).")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("Device must be auto, cpu, or cuda.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available in this Python environment.")

    suffix = output_suffix or SVD_OUTPUT_SUFFIX.format(rank=target_rank)
    if not suffix.startswith('_'):
        suffix = '_' + suffix
    output_path = os.path.splitext(model_path)[0] + suffix + '.safetensors'
    _prepare_output(model_path, output_path, dry_run)   # fail before any heavy work

    before_bytes = os.path.getsize(model_path)
    pairs = info["pairs"]
    # Single header pass for the size estimate (get_slice, no payloads) plus the scalar alphas.
    estimated_tensor_bytes = 0
    source_tensor_bytes = 0
    with safetensors.safe_open(model_path, framework="pt", device="cpu") as f:
        for a_key, b_key in pairs:
            a_slice = f.get_slice(a_key)
            b_slice = f.get_slice(b_key)
            a_shape = tuple(a_slice.get_shape())
            b_shape = tuple(b_slice.get_shape())
            _, dtype_bytes = _slice_dtype_and_itemsize(a_slice)
            source_tensor_bytes += (a_shape[0] * a_shape[1] + b_shape[0] * b_shape[1]) * dtype_bytes
            estimated_tensor_bytes += target_rank * (a_shape[1] + b_shape[0]) * dtype_bytes
        pair_alphas = read_pair_alphas(f, pairs, info["metadata"], source_rank)

    ratio = target_rank / source_rank
    scales = {a_key: alpha / source_rank for a_key, (_k, alpha) in pair_alphas.items()}
    lo, hi = min(scales.values()), max(scales.values())
    scale_text = (f"{hi:.6g}" if hi - lo <= 1e-9 * max(1.0, hi) else f"{lo:.6g} .. {hi:.6g}")
    has_alpha_tensors = any(k is not None for k, _v in pair_alphas.values())
    try:
        meta_alpha_src = float(info["alpha"]) if has_alpha_tensors else float(source_rank)
    except (TypeError, ValueError):
        meta_alpha_src = float(source_rank)
    mismatch = metadata_alpha_mismatch(pair_alphas, info["metadata"], source_rank)
    if mismatch is not None:
        log(f"WARNING: some pairs have no alpha tensors, so scale 1 (alpha = rank) is assumed, but metadata says "
            f"ss_network_alpha={mismatch:g}. Most loaders ignore that metadata; the result keeps the assumed scale.")

    fold_scale = alpha_mode == "match_rank"
    if alpha_mode == "match_rank":
        new_meta_alpha = float(target_rank)
        alpha_note = (f"alpha={_fmt_alpha(new_meta_alpha)} (alpha/r = 1.0); source scale alpha/rank = {scale_text} "
                      "is folded into the factors, so the LoRA strength is preserved")
    elif alpha_mode == "keep_ratio":
        new_meta_alpha = meta_alpha_src * ratio
        alpha_note = (f"alpha scaled by {target_rank}/{source_rank} (metadata alpha={_fmt_alpha(new_meta_alpha)}); "
                      f"alpha/rank stays {scale_text}, so the LoRA strength is preserved")
    else:
        new_meta_alpha = meta_alpha_src
        alpha_note = (f"alpha={_fmt_alpha(new_meta_alpha)} kept as is (preserve_alpha); alpha/rank changes, so the "
                      f"effective strength changes by x{source_rank / target_rank:.4g}")
    if has_alpha_tensors:
        alpha_note += "; per-module alpha tensors are rewritten accordingly"

    est_reduction = 100.0 * (1.0 - estimated_tensor_bytes / source_tensor_bytes) if source_tensor_bytes else 0.0
    log(f"Compute device: {device}")
    log(f"Krea2 LoRA: {len(pairs)} A/B pairs, source rank {source_rank} -> target rank {target_rank}")
    log(f"Estimated tensor payload: {_mb(source_tensor_bytes):.2f} MiB -> {_mb(estimated_tensor_bytes):.2f} MiB ({est_reduction:.1f}% smaller; headers add a small amount)")
    log(alpha_note)

    if dry_run:
        return (f"Dry run OK (no file written)\nInput: {os.path.basename(model_path)}\n"
                f"Rank: {source_rank} -> {target_rank}\nPairs: {len(pairs)}\n"
                f"Estimated tensor payload: {_mb(source_tensor_bytes):.2f} MiB -> {_mb(estimated_tensor_bytes):.2f} MiB\n"
                f"Estimated tensor reduction: {est_reduction:.1f}%\n{alpha_note}"), None

    handled_keys = set()
    for a_key, b_key in pairs:
        handled_keys.update((a_key, b_key))
        if pair_alphas[a_key][0] is not None:
            handled_keys.add(pair_alphas[a_key][0])

    out_tensors = {}
    total_energy = 0.0
    kept_energy = 0.0
    processed = 0
    try:
        with safetensors.safe_open(model_path, framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
            for key in f.keys():
                # Everything that is not an A/B pair (or its alpha) is copied untouched.
                if key not in handled_keys:
                    out_tensors[key] = f.get_tensor(key)

            for a_key, b_key in pairs:
                a_orig = f.get_tensor(a_key)
                b_orig = f.get_tensor(b_key)
                original_dtype = a_orig.dtype
                if a_orig.ndim != 2 or b_orig.ndim != 2 or a_orig.shape[0] != b_orig.shape[1]:
                    raise RuntimeError(f"Unsupported pair shapes: {a_key}: {tuple(a_orig.shape)}, {b_key}: {tuple(b_orig.shape)}")
                if not torch.isfinite(a_orig).all().item():
                    raise RuntimeError(f"Non-finite values (NaN/Inf) found in {a_key}; refusing to resize.")
                if not torch.isfinite(b_orig).all().item():
                    raise RuntimeError(f"Non-finite values (NaN/Inf) found in {b_key}; refusing to resize.")
                alpha_key, alpha_value = pair_alphas[a_key]
                scale = scales[a_key]

                # QR+SVD avoids constructing the huge dense delta matrix B@A.
                a = a_orig.to(device=device, dtype=torch.float32)
                b = b_orig.to(device=device, dtype=torch.float32)
                with torch.inference_mode():
                    qb, rb = torch.linalg.qr(b, mode='reduced')
                    qa, ra = torch.linalg.qr(a.transpose(0, 1), mode='reduced')
                    core = rb @ ra.transpose(0, 1)
                    u, s, vh = torch.linalg.svd(core, full_matrices=False)
                    r = min(target_rank, s.numel())
                    u_r = qb @ u[:, :r]
                    b_new = u_r * s[:r]
                    if fold_scale and scale != 1.0:
                        b_new = b_new * scale
                    a_new = vh[:r, :] @ qa.transpose(0, 1)
                    if r < target_rank:
                        # Layer smaller than the target rank: zero-pad so every layer has rank target_rank.
                        b_new = torch.cat([b_new, b_new.new_zeros((b_new.shape[0], target_rank - r))], dim=1)
                        a_new = torch.cat([a_new, a_new.new_zeros((target_rank - r, a_new.shape[1]))], dim=0)

                if not torch.isfinite(a_new).all().item() or not torch.isfinite(b_new).all().item():
                    raise RuntimeError(
                        f"SVD produced NaN/Inf values for {a_key} / {b_key}; refusing to save output."
                    )

                # Energy of the (scaled) delta, so layers with different alpha are weighted correctly.
                s2 = s.square()
                total_energy += float(s2.sum().item()) * scale * scale
                kept_energy += float(s2[:r].sum().item()) * scale * scale

                out_tensors[b_key] = b_new.to(device='cpu', dtype=original_dtype).contiguous()
                out_tensors[a_key] = a_new.to(device='cpu', dtype=original_dtype).contiguous()
                if alpha_key is not None:
                    if alpha_mode == "match_rank":
                        new_alpha = float(target_rank)
                    elif alpha_mode == "keep_ratio":
                        new_alpha = alpha_value * ratio
                    else:
                        new_alpha = alpha_value
                    alpha_src = f.get_tensor(alpha_key)
                    alpha_dtype = alpha_src.dtype if alpha_src.is_floating_point() else torch.float32
                    out_tensors[alpha_key] = torch.full(tuple(alpha_src.shape), new_alpha, dtype=alpha_dtype)
                del a_orig, b_orig, a, b, qb, rb, qa, ra, core, u, s, vh, u_r, b_new, a_new
                processed += 1
                if processed == 1 or processed == len(pairs) or processed % 16 == 0:
                    log(f"SVD progress: {processed}/{len(pairs)} pairs")
                # gc.collect() is deliberately NOT called per-pair (cost scales with heap size);
                # one collection every 32 pairs bounds memory growth.
                if processed % 32 == 0:
                    gc.collect()

            metadata["ss_network_dim"] = str(target_rank)
            metadata["ss_network_alpha"] = _fmt_alpha(new_meta_alpha)
            metadata.setdefault("modelspec.architecture", "krea2/lora")

        if total_energy > 0:
            energy_pct = 100.0 * kept_energy / total_energy
        else:
            energy_pct = 100.0
        log(f"SVD energy retained: {energy_pct:.4f}%")
        log(f"Saving: {output_path}")
        _save_atomic(out_tensors, output_path, metadata)
    finally:
        del out_tensors
        gc.collect()

    after_bytes = os.path.getsize(output_path)
    reduction = 100.0 * (1.0 - after_bytes / before_bytes) if before_bytes else 0.0
    status = (f"Success (Krea2 LoRA SVD resized)\n"
              f"Input: {os.path.basename(model_path)}\n"
              f"Rank: {source_rank} -> {target_rank}\n"
              f"Pairs: {len(pairs)}\n"
              f"Original size: {_mb(before_bytes):.2f} MiB\n"
              f"New size: {_mb(after_bytes):.2f} MiB ({reduction:.1f}% smaller)\n"
              f"SVD energy retained: {energy_pct:.4f}%\n"
              f"{alpha_note}\n"
              f"Saved to: {output_path}")
    log(status)
    return status, output_path
