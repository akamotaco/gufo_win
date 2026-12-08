#!/usr/bin/env python3
"""Convert a Morrowmake FITQ DFlash2 drafter checkpoint to a BF16 DFlash2 GGUF.

Quantize the resulting BF16 GGUF with llama.cpp's `llama-quantize`:
  llama-quantize Qwen3.8-Flash-Next-DFlash2-BF16.gguf \
                 Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf Q4_K_M

Requires numpy and Morrowmake's reference reader2 (https://github.com/Morrowmake/fitq).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import types
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

VT_UINT32 = 4
VT_INT32 = 5
VT_FLOAT32 = 6
VT_BOOL = 7
VT_STRING = 8
VT_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30


def f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype("<u2")


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv(key: str, vtype: int, val) -> bytes:
    out = pack_str(key) + struct.pack("<I", vtype)
    if vtype == VT_UINT32:
        out += struct.pack("<I", int(val))
    elif vtype == VT_INT32:
        out += struct.pack("<i", int(val))
    elif vtype == VT_FLOAT32:
        out += struct.pack("<f", float(val))
    elif vtype == VT_BOOL:
        out += struct.pack("<?", bool(val))
    elif vtype == VT_STRING:
        out += pack_str(str(val))
    elif vtype == VT_ARRAY:
        elem_type, items = val
        out += struct.pack("<IQ", elem_type, len(items))
        for it in items:
            if elem_type == VT_UINT32:
                out += struct.pack("<I", int(it))
            elif elem_type == VT_BOOL:
                out += struct.pack("<?", bool(it))
            else:
                raise ValueError(f"unsupported array elem_type {elem_type}")
    else:
        raise ValueError(f"unsupported vtype {vtype}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("draft_dir", type=Path, help="Directory with config.json and *.fitq")
    ap.add_argument("output", type=Path, help="Output BF16 GGUF path")
    ap.add_argument(
        "--reader2-dir",
        type=Path,
        required=True,
        help="Path to Morrowmake/fitq reader2 directory (containing fitq_read.py)",
    )
    args = ap.parse_args()

    sys.modules.setdefault("resource", types.SimpleNamespace())
    sys.path.insert(0, str(args.reader2_dir))
    from fitq_read import FitqFile  # type: ignore

    fitqs = sorted(args.draft_dir.glob("*.fitq"))
    if not fitqs:
        raise SystemExit(f"No .fitq file found in {args.draft_dir}")
    fitq_path = fitqs[0]

    t0 = time.time()
    cfg = json.loads((args.draft_dir / "config.json").read_text(encoding="utf-8"))
    dc = cfg["dflash_config"]
    print(f"Opening {fitq_path.name}...")
    ff = FitqFile(str(fitq_path))

    def get_orig(name: str) -> np.ndarray:
        _, _, orig = ff.decode(name)
        return orig

    tensors: list[tuple[str, list[int], int, bytes]] = []

    def add_bf16(gguf_name: str, fitq_name: str) -> None:
        arr = get_orig(fitq_name)
        tensors.append((gguf_name, list(reversed(arr.shape)), GGML_TYPE_BF16, f32_to_bf16(arr).tobytes()))

    def add_f32(gguf_name: str, fitq_name: str) -> None:
        arr = np.ascontiguousarray(get_orig(fitq_name), dtype="<f4")
        tensors.append((gguf_name, list(reversed(arr.shape)), GGML_TYPE_F32, arr.tobytes()))

    add_bf16("fc.weight", "fc.weight")
    add_f32("enc.output_norm.weight", "hidden_norm.weight")
    add_f32("output_norm.weight", "norm.weight")
    add_bf16("selector_hidden.weight", "candidate_selector.hidden_projection.weight")
    add_bf16("selector_predecessor.weight", "candidate_selector.predecessor_codebook")
    add_bf16("selector_successor.weight", "candidate_selector.successor_codebook")

    for i in range(cfg["num_hidden_layers"]):
        p, b = f"layers.{i}.", f"blk.{i}."
        add_f32(b + "attn_norm.weight", p + "input_layernorm.weight")
        add_f32(b + "ffn_norm.weight", p + "post_attention_layernorm.weight")
        add_f32(b + "attn_q_norm.weight", p + "self_attn.q_norm.weight")
        add_f32(b + "attn_k_norm.weight", p + "self_attn.k_norm.weight")
        for hf, gg in (
            ("q_proj", "attn_q"),
            ("k_proj", "attn_k"),
            ("v_proj", "attn_v"),
            ("o_proj", "attn_output"),
        ):
            add_bf16(b + gg + ".weight", p + "self_attn." + hf + ".weight")
        for hf, gg in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
            add_bf16(b + gg + ".weight", p + "mlp." + hf + ".weight")
        for hf, gg in (("attention_conv", "attn_conv"), ("mlp_conv", "ffn_conv")):
            add_f32(b + gg + "_base", p + hf + ".base_kernel")
            add_bf16(b + gg + "_proj.weight", p + hf + ".kernel_projection.weight")

    arch = "dflash"
    kvs = [
        ("general.architecture", VT_STRING, arch),
        ("general.name", VT_STRING, "Qwen3.8-Flash-Next-DFlash2"),
        ("general.file_type", VT_UINT32, 32),  # MOSTLY_BF16
        ("general.quantization_version", VT_UINT32, 2),
        (f"{arch}.block_count", VT_UINT32, cfg["num_hidden_layers"]),
        (f"{arch}.context_length", VT_UINT32, cfg["max_position_embeddings"]),
        (f"{arch}.embedding_length", VT_UINT32, cfg["hidden_size"]),
        (f"{arch}.feed_forward_length", VT_UINT32, cfg["intermediate_size"]),
        (f"{arch}.attention.head_count", VT_UINT32, cfg["num_attention_heads"]),
        (f"{arch}.attention.head_count_kv", VT_UINT32, cfg["num_key_value_heads"]),
        (f"{arch}.attention.key_length", VT_UINT32, cfg["head_dim"]),
        (f"{arch}.attention.value_length", VT_UINT32, cfg["head_dim"]),
        (f"{arch}.rope.dimension_count", VT_UINT32, cfg["head_dim"]),
        (f"{arch}.rope.freq_base", VT_FLOAT32, cfg["rope_parameters"]["rope_theta"]),
        (f"{arch}.attention.layer_norm_rms_epsilon", VT_FLOAT32, cfg["rms_norm_eps"]),
        (f"{arch}.attention.causal", VT_BOOL, bool(cfg.get("is_causal", False))),
        (f"{arch}.block_size", VT_UINT32, dc["block_size"]),
        (f"{arch}.conv_kernel_size", VT_UINT32, dc["conv_kernel_size"]),
        (f"{arch}.conv_group_size", VT_UINT32, dc["conv_group_size"]),
        (f"{arch}.selector_rank", VT_UINT32, dc["selector_rank"]),
        (f"{arch}.selector_top_k", VT_UINT32, dc["selector_top_k"]),
        (f"{arch}.target_layers", VT_ARRAY, (VT_UINT32, [i + 1 for i in dc["target_layer_ids"]])),
        (f"{arch}.attention.sliding_window", VT_UINT32, cfg["sliding_window"]),
        (
            f"{arch}.attention.sliding_window_pattern",
            VT_ARRAY,
            (VT_BOOL, [lt == "sliding_attention" for lt in cfg["layer_types"]]),
        ),
        ("tokenizer.ggml.mask_token_id", VT_UINT32, dc["mask_token_id"]),
    ]

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for k, vt, v in kvs:
        buf += pack_kv(k, vt, v)

    offset = 0
    for name, ne, gtype, data in tensors:
        buf += pack_str(name)
        buf += struct.pack("<I", len(ne))
        for d in ne:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, offset)
        offset += len(data)
        rem = offset % GGUF_ALIGNMENT
        if rem:
            offset += GGUF_ALIGNMENT - rem

    rem = len(buf) % GGUF_ALIGNMENT
    if rem:
        buf += b"\x00" * (GGUF_ALIGNMENT - rem)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(buf)
        for _, _, _, data in tensors:
            f.write(data)
            rem = len(data) % GGUF_ALIGNMENT
            if rem:
                f.write(b"\x00" * (GGUF_ALIGNMENT - rem))

    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
