#!/usr/bin/env python3
"""Write the synthetic Wave D GGUF v3 fixture using only the standard library."""
import argparse
import hashlib
import math
from pathlib import Path
import struct

ALIGN = 32
E = 64
F = 96
LATENT = 32
EXPERTS = 4
HEADS = 2
HEAD_WIDTH = 64
INDEX_HEADS = 2
INDEX_WIDTH = 128
TOP_K = 2
STATE = 128
VALUE = 64
UPDATES = 3
STREAMS = 3
CONV = 4


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def string(value):
    data = value.encode("utf-8")
    return pack("Q", len(data)) + data


def scalar(kind, value):
    if kind == 8:
        return string(value)
    return pack({4: "I", 5: "i", 6: "f", 7: "?"}[kind], value)


def metadata(key, kind, value):
    if kind == 9:
        item_kind, items = value
        payload = pack("IQ", item_kind, len(items))
        payload += b"".join(scalar(item_kind, item) for item in items)
    else:
        payload = scalar(kind, value)
    return string(key) + pack("I", kind) + payload


def vocabulary():
    # GPT-2 byte alphabet, independently constructed; no downloaded tokenizer.
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = [byte for byte in range(256) if byte not in direct]
    by_byte = dict(zip(direct + extra, direct + list(range(256, 256 + len(extra)))))
    return ["<unk>", "<s>", "</s>"] + [chr(by_byte[b]) for b in range(256)] + ["ab"]


def build(groups=1):
    tokens = vocabulary()
    fields = [
        ("general.architecture", 8, "nemochonk"),
        ("general.type", 8, "model"),
        ("general.name", 8, "Wave D synthetic NemoChonk"),
        ("general.file_type", 4, 0),
        ("general.alignment", 4, ALIGN),
    ]
    architecture = [
        ("block_count", 4, 4),
        ("context_length", 4, 256),
        ("embedding_length", 4, E),
        ("feed_forward_length", 9, (4, [F, F, 0, 0])),
        ("attention.head_count", 4, HEADS),
        ("attention.head_count_kv", 9, (4, [0, 0, 0, 1])),
        ("attention.key_length", 4, HEAD_WIDTH),
        ("attention.value_length", 4, HEAD_WIDTH),
        ("attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("attention.layer_norm_epsilon", 6, 1e-6),
        ("attention.indexer.head_count", 4, INDEX_HEADS),
        ("attention.indexer.key_length", 4, INDEX_WIDTH),
        ("attention.indexer.top_k", 4, TOP_K),
        ("expert_count", 4, EXPERTS),
        ("expert_used_count", 4, 2),
        ("expert_shared_count", 4, 1),
        ("expert_feed_forward_length", 9, (4, [0, 0, 0, F])),
        ("expert_weights_scale", 6, 3.16),
        ("expert_weights_norm", 7, True),
        ("expert_gating_func", 4, 2),
        ("moe_latent_size", 4, LATENT),
        ("ssm.conv_kernel", 4, CONV),
        ("ssm.group_count", 4, groups),
        ("ssm.state_size", 4, STATE),
        ("ssm.time_step_rank", 4, groups),
        ("ssm.inner_size", 4, VALUE * groups),
        ("router_bias_space", 8, "score"),
        ("hyper_connection.count", 4, STREAMS),
        ("vocab_size", 4, len(tokens)),
    ]
    fields.extend(("nemochonk." + name, kind, value) for name, kind, value in architecture)
    fields.extend([
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "tekken-num3"),
        ("tokenizer.ggml.tokens", 9, (8, tokens)),
        ("tokenizer.ggml.merges", 9, (8, ["a b"])),
        ("tokenizer.ggml.token_type", 9, (5, [2, 3, 3] + [1] * (len(tokens) - 3))),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.unknown_token_id", 4, 0),
        ("tokenizer.ggml.add_bos_token", 7, True),
        ("tokenizer.ggml.add_eos_token", 7, False),
    ])
    tensors = []

    def add(name, *dims):
        tensors.append((name, dims))

    def streams(prefix):
        add(prefix + "_read.weight", STREAMS)
        add(prefix + "_write.weight", STREAMS)
        add(prefix + "_mix.weight", STREAMS, STREAMS)

    add("token_embd.weight", E, len(tokens))
    add("output.weight", E, len(tokens))
    add("output_norm.weight", E)
    add("hc_head_read.weight", STREAMS)
    for block in range(4):
        prefix = f"blk.{block}."
        add(prefix + "attn_norm.weight", E)
        streams(prefix + "hc_attn")
        if block < 3:
            d, v = STATE * groups, VALUE * groups
            add(prefix + "attn_q.weight", E, d)
            add(prefix + "attn_k.weight", E, d * UPDATES)
            add(prefix + "attn_v.weight", E, v * UPDATES)
            add(prefix + "attn_output.weight", v, E)
            add(prefix + "attn_gate.weight", E, v)
            add(prefix + "ssm_conv1d.weight", CONV, d + UPDATES * (d + v))
            add(prefix + "ssm_alpha.weight", E, groups)
            add(prefix + "ssm_beta.weight", E, groups * UPDATES)
            add(prefix + "ssm_a.weight", groups)
            add(prefix + "ssm_dt.bias", groups)
            add(prefix + "ssm_norm.weight", v)
        else:
            add(prefix + "attn_q.weight", E, HEADS * HEAD_WIDTH)
            add(prefix + "attn_k.weight", E, HEAD_WIDTH)
            add(prefix + "attn_v.weight", E, HEAD_WIDTH)
            add(prefix + "attn_output.weight", HEADS * HEAD_WIDTH, E)
            for kind, width in [("q", E), ("k", INDEX_WIDTH)]:
                add(prefix + f"indexer.{kind}_norm.weight", width)
                add(prefix + f"indexer.{kind}_norm.bias", width)
            add(prefix + "indexer.attn_q_b.weight", E, INDEX_WIDTH * INDEX_HEADS)
            add(prefix + "indexer.attn_k.weight", E, INDEX_WIDTH)
            add(prefix + "indexer.proj.weight", E, INDEX_HEADS)
        if block == 2:
            continue
        add(prefix + "ffn_norm.weight", E)
        streams(prefix + "hc_ffn")
        if block < 2:
            add(prefix + "ffn_up.weight", E, F)
            add(prefix + "ffn_down.weight", F, E)
        else:
            add(prefix + "hc_moe_read.weight", STREAMS)
            add(prefix + "ffn_pre_exp_norm.weight", E)
            add(prefix + "ffn_gate_inp.weight", E, EXPERTS)
            add(prefix + "exp_probs_b.bias", EXPERTS)
            add(prefix + "ffn_latent_down.weight", E, LATENT)
            add(prefix + "ffn_latent_up.weight", LATENT, E)
            add(prefix + "ffn_routed_norm.weight", LATENT)
            add(prefix + "ffn_up_exps.weight", LATENT, F, EXPERTS)
            add(prefix + "ffn_down_exps.weight", F, LATENT, EXPERTS)
            add(prefix + "ffn_up_shexp.weight", E, F)
            add(prefix + "ffn_down_shexp.weight", F, E)
    header = b"GGUF" + pack("IQQ", 3, len(tensors), len(fields))
    header += b"".join(metadata(*field) for field in fields)
    data = bytearray()
    for name, dims in tensors:
        data.extend(bytes(-len(data) % ALIGN))
        header += string(name) + pack("I", len(dims))
        header += pack("Q" * len(dims), *dims) + pack("IQ", 0, len(data))
        data.extend(tensor_data(name, dims))
    return header + bytes(-len(header) % ALIGN) + data


def tensor_data(name, dims):
    # Integer-derived pseudo-random values, independent of Python's random implementation.
    state = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    data = bytearray()
    for i in range(math.prod(dims)):
        state = (1664525 * state + 1013904223) & 0xffffffff
        jitter = ((state >> 16) % 255 - 127) or 1
        value = jitter / 2048
        if name.endswith("_mix.weight"):
            value = (0.96875 + jitter / 65536) if i % 4 == 0 else 0.0
        elif name.endswith("_read.weight"):
            value = 0.5 + jitter / 2048
        elif name.endswith("_write.weight"):
            value = 0.25 + jitter / 2048
        elif name.endswith("_norm.weight"):
            value = 1 + jitter / 2048
        elif name.endswith("ssm_a.weight"):
            value = -0.5 - abs(jitter) / 2048
        elif name.endswith("ssm_conv1d.weight"):
            value = (0.5 if i % CONV == CONV - 1 else 0.125) + jitter / 2048
        data.extend(pack("f", value))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--recurrent-groups", type=int, choices=(1, 2), default=1)
    parser.add_argument("--check", action="store_true", help="compare an existing fixture byte-for-byte")
    args = parser.parse_args()
    expected = build(args.recurrent_groups)
    try:
        if args.check:
            if (not args.path.is_file() or args.path.stat().st_size != len(expected)
                    or args.path.read_bytes() != expected):
                parser.error("missing or mismatched synthetic fixture")
        else:
            with args.path.open("xb") as output:
                output.write(expected)
    except OSError as error:
        parser.error(str(error))
    print(f"{hashlib.sha256(expected).hexdigest()}  {len(expected)} bytes")


if __name__ == "__main__":
    main()
