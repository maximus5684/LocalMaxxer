# Wave D — synthetic NemoChonk CPU parity fixture

This recipe generates a deterministic, 1,286,176-byte GGUF v3 model of the
NemoChonk decoder architecture. It contains entirely synthetic F32 tensor
data and a tiny synthetic byte-level tokenizer. The staged Nano 95B-A7B
model's weights are not required or used. The fixture is intended for
incremental native-engine bring-up and comparison with an independent CPU
implementation.

## Run

From the repository root, with Python 3 and the already staged local
llama.cpp b13713 Linux CPU distribution:

```sh
python3 scripts/nemochonk-parity/oracle.py --oracle-dir /path/to/llama-b13713
```

This checks the fixture SHA-256, the oracle executable and relevant model
library hashes, and the oracle version. It generates the model in a private
temporary directory, evaluates three cases, and removes that
directory automatically. A mismatch, missing prerequisite, timeout or
nonzero oracle exit causes an explicit failed check and nonzero exit.

To obtain a persistent fixture for the native engine, choose a fresh output
path outside the checkout:

```sh
fixture_dir=$(mktemp -d)
python3 scripts/nemochonk-parity/generate.py "$fixture_dir/fixture.gguf"
python3 scripts/nemochonk-parity/generate.py --check "$fixture_dir/fixture.gguf"
```

The generator refuses to overwrite an existing file. The check compares its
complete contents against the deterministic recipe. Expected SHA-256:

```text
869a3bd7a41383a054fa8514adcd3642a433102cd6ec554ca10c4cde8a4cc0b2
```

No network, real model weights, server, GPU, Python dependencies or compiler
are required. Do not add generated GGUFs or staged reference files to Git.

## Fixture contract

The metadata keys and tensor names follow the staged Q2_K GGUF header,
and the dimensions follow the staged architecture loader and converter.
The first four trunk blocks mirror the Nano prefix pattern `M-M-M*E`.

| Block | Mixer | FFN |
| --- | --- | --- |
| 0 | GDP recurrent | dense squared ReLU |
| 1 | GDP recurrent | dense squared ReLU |
| 2 | GDP recurrent | skipped |
| 3 | indexed MQA | latent routed MoE and shared expert |

| Parameter | Synthetic value |
| --- | --- |
| Embedding, context, vocabulary | 64, 256, 260 |
| GDP grouped heads | 1 |
| GDP key state, value width, updates | 128, 64, 3 |
| GDP convolution kernel | 4 |
| Hyper-connection streams | 3 |
| MQA query heads, KV heads, K/V width | 2, 1, 64 |
| Indexer heads, width, top-k | 2, 128, 2 |
| Dense and expert FFN width | 96 |
| Expert count, active count, shared count | 4, 2, 1 |
| MoE latent size | 32 |
| MoE routing | normalized sigmoid, score-space bias, scale 3.16 |

The GGUF stores per-block feed-forward and KV-head arrays, explicit
unshared embedding/output tensors, RMS and indexer layer norms, the
three-stream read/write/mix weights, recurrent convolution and decay
parameters, and the latent/shared expert paths. Values are generated from
SHA-256 of each tensor name and a fixed integer recurrence, using small
binary-fraction F32 values. The hyper-connection retention matrices are
diagonal, matching the converter's structural constraint. Off-diagonal
entries are zero by design. Decay weights are negative, RMS scales are near
one, and recurrent gates, router biases and attention projections vary.
The tokenizer defines three special IDs, one token for every byte in
byte order, and a single `a b` merge. BOS is 1, EOS is 2, bytes map to
byte + 3, and the merge is 259.

## Independent oracle and measured results

The pinned release reports `1.2.0-dev (build 13713, commit db5c03862)`.
The staged archive SHA-256 is
`03c8435cd8469164c1feb99c62566ee771592f4f534a9fc809d33f0585af5fe9`.
Point `--oracle-dir` to a local extraction of the
[b13713 Linux x64 CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b13713).

The requested `llama-cli` was exercised with
`--device none --fit off -ngl 0`. It exited 134 with
`failed to get a free port` before model evaluation in this environment.
An initial attempt with `-no-cnv` also returned an invalid-argument error.
The pinned release's `llama-completion` runs the model entirely in-process
and was used for the successful offline oracle. No service was started.
The CLI executable SHA-256 is
`7e955bf824571eaffc91f4b419f12a88f6a8648a36b199b054043517faa5d670`.

Each successful case sets CPU-only placement, one thread, context 256,
greedy sampling (`--temp 0`), no warmup, no conversation formatting and
special-token rendering. It checks the logged prompt token IDs, zero GPU
layers, the `LIGHTNING_INDEXER` graph node for block 3, completed prompt
evaluation, and incremental evaluation count. It compares stdout as raw
bytes, including special-token output, to the fixture vocabulary rendering
of these golden IDs:

| Case | Prompt IDs | Predicted IDs |
| --- | --- | --- |
| `abc def ghi`, batch/ubatch 32 | 1, 259, 102, 35, 103, 104, 105, 35, 106, 107, 108 | 175, 91, 137, 76, 232, 1, 106, 154 |
| `abc def ghi`, batch/ubatch 1 | same | same |
| `a`, batch/ubatch 32 | 1, 100 | 95, 20, 232, 1 |

The two long-prompt runs agree across batched prefill and one-token
prefill. They decode seven additional tokens after prefill, crossing the
fixture index threshold and exercising convolution/recurrent state over
multiple steps. The short case is a second independent input. The oracle
log shows the CPU indexer KV cache and indexed graph construction. The
cache is padded, so the short case alone does not establish execution of
the indexer's bypass branch.

## Remaining parity gaps

- This establishes a working independent CPU fixture oracle, not a native
  engine parity pass. The native loader, tokenizer, GDP, dense, skip,
  attention, MoE and output paths still need comparison against it.
- The `oracle.py` goldens are greedy token predictions inferred from exact
  raw-byte output with special-token rendering. For numeric logits, use
  the independent libllama program below. Per-layer activations, routing and
  state comparisons are separate checks.
- The synthetic dimensions, F32 weights, single GDP group, short context,
  one sequence, score-space routing, and small tokenizer leave real-model
  quantization, multi-group update ordering, multi-sequence/cache handling,
  alternate routing and production tokenizer behavior untested.
- MTP, vision, generation quality, the full Nano architecture and loading
  or inference of real Nano weights remain outside this fixture.

## Numeric CPU oracle

Compile `logits.cpp` against the unmodified `llama.h` and `ggml/include/`
headers at commit `db5c03862e5d07b5e29f439287cf682f4a926af2`, and the same
b13713 CPU release libraries. Here `llama_include` contains the pinned
headers, `lib` is the extraction directory, and `fixture_dir` is a private
output directory created in the generation step above.

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$llama_include" \
    scripts/nemochonk-parity/logits.cpp -L"$lib" -Wl,-rpath,"$lib" \
    -lllama -lggml -lggml-base -o "$fixture_dir/reference-logits"
"$fixture_dir/reference-logits" "$lib/libggml-cpu-haswell.so" \
    "$fixture_dir/fixture.gguf" 1 259 102 35 103 104 105 35 106 107 108 \
    175 91 137 76 232 1 106 154 > "$fixture_dir/reference.json"
```

On the tested AVX2/FMA host this reports 19 rows of 260 finite logits, one
vector after each supplied token, using one CPU thread and F32 K/V. Use
position and token ID together when comparing local outputs. This command
does not run LocalMaxxer or establish parity by itself.

Compare a candidate against the independent reference at a tolerance fixed
before running the candidate (default absolute error `0.0001`):

```sh
python3 scripts/nemochonk-parity/compare.py "$fixture_dir/reference.json" \
    "$fixture_dir/candidate.json"
```

This checks row identities and dimensions before scoring every logit. The
argmax check covers positions where the reference's two leading logits
are separated by more than twice the numerical tolerance.

Use `generate.py --recurrent-groups 2` to create a second, diagnostic
fixture for the packed recurrent head order. Generate new oracle logits for
it using the same numeric command; do not compare with the one-group goldens.
The reference GGUF recipe for one group and its existing checksum are unchanged.
