# rwkv-vx

RWKV-7 and HiLS-3 in Vx: the checkpoint loader, the kernels, the model, and a
set of checks that compare every stage against the reference implementation's
own output.

The model is 12 layers (8 RWKV-7, 4 HiLS), 4096 wide, 512-dimensional heads,
44,616,292 parameters in 313 tensors (170.2 MiB). It runs on an Intel Arc A770
through the SPIR-V device images Vx emits: the compiler turns each `spawn on`
region into a kernel, and the dispatch library runs it on the card.

## Layout

| path | what it is |
| --- | --- |
| `src/loader.vx` | the safetensors loader: header, 313 tensors, their bytes on the card |
| `src/kernels.vx` | the shared kernels: matvec at the model's shapes, the delta-rule scan, the gates, the normalisations |
| `src/layer.vx` | one RWKV-7 layer, with the recurrence state |
| `src/hils.vx` | one HiLS layer: chunked attention, the K/V cache, top-k selection |
| `src/graph.vx` | the whole model: embeddings, 12 layers, the final norm, the output projection |
| `src/graph_kernels.vx` | the kernels only the whole model calls |
| `src/tokenizer.vx` | the release's tokenizer, both directions |
| `tests/` | seven programs, each checking one stage against the reference |
| `tools/` | the Python that runs the reference and compares, plus the fixture builder |
| `machine/arc-a770.vx` | the machine model the programs run on |

## Running a check

From this directory, with `vxc` built from Vx `main` and the Intel XPU
dispatch library built beside it:

    vxc tests/loader_smoke.vx --package rwkv_vx=src \
        --host default --machine machine/arc-a770.vx --run

The two layer checks and the graph check need their fixtures first, since they
compare against values the reference computed:

    python3 tools/make_cases.py target/rwkv_run
    python3 tools/oracle.py target/rwkv_layer_oracle
    python3 tools/hils_oracle.py target/rwkv_hils_layer_oracle
    python3 tools/graph_oracle.py target/rwkv_graph_oracle

`tools/oracle.py` and the two beside it need a Python with `torch` and
`safetensors`, and a copy of the reference implementation: the paths are at the
top of each script and in `release_checkpoint()` in `src/loader.vx`.

## What the checks say, on an Arc A770

| check | result |
| --- | --- |
| `loader_smoke` | 313 tensors, 178,465,168 bytes, the values the file has |
| `kernels_check` | every shared kernel matches the worked examples |
| `rwkv_layer_oracle` | one RWKV-7 layer, step by step: worst 1.1e-5 |
| `rwkv_hils_layer_oracle` | one HiLS layer, step by step: every step matches, worst 1.1e-5 |
| `rwkv_graph_check` | every stage of every layer, 3 tokens: h 7.2e-6, a 4.5e-6, x 3.8e-5, logits 1.5e-5 |
| `tokenizer_roundtrip` | decode 13 of 13, encode 9 of 9 |
| `rwkv_model_run` | 13 of 13 prompts, 16 greedy tokens each, identical to the oracle; worst logit difference 4.6e-5 |

Speed, prefill and 16 decode tokens per prompt: 0.094-0.098 s per token
prefill and 0.094-0.095 s per token decode; the 8,173-token prompt takes
1,321 s.

## What this is not

It is not a serving engine: there is no batching, no paged cache, and one
process runs one sequence at a time. `src/graph.vx` is the whole model
so that a check can compare it with the reference; a server would want the
kernels and `layer.vx`/`hils.vx` without the rest.
