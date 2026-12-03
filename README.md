<h1 align="center">CHARM</h1>

<p align="center">
  Official inference code for<br>
  <strong>Compressible Hilbert Order Autoregressive Model for Image Generation</strong>
</p>

<p align="center">Enhan Zhao, Jingxing Gao, Sen Ye, Yuanrui Zhang, Wei Wu, and Di He</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.03308"><img src="https://img.shields.io/badge/arXiv-2612.03308-b31b1b?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="Read the paper on arXiv"></a>
  &nbsp;
  <a href="https://huggingface.co/Enhan/CHARM-H-Rec"><img src="https://img.shields.io/badge/Hugging%20Face-Model%20weights-FFD21E?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Download model weights on Hugging Face"></a>
</p>

<p align="center">
  <img src="assets/hilbert-rec-demo.gif" width="820" alt="Animated Hilbert traversal over a 16 by 16 image grid, with the corresponding KV cache entries at each compression level."><br>
  <em>Hilbert traversal (left) and recursive KV cache updates (right).
  Background image: <a href="https://arxiv.org/abs/2404.02905">VAR</a>, Fig. 7.</em>
</p>

CHARM generates image tokens one at a time in Hilbert order. As it completes
square regions of the image, it recursively summarizes their KV cache entries
to reduce the cost of predicting the remaining tokens.

## Install

Use Python 3.9+ and install [PyTorch](https://pytorch.org/get-started/locally/)
for your hardware (`torch>=2.6,<3`). From the repository root, run:

```bash
python -m pip install . huggingface_hub
```

## Download weights

| Model | Resolution | FID ↓ | Generator weights |
| --- | ---: | ---: | --- |
| CHARM-H w/ Rec. | 256 × 256 | 1.64 | [charm-h-rec-256.safetensors](https://huggingface.co/Enhan/CHARM-H-Rec/resolve/main/charm-h-rec-256.safetensors) |
| CHARM-H w/ Rec. | 512 × 512 | 1.87 | [charm-h-rec-512.safetensors](https://huggingface.co/Enhan/CHARM-H-Rec/resolve/main/charm-h-rec-512.safetensors) |

Both generators also require the same
[MaskGIT-f16 decoder](https://huggingface.co/fun-research/TiTok/blob/main/maskgit-vqgan-imagenet-f16-256.bin),
following the [RAR setup](https://github.com/bytedance/1d-tokenizer/blob/main/README_RAR.md).
From this directory, run:

```bash
# Choose the generator for your resolution, or download both.
hf download Enhan/CHARM-H-Rec charm-h-rec-256.safetensors --local-dir weights
hf download Enhan/CHARM-H-Rec charm-h-rec-512.safetensors --local-dir weights
# Download the decoder once for both resolutions.
hf download fun-research/TiTok maskgit-vqgan-imagenet-f16-256.bin --local-dir weights
```

The expected SHA-256 of the decoder is
`424e7f2b11d1d63691ae3fbab74cf6c417ecbe0d8f86187b71f3538c7b56f6d2`.

## Run

```bash
python -m charm --model charm-h-rec-256 \
  --weights weights/charm-h-rec-256.safetensors \
  --decoder weights/maskgit-vqgan-imagenet-f16-256.bin \
  --class-id 207 980 --seed 42 --output samples/256
```

For 512 x 512, select `--model charm-h-rec-512` and its matching weights.
Class IDs are integers from 0 to 999. Use `--num-per-class` and `--batch-size`
for multiple images. The two presets provide their own CFG strength, guidance
power, and sampling temperature; `--help` lists the overrides.

## Backends

- `--backend auto` uses the Triton backend when available on a supported NVIDIA
  CUDA setup, and otherwise uses PyTorch SDPA. If Triton compilation fails, select
  `--backend sdpa` explicitly.
- `--backend triton` runs the single-query and compact segment operators in
  [`charm/stack_cache_attention_triton.py`](charm/stack_cache_attention_triton.py).
  Use the Triton version compatible with your CUDA PyTorch installation.
- `--backend sdpa` applies the same recursive compression with PyTorch attention.
  It does not revert to an uncompressed cache. For a CPU-only sanity check, add
  `--device cpu --backend sdpa`. Full-size CPU generation is slow.

The command decodes and saves PNGs. It is not a generator-only throughput benchmark.

## Attribution

The model builds on [RAR and 1d-tokenizer](https://github.com/bytedance/1d-tokenizer),
and the operator module is taken from the CHARM implementation in the FractalGen
code tree. Original notices and upstream license texts are retained in
[`licenses/`](licenses/). These upstream licenses do not set the terms for the
CHARM weights. See the weight release's model card for its terms when available.

## Citation

```bibtex
@misc{zhao2026charm,
  title         = {{CHARM}: Compressible Hilbert Order Autoregressive Model for Image Generation},
  author        = {Enhan Zhao and Jingxing Gao and Sen Ye and Yuanrui Zhang and Wei Wu and Di He},
  year          = {2026},
  eprint        = {2612.03308},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.03308}
}
```
