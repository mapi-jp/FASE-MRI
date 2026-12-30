# FASE-MRI

FASE-MRI quantifies how much a de-identification method (defacing, refacing, ...)
changes the facial appearance of a head MRI. It embeds face renderings of head MRI
into a 1024-dimensional vector, measures the cosine similarity between the
rendering of the original scan and the rendering of the anonymized scan, and
converts that similarity into **AnonScore**, a value between 0 (still looks like
the same person) and 1 (looks like a different person).

> **Status:** pre-release. The license and the paper reference are not finalized
> yet (see the sections marked TBD).

## Installation

Python 3.9 or later is required.

```bash
git clone <repository-url>
cd FASE-MRI
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

A GPU is optional; inference also runs on CPU.

## Model weights

The weights are hosted on the Hugging Face Hub at
[`mapi-jp/FASE-MRI`](https://huggingface.co/mapi-jp/FASE-MRI) and are downloaded
automatically the first time a command runs. Access to the weights requires
accepting the terms of use once:

1. Log in to Hugging Face, open the
   [model page](https://huggingface.co/mapi-jp/FASE-MRI) and accept the terms.
   Access is granted immediately.
2. Log in on the machine that runs FASE-MRI:

   ```bash
   hf auth login
   ```

To use a local copy instead, download `model.safetensors` and point FASE-MRI
at it in one of two ways:

```bash
# per command
fase-mri score original.png anonymized.png --weights /path/to/model.safetensors

# or once per shell
export FASE_MRI_WEIGHTS=/path/to/model.safetensors
```

## Input images

FASE-MRI takes **2D face renderings**, not MRI volumes. The code that renders
a face image from an MRI volume is not part of this repository.

The model expects images like the ones it was trained on:

- a frontal view (yaw 0°, pitch 0°) of the 3D-rendered head surface,
- on a light, uniform background, with the face darker than the background,
- stored in a common image format (PNG recommended).

Two sample renderings are provided in [`examples/`](examples/):

| `examples/original.png` | `examples/anonymized.png` |
|:---:|:---:|
| <img src="examples/original.png" width="320" alt="Rendering of the original MRI"> | <img src="examples/anonymized.png" width="320" alt="Rendering of the anonymized MRI"> |
| Rendering of the original MRI | Rendering of the anonymized MRI |

The face region is detected and cropped automatically, then resized to
384 × 384 pixels. Images rendered under different conditions (view angle,
lighting, background) are outside what the model was validated on.

## Usage

### Command line

Score one original/anonymized pair. With the sample images:

```console
$ fase-mri score examples/original.png examples/anonymized.png
Cosine similarity: 0.2825
AnonScore:         0.6978
```

Add `--json` for machine-readable output:

```console
$ fase-mri score examples/original.png examples/anonymized.png --json
{"similarity": 0.282545556503319, "anon_score": 0.6977737557257913}
```

Process many images:

```bash
# 1. Save one embedding (.npy) per image, mirroring the directory layout
fase-mri embed renderings/ vectors/ --pattern "*.png"

# 2. Write the pairwise cosine similarity matrix as CSV
fase-mri matrix vectors/ -o similarity.csv
```

`fase-mri matrix --distance` writes cosine distance (1 − similarity) instead.
Run `fase-mri <command> --help` for all options.

### Python

```python
from fase_mri import FaseMRI, anon_score, cosine_similarity

model = FaseMRI()  # optional: weights="/path/to/model.safetensors", device="cuda"

# One pair
result = model.score("examples/original.png", "examples/anonymized.png")
print(result.similarity, result.anon_score)  # 0.2825 0.6978 (rounded)

# Embeddings: (N, 1024) float32 array
vectors = model.embed(["a.png", "b.png", "c.png"])
s = cosine_similarity(vectors[0], vectors[1])
print(anon_score(s))
```

Images can be file paths or RGB `uint8` NumPy arrays of shape `(H, W, 3)`.

## AnonScore

$$\text{AnonScore} = 1 - \frac{s - \mu_{imp}}{\mu_{gen} - \mu_{imp}}$$

- $s$ is the cosine similarity between the embeddings of the original and the
  anonymized rendering.
- $\mu_{gen}$ is the mean cosine similarity of **genuine pairs**: original
  renderings of the same patient acquired at different examinations. Pairs of
  different series from the same examination are excluded.
- $\mu_{imp}$ is the mean cosine similarity of **impostor pairs**: original
  renderings of different patients.

Both means were estimated on the validation set, using 3,467 genuine pairs and
all 2,255,247 impostor pairs (no subsampling):

| Parameter | Value |
|---|---|
| $\mu_{gen}$ | 0.861 |
| $\mu_{imp}$ | 0.032 |

The score is clipped to the range 0 to 1. Higher values indicate greater
anonymization: 0 corresponds to the similarity of an average genuine pair and
1 to the similarity of an average impostor pair.

These constants are the defaults. To use your own calibration, pass
`--mu-gen` / `--mu-imp` on the command line or `mu_gen` / `mu_imp` in Python.

## Model

| | |
|---|---|
| Backbone | EfficientNetV2-S (`tf_efficientnetv2_s.in1k` from [timm](https://github.com/huggingface/pytorch-image-models)) |
| Head | Linear projection to 1024 dimensions |
| Input | 384 × 384 RGB, ImageNet normalization |
| Training objective | Triplet margin loss on cosine similarity |

## Limitations

- AnonScore is a research metric. It is not a guarantee that a scan cannot be
  re-identified, and it must not be the sole basis for a data-release decision.
- The calibration constants come from one validation set. Scores for images
  from other scanners, populations or rendering settings may be shifted.
- The model measures similarity of rendered face surfaces only. It says
  nothing about other identifying information in the image or its metadata.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

The code and the model weights are licensed separately.

- **Code** (this repository): [MIT License](LICENSE).
- **Model weights** ([`mapi-jp/FASE-MRI`](https://huggingface.co/mapi-jp/FASE-MRI)):
  not covered by the MIT License. The weights are provided for research
  purposes only; any other use, including commercial use, is not permitted.

## Citation

TBD.
