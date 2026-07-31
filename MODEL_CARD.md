---
license: cc-by-4.0
library_name: pytorch
pipeline_tag: feature-extraction
tags:
  - olfaction
  - smell
  - electronic-nose
  - multimodal
  - contrastive-learning
  - cross-modal-retrieval
datasets:
  - cvlab/new-york-smells
---

# COIP — Contrastive Olfaction-Image Pretraining

Joint embeddings of **smell and sight**, trained on
[New York Smells](https://huggingface.co/datasets/cvlab/new-york-smells): 7,000 paired
image / electronic-nose recordings captured in the wild across New York City with a
Cyranose 320 (32 conducting-polymer sensors).

Two towers project into a shared 128-d L2-normalised space, so a dot product between an
olfaction embedding and an image embedding is a cosine similarity. Given a smell, you can
retrieve the image of what produced it; given the embedding alone, a linear probe can
name the scene, object, or material.

- **Paper:** [arXiv:2511.20544](https://arxiv.org/abs/2511.20544)
- **Code:** https://github.com/cvondrick/new-york-smells
- **Project page:** https://smell.cs.columbia.edu

## Usage

```python
from nys.models import from_pretrained

model = from_pretrained("transformer")

image_emb, smell_emb = model(image, raw_smell)    # both (B, 128), L2-normalised
similarity = smell_emb @ image_emb.t()
```

`raw_smell` is `(B, 28, 32)` — `concat(baseline_raw[:14], sample_raw[:14])`, z-scored per
sensor with training-split statistics. The `smellprint` model instead takes the `(B, 32)`
hand-crafted feature. `nys.data.SmellDataset` assembles either from the released dataset.

## Models

| Encoder | Input | File | Architecture |
|---|---|---|---|
| `transformer` | raw `(28, 32)` | `transformer/model.pth` | CLS + 6-layer pre-norm transformer |
| `cnn` | raw `(28, 32)` | `cnn/model.pth` | 4 conv blocks over the sensor matrix |
| `mlp` | raw `(28, 32)` | `mlp/model.pth` | 3 × Linear/ReLU/LayerNorm |
| `smellprint` | `(32,)` | `smellprint/model.pth` | MLP over the smellprint feature |

Each is ~96 MB, trained on the object-level split with the image tower finetuned from
ImageNet initialisation. The training configuration travels with the weights under the
`legacy_opt` key, so every released checkpoint describes the run that produced it.

## Scope

60 recording sessions in New York City over roughly three months. Electronic-nose
response varies with temperature, humidity and sensor age, so behaviour on other
hardware, other climates, or odorants unlike those in the dataset is untested.

## Citation

```bibtex
@article{ozguroglu2025smell,
  title={New York Smells: A Large Multimodal Dataset for Olfaction},
  author={Ozguroglu, Ege and Liang, Junbang and Liu, Ruoshi and Chiquier, Mia and DeTienne, Michael and Qian, Wesley Wei and Horowitz, Alexandra and Owens, Andrew and Vondrick, Carl},
  journal={arXiv preprint arXiv:2511.20544},
  year={2025}
}
```

## License

CC BY 4.0, matching the dataset.
