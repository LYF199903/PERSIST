# PERSIST supplementary implementation

This artifact accompanies *When Adversarial Evidence Is Partially Removed:
Robust Targeted Transfer Attacks under Visual Token Compression*.

<p align="center">
  <a href="docs/figures/figure-3.pdf">
    <img src="docs/figures/figure-3.png" width="600" alt="Figure 3. Retention-curve AUC for M-Attack and FOA under random, remove-high, and remove-low interventions.">
  </a>
</p>

**Figure 3.** Retention-curve AUC for M-Attack and FOA under matched-cardinality pixel-unit interventions.

## Paper configuration

The default configuration in `configs/paper.yaml` is frozen to the manuscript:

- CLIP ViT-B/16, CLIP ViT-B/32, and OpenCLIP ViT-g/14, equally weighted;
- projected global image embeddings and normalized cosine similarity;
- 500 projected sign-gradient steps, step size `1/255`, and `L_inf` radius
  `16/255` with uniform random initialization;
- an 8 x 8 token-grid-aligned pixel partition (`M=64`);
- Endpoint Consistency with `B=16` and weight `0.05`;
- DRPE with `L=16`, retained fractions in `[0.125, 0.75]`, uniformly mixed
  uniform/block/dispersed samplers, top-4 aggregation, and weight `0.05`.

## Install and run

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
python -m persist.cli \
  --config configs/paper.yaml \
  --source path/to/source.png \
  --target path/to/target.png \
  --output outputs/example.png \
  --seed 2027
```

Model weights are downloaded by `open_clip_torch` on first use. To run a fixed
manifest of source-target pairs:

```bash
python -m persist.cli --config configs/paper.yaml \
  --manifest examples/manifest.example.jsonl --output outputs --seed 2027
```

Each JSONL row must contain `source`, `target`, and `id`. Output metadata records
the configuration hash, seed, input hashes, and final loss terms. No credentials,
private paths, victim APIs, or experiment-tracking services are used.

## Verification

```bash
python -m unittest discover -s tests -v
```

The unit tests cover exact coalition construction, all three DRPE samplers,
top-k aggregation, endpoint marginals, deterministic replay, and legal pixel /
perturbation bounds. A GPU smoke run additionally requires the surrogate model
weights.

## Scope

This package contains attack generation and reproducibility utilities. Victim
compressor integrations and closed-service evaluation are deliberately excluded:
they are evaluation-only components and are not used by the proposed attack.
The implementation is derived from the algorithm and frozen settings in the
manuscript and follows the public FOA-Attack data/model interface where
useful. No code, credentials, generated images, IDE metadata, or author information
from the reference archive are included.
