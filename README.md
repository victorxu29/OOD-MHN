# Interpreting Out-of-Distribution Attention Queries via Modern Hopfield Dynamics

Victor Xu, Rohit Barua, Aidan Cheng

Newark Academy, Livingston, NJ

Paper DOI: 10.5281/zenodo.24873559



![Energy landscape of one cross-attention head on normal English, cut-up English and French](NaturalLanguageProcessing/paper_figures/landscape_tied_cross1_fr.png)

Abstract:
Transformers often fail silently on out-of-distribution (OOD) inputs, and traditional attention maps show where a model looks but not how or if retrieval itself has broken down. To interpret these hidden failures, we map each attention head to a modern Hopfield network and measure its generated energy landscape. To analyze the geometry of the landscape, we apply the same 24 metrics to two distinct domains, applying this interpretation to seven English to Spanish translation models (seq2seq) and eight vision transformers. These models include custom attention designed to match an MHN, and larger published models. For language, we isolate three separate shifts that a foreign input merges: sentence length, unique subword fragmentation, and the language difference itself. In our four custom narrow-domain models (trained on Europarl), fragmenting English to match the tokens of foreign input drops BLEU from 38-43 to 5-6, with encoder attention spreading ≈5% and cross attention basins dropping by 24-36% in three models. Introducing foreign text afterwards has minimal change, indicating that narrow-domain models cannot differentiate between fragmented English and foreign language. Two published models (Helsinki) react differently, with fragmentation sharpening early layers and widening later layers, and foreign text sharpening attention further (6-7%). In vision, OOD images move all eight models toward global averaging, with wider attention and fewer, larger basins. Additionally, attention sharpens in the later layers of the published models. In all models, the size of the change roughly follows the distance from the training data across five datasets and five corruption strengths.

## Repository Contents

This repository contains all the code used to get every result. It includes the training and architecture of all eight custom models, the Hopfield reading of attention heads, the statistics, and the scripts that draw each figure in the paper. Everything is in Juptyer notebooks for machine learning, and there's one analysis notebook for each model. 


| Path | Contents |
|---|---|
| `NaturalLanguageProcessing/notebooks/ModernHopfieldNetwork.ipynb` | The shared code for the implementation of a modern Hopfield network, from Ramsauer - the `MHN` class (energy, update, iteration to a fixed point), merging of fixed points, and the readings |
| `NaturalLanguageProcessing/notebooks/tiedTranslation.ipynb`, `untiedTranslation.ipynb` | Training of the custom translation models (small and large) on Europarl |
| `NaturalLanguageProcessing/notebooks/MHN-*.ipynb` | Analysis for each translation model (table below) |
| `NaturalLanguageProcessing/landscapes/` | Large amount of results per model, with readings by head (`metrics_by_head.csv`) and the statistics tables (`*_stats.csv`) |
| `NaturalLanguageProcessing/paper_figures/` | Scripts and output for the language figures, and some additionally checks behind the Discussion (`discussion_checks/`) |
| `ImageDetection/notebooks/ViT.ipynb`, `ViT-Large.ipynb` | Training of the custom vision models (CIFAR-10 and ImageNet-1k) |
| `ImageDetection/notebooks/MHN-*.ipynb` | Analysis for each vision model (table below) |
| `ImageDetection/landscapes/` | Results per model `metrics_by_head.csv`, `ood_stats.csv` (other datasets), `c_stats.csv` (corruptions) |
| `ImageDetection/paper_figures/` | Scripts and output for the vision figures |

### Models and notebooks

| Model | Notebook | Weights |
|---|---|---|
| Tied small (translation) | `MHN-Tied-seq2seq.ipynb` | `NaturalLanguageProcessing/tied_europarl/` |
| Untied small (translation) | `MHN-Untied-seq2seq.ipynb` | `NaturalLanguageProcessing/untied_europarl/` |
| Tied large (translation) | `MHN-Tied-large-seq2seq.ipynb` | `NaturalLanguageProcessing/tied_large_europarl/` |
| Untied large (translation) | `MHN-Untied-large-seq2seq.ipynb` | `NaturalLanguageProcessing/untied_large_europarl/` |
| Helsinki base | `MHN-helsinki-reg.ipynb` | `Helsinki-NLP/opus-mt-en-es` |
| Helsinki big | `MHN-helsinki-large.ipynb` | `Helsinki-NLP/opus-mt-tc-big-en-es` |
| NLLB-200 | `MHN-nllb.ipynb` | `facebook/nllb-200-distilled-600M` |
| Tied small (vision) | `MHN-Tied-ViT.ipynb` | `ImageDetection/tied/` |
| Untied small (vision) | `MHN-Untied-ViT.ipynb` | `ImageDetection/untied/` |
| Tied large (vision) | `MHN-Tied-large-ViT.ipynb` | `ImageDetection/tied-large/` |
| Untied large (vision) | `MHN-Untied-large-ViT.ipynb` | `ImageDetection/untied-large/` |
| DeiT-S | `MHN-DeiT-small.ipynb` | `timm/deit_small_patch16_224.fb_in1k` |
| DeiT-III-S | `MHN-DeIT-III.ipynb` | `timm/deit3_small_patch16_224.fb_in1k` |
| ViT-B/16 (ImageNet-1k) | `MHN-GViT-B16.ipynb` | `timm/vit_base_patch16_224.augreg_in1k` |
| ViT-B/16 (ImageNet-21k to 1k) | `MHN-GViT-B16-224.ipynb` | `google/vit-base-patch16-224` |

The published models are downloaded from the Hugging Face Hub the first time their notebook runs. The eight custom checkpoints are too large for git.
## Requirements

Developed on macOS (Apple silicon, MPS) with Python 3.11 and PyTorch 2.14. The exact package versions in the venv are located in `requirements.txt`.

```bash
git clone https://github.com/victorxu29/OOD-MHN
cd OOD-MHN
pip install -r requirements.txt
```

### Data

None of the data is stored in this repository.

- **Translation:** Europarl v7, English paired with Spanish, French, Italian, Danish and Finnish. Place the English-Spanish files in `NaturalLanguageProcessing/europarl/` and the other four archives in `NaturalLanguageProcessing/datasets/`.
- **Vision, CIFAR-10 models:** CIFAR-10, CIFAR-100, SVHN, Fashion-MNIST and Textures (DTD), in `ImageDetection/data/`.
- **Vision, ImageNet models:** the ImageNet-1k validation set, SSB-hard, NINCO, OpenImage-O, iNaturalist and Textures, in `ImageDetection/data/imagenet_ood/`.

## Usage

### An analysis notebook

Open the notebook of a model and run it top to bottom. It records the input of every attention block, builds one Hopfield network per head, iterates every query to its fixed point, and writes the readings and statistics to that model's folder in `landscapes/`. The later cells draw the energy landscape of any head you choose.

### An energy landscape, language

One head and one sentence as normal English, cut-up English and the foreign sentence:

```bash
cd NaturalLanguageProcessing/paper_figures
python energy_landscape_figure.py MHN-Tied-seq2seq cross 1 fr cut
python energy_landscape_figure.py MHN-helsinki-large enc 5 fi language
```

The arguments are the notebook, the attention type (`enc` or `cross`), the layer, the foreign language, and which change the example should show (`cut` or `language`).

### An energy landscape, vision

One head on a clean image and two corruptions of it, or on three datasets:

```bash
cd ImageDetection/paper_figures
python energy_landscape_figure.py MHN-GViT-B16 6 paired defocus_blur-5 contrast-5
python energy_landscape_figure.py MHN-GViT-B16-224 6 sets ssb_hard openimage_o textures
```

In both domains the example is picked automatically. The script takes the head and input whose change is closest to the layer's median, so the figure shows a typical case.

## Reproducing the paper

| In the paper | Produced by |
|---|---|
| Validation table | The validation cells of each `MHN-*.ipynb` |
| Language tables (fragmentation, foreign language, tied against untied) | `fragmentation_adjusted_inrange_stats.csv`, `fragmentation_trained_stats.csv` and `language_trained_stats.csv` in each model's `landscapes/` folder, written by its notebook |
| Language heatmaps by layer | `NaturalLanguageProcessing/paper_figures/step_heatmap.py` |
| Language landscape figures | `NaturalLanguageProcessing/paper_figures/energy_landscape_figure.py` |
| Confidence and copying tables | `NaturalLanguageProcessing/paper_figures/discussion_checks/language_confidence.py`, `helsinki_copy.py`, `helsinki_examples.py` |
| Effect of more keys alone | `NaturalLanguageProcessing/paper_figures/key_count_drift.py` |
| Vision tables (other datasets, corruptions) | `ood_stats.csv` and `c_stats.csv` in each model's `landscapes/` folder, written by its notebook |
| Vision landscape figures | `ImageDetection/paper_figures/energy_landscape_figure.py` |
| Frost key figure | `ImageDetection/paper_figures/key_view_figure.py` |

The raw recordings and landscape databases (`logs_*.pt`, `db_*.pkl`) are several hundred megabytes each and are not in the repository. Running a notebook rebuilds them.

## Disclaimer

- The Hopfield energy, the update rule and the theory behind the key readings are those of Ramsauer et al., "Hopfield Networks is All You Need" ([paper](https://arxiv.org/abs/2008.02217), [code](https://github.com/ml-jku/hopfield-layers)). The implementation here is our own and does not use their code.
- The published models (Helsinki-NLP OPUS-MT, NLLB-200, DeiT, DeiT III, ViT) and all datasets belong to their authors and keep their own licenses, which are stated on each model card and dataset page. This repository does not redistribute them.
- This is research code written for one study. It was run on one machine, with one seed for each custom model.
- TODO: statement on AI assistance, in the form ISEF requires.

## License

The code in this repository is released under the MIT License (see `LICENSE`).

## Citation

```bibtex
@misc{xu2026hopfieldood,
  title     = {Interpreting Out-of-Distribution Attention Queries via Modern Hopfield Dynamics},
  author    = {Xu, Victor and Barua, Rohit and Cheng, Aidan},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24873559},
  url       = {https://doi.org},
  note      = {Preprint}
}

```
