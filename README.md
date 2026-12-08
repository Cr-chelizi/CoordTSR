# CoordTSR

CoordTSR is a research implementation of **Asymmetric Coordinate-Aware Token Refinement with Counterfactual Semantic Auditing for Medical Vision-Language Segmentation**. It uses a PVTv2-B2 encoder and refines visual features with frozen BiomedCLIP text tokens at two decoder scales. Fine-scale decoding remains visual. This software is intended for research and has not been validated for clinical use.

## Install

Use Python 3.10 and PyTorch 2.5.0. For GPU training, install the PyTorch build appropriate for your CUDA environment before installing the package.

```sh
python -m pip install '.[text]'
python -m unittest discover -s tests
```

The text extra is optional for the visual-only model and for evaluating the empty-text intervention.

## Prepare data and weights

Create a CSV manifest with `sample_id,image_path,mask_path,split,text`. Paths may be relative to the manifest. Use `train`, `val`, and `test` split names. Use RGB images or images that can be converted to RGB, and binary masks. CoordTSR resizes inputs and masks to 256 × 256 using bilinear and nearest-neighbor interpolation, respectively. For benchmark comparisons, use the cohorts and preprocessing rules in the manuscript and supplementary files.

- Data and released descriptions: [QaTa-COV19/LViT](https://github.com/HUANGLIZI/LViT), [BUSI, Kvasir-SEG, CVC-ClinicDB and BUSUC via the MedCLIPSeg dataset release](https://huggingface.co/datasets/TahaKoleilat/MedCLIPSeg/tree/b52c8f576b60f3687b8acc7a08fa45080163ee79), and [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/). To obtain CVC-ColonDB, follow the dataset reference in the manuscript.
- For ImageNet initialization, obtain the PVTv2-B2 weights from the [official PVT repository](https://github.com/whai362/PVT/tree/v2).
- To obtain [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) text assets, run:

```sh
python -m coordtsr.assets weights/biomedclip
```

Dataset images, descriptions, and trained segmentation weights are not distributed with this source package.

## Train and evaluate

```sh
python -m coordtsr.train data/manifest.csv outputs/case \
  --mode case --encoder-weights weights/pvt_v2_b2.pth \
  --text-assets weights/biomedclip

python -m coordtsr.evaluate data/manifest.csv outputs/case/best.pt outputs/case_metrics.csv \
  --mode case --text-assets weights/biomedclip
```

Train the visual-only control using `--mode visual` and evaluate it with the corresponding visual-only checkpoint. To measure sensitivity to missing text, use `--mode empty` with the multimodal checkpoint. For a fixed prompt, use `--mode uniform --prompt "…"` with a separately trained uniform-prompt checkpoint for the corresponding training control. The audit modes `cyclic`, `extent-only`, `extent-stripped`, and `wrong-extent` keep weights fixed. Use the validation split for these controls and specify `--dataset qata`, `busi`, or `kvasir` for extent edits to released wording.

Evaluation reports per-image Dice, IoU, boundary F1, finite-case HD95 and image-diagonal-penalized HD95. Dice, IoU and boundary F1 are written on a 0–1 scale. An empty prediction and an empty reference mask score as a match; when exactly one mask is empty, finite-case HD95 is undefined. The package provides the study model and prompt-control entry points. Reproducing the paper tables also requires the original partitions, trained baseline models, and the evaluation settings described in the manuscript and supplementary files. Benchmark descriptions may contain annotation-derived cues, so the perturbations measure sensitivity to the provided text.

## Acknowledgments

The encoder is adapted from [PVTv2](https://github.com/whai362/PVT) under Apache-2.0. The spline and convolutional decoder blocks are adapted from [U-KAN](https://github.com/CUHK-AIM-Group/U-KAN) under MIT. Their license notices are in [licenses/](licenses/).
