# ImageOP Heritage Computer Vision

A multi-task deep learning study of religious architecture in Ouro Preto, Brazil. The project explores building-type classification, facade reconstruction and anomaly exploration, and architectural component detection using the public ImageOP dataset.

The work was developed as a course project in digital cultural heritage. Its aim is not to claim state-of-the-art performance, but to document a complete, reproducible workflow for working with a small heritage-image dataset: metadata construction, leakage-aware splitting, manual annotation, transfer learning, fine-tuning, evaluation, and critical analysis of model limitations.

## Project overview

| Task | Model | Goal | Main result |
| --- | --- | --- | --- |
| Building classification | ResNet18 | Classify churches and chapels | 94.12% test accuracy after full fine-tuning |
| Facade anomaly exploration | ViT-MAE | Reconstruct facade images and inspect reconstruction-error maps | Training loss decreased from approximately 0.28 to 0.14; background complexity was often more influential than deterioration |
| Component detection | YOLOv8 | Detect windows, doors, towers, and frontons | Precision 0.80, recall 0.65, mAP@50 0.74, mAP@50-95 0.53 |

## Dataset

[ImageOP](https://data.mendeley.com/datasets/hdz96zts8j/1) is a public dataset of religious buildings in the UNESCO World Heritage city of Ouro Preto, Brazil. The complete dataset contains 1,613 facade images from 32 religious buildings across five categories: Church, Door, Window, Tower, and Fronton. It was published by Andre Luiz Carvalho Ottoni and Lara Toledo Cordeiro Ottoni under a CC BY 4.0 licence.

This project uses the **Church subset**, which contains 353 images. The images were manually enriched with project-specific metadata and divided into church and chapel types.

| Dataset characteristic | Count |
| --- | ---: |
| Images | 353 |
| Identified monuments | 32 |
| Church images | 245 |
| Chapel images | 108 |
| Frontal / oblique / partial / rotated views | 71 / 156 / 90 / 36 |
| Good / usable / bad image quality | 208 / 121 / 24 |

Four images could not be assigned confidently to an individual monument. Their monument fields remain empty in the metadata instead of treating them as a single unknown building.

### Leakage-aware split

Many images show the same monument from slightly different viewpoints. A random image-level split could therefore place near-duplicate views of one building in both training and test sets and inflate performance. To prevent this, the classification and detection experiments use a stratified **monument-level split**:

| Partition | Monuments | Images |
| --- | ---: | ---: |
| Train | 22 | 261 |
| Validation | 5 | 41 |
| Test | 5 | 51 |

All images belonging to an identified monument remain in a single partition.

### Added project data

The repository includes:

- `data/metadata.csv`: image dimensions, monument identity, building type, view type, quality assessment, classification split, and MAE selection fields;
- `data/object_detection/labels/`: manually created YOLO-format bounding-box annotations for windows, doors, towers, and frontons;
- `data/object_detection/church.yaml`: YOLO dataset configuration.

The original ImageOP images are not redistributed in this repository. Download them from the [official Mendeley Data record](https://doi.org/10.17632/hdz96zts8j.1).

## Experiments and results

### 1. Church and chapel classification

A pretrained ResNet18 was evaluated under three transfer-learning settings:

1. fixed feature extraction with only the final classification layer trained;
2. full-network fine-tuning;
3. four-fold monument-level cross-validation.

| Experiment | Result |
| --- | ---: |
| Fixed feature extractor | 82.35% test accuracy |
| Full fine-tuning | 94.12% test accuracy |
| Four-fold cross-validation | 89.61% +/- 9.87% mean accuracy |

Full fine-tuning particularly improved the minority chapel class: chapel recall increased from 0.47 to 0.80. The variation between cross-validation folds reflects the small number of monuments and differences in their visual complexity.

### 2. Masked Autoencoder facade exploration

A pretrained Hugging Face ViT-MAE was fine-tuned on facade images, using reconstruction error as a qualitative anomaly indicator. Images dominated by distant views, occlusion, complex backgrounds, or poor quality were excluded. Of the 353 images, 269 were retained; 32 images from four monuments formed an unseen test set and 237 were used for fine-tuning.

The reconstruction loss decreased from approximately 0.28 to 0.14. The model preserved overall building geometry but blurred fine details under a masking ratio of 0.75. Reconstruction-error maps frequently responded more strongly to trees, vegetation, power lines, occlusion, and image scale than to genuine facade deterioration. The experiment therefore treats MAE output as exploratory rather than as a validated damage detector.

### 3. Architectural component detection

A pretrained YOLOv8 baseline recognised only generic COCO objects and none of the four heritage components. The model was then fine-tuned on 110 manually annotated training images, while the complete 41-image validation and 51-image test sets were retained.

| Metric | Overall |
| --- | ---: |
| Precision | 0.80 |
| Recall | 0.65 |
| mAP@50 | 0.74 |
| mAP@50-95 | 0.53 |

| Component | mAP@50 |
| --- | ---: |
| Tower | 0.93 |
| Door | 0.86 |
| Window | approximately 0.58 |
| Fronton | approximately 0.58 |

Towers and doors have comparatively distinctive shapes and consistent boundaries. Windows vary substantially in scale and perspective, while the decorative outlines of frontons make bounding-box annotation more subjective.

## Repository structure

```text
ImageOP-heritage-computer-vision/
├── data/
│   ├── metadata.csv
│   ├── raw/
│   │   └── images/                 # local only; ignored by Git
│   └── object_detection/
│       ├── church.yaml
│       ├── images/                 # local only; ignored by Git
│       │   ├── train_part1/
│       │   ├── val/
│       │   └── test/
│       └── labels/
│           ├── train_part1/
│           ├── val/
│           └── test/
├── notebooks/
│   ├── 01_building_classification.ipynb
│   ├── 02_mae_anomaly_detection.ipynb
│   └── 03_yolov8_component_detection.ipynb
├── outputs/                         # generated locally; ignored by Git
└── README.md
```

## Data setup

1. Download ImageOP Version 1 from [Mendeley Data](https://data.mendeley.com/datasets/hdz96zts8j/1).
2. Extract the 353 images in the Church subset.
3. Place all Church images in:

   ```text
   data/raw/images/
   ```

4. Ensure that image filenames match the `filename` column in `data/metadata.csv`.
5. To run the YOLO notebook, place copies of the relevant images into the predefined partitions:

   ```text
   data/object_detection/images/train_part1/
   data/object_detection/images/val/
   data/object_detection/images/test/
   ```

   Each image must have a matching annotation file with the same stem in the corresponding `labels/` directory.

The notebooks check the expected folders and report missing images or image-label mismatches before training. Raw images, model checkpoints, and generated outputs are excluded from version control.

## Installation

Python 3.10 or later is recommended. The main dependencies are:

```text
torch
torchvision
numpy
pandas
Pillow
matplotlib
scikit-learn
datasets
transformers
accelerate
ultralytics
PyYAML
jupyter
```

Create and activate a virtual environment, install the dependencies, then launch Jupyter from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision numpy pandas Pillow matplotlib scikit-learn \
  datasets transformers accelerate ultralytics PyYAML jupyter
jupyter notebook
```

GPU acceleration is strongly recommended for MAE and YOLO fine-tuning.

## Running the notebooks

Run the notebooks in numerical order:

1. `01_building_classification.ipynb` - metadata validation, ResNet18 transfer learning, and monument-level cross-validation;
2. `02_mae_anomaly_detection.ipynb` - MAE data selection, fine-tuning, reconstruction, and qualitative error maps;
3. `03_yolov8_component_detection.ipynb` - YOLO dataset validation, baseline evaluation, fine-tuning, and test evaluation.

The notebooks use repository-relative paths. Run them from the `notebooks/` directory or preserve the repository structure shown above.

## Limitations and future work

- The dataset contains only 32 monuments and is imbalanced at both image and monument level.
- View type and image-quality fields were assigned manually and may contain subjective bias.
- MAE reconstruction error is sensitive to scene complexity and should not be interpreted directly as structural damage.
- The YOLO proof of concept uses only 110 of the 261 available training images.
- Bounding boxes are an imperfect representation for architectural elements with irregular boundaries.

Future work could add Grad-CAM analysis for classification, extend the task to 32-class monument identification, annotate the remaining YOLO training images, measure inter-annotator agreement, and explore polygon-based or semantic segmentation with models such as SAM.

## Citation

If you use the original dataset, cite its dataset record and accompanying paper:

```bibtex
@dataset{ottoni2024imageop_dataset,
  author    = {Ottoni, Andre Luiz Carvalho and Ottoni, Lara Toledo Cordeiro},
  title     = {ImageOP},
  year      = {2024},
  publisher = {Mendeley Data},
  version   = {1},
  doi       = {10.17632/hdz96zts8j.1}
}

@article{ottoni2024imageop,
  author  = {Ottoni, Andre Luiz Carvalho and Ottoni, Lara Toledo Cordeiro},
  title   = {ImageOP: The Image Dataset with Religious Buildings in the World Heritage Town of Ouro Preto for Deep Learning Classification},
  journal = {Heritage},
  volume  = {7},
  number  = {11},
  pages   = {6499--6525},
  year    = {2024},
  doi     = {10.3390/heritage7110302}
}
```

## Acknowledgements

The original ImageOP dataset was created by Andre Luiz Carvalho Ottoni and Lara Toledo Cordeiro Ottoni. This repository adds project-specific metadata, monument-level experimental splits, and manual architectural-component annotations for educational and research exploration.
