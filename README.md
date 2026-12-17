# Early Detection of Diabetic Macular Edema (DME) from OCT Retinal Images Using CNN

**Author:** Abbassi Bocha · **Course:** Advanced AI · **Supervisor:** Prof. Ali GÜNEŞ

## Overview
4-class classification of OCT B-scans (CNV, DME, DRUSEN, NORMAL) from the Kermany OCT2017 dataset, with DME detection as the main goal.
OCT2017 has no severity labels, so the project does DME **detection**, not severity grading.

- Models: DenseNet121 and EfficientNetB3 (ImageNet-pretrained, fine-tuned in 2 stages)
- Focal loss with class weights, 5-fold cross-validation, ensemble of the 5 fold models
- **Patient-level split** (`StratifiedGroupKFold`) to avoid train/test leakage
- Grad-CAM heatmaps for interpretation
- Sample: 4,000 images from 2,472 patients (test: 801 images / 495 patients)

## Results (test set, DenseNet121 ensemble)
| Metric | Value |
|---|---|
| Accuracy | 0.930 |
| Balanced accuracy | 0.888 |
| Macro F1 | 0.894 |
| Macro AUC | 0.981 |
| DME sensitivity | 0.903 (93/103) |
| DME specificity | 0.987 |

Weakest class: DRUSEN (sensitivity 0.739). Limits: single split, small sample, no focal-vs-cross-entropy ablation, CIs treat images as independent. Details in the report.

![confusion](fig_confusion.png)
![gradcam](fig_gradcam_correct.png)

## Files
- `DME_OCT_Jupyter.ipynb` – code used for the reported results (local Jupyter)
- `DME_OCT_Detection.ipynb` – Google Colab version
- `DME_OCT_Presentation.pptx` – presentation (speech in the speaker notes)
- `results_summary.txt`, `cv_per_fold.csv`, `split.csv` – metrics, per-fold results, patient-level split
- `fig_*.png` – figures (samples, training curves, confusion matrix, Grad-CAM)
- `requirements.txt` – Python packages

## Run
```bash
pip install -r requirements.txt
jupyter notebook DME_OCT_Jupyter.ipynb
```
Set `QUICK_TEST = True` for a short test, `False` for the real run. The data is downloaded with `kagglehub` (`paultimothymooney/kermany2018`; a Kaggle account may be required). Training is resumable: finished folds are skipped on restart.

## Data and license
Dataset: Kermany et al., *Cell* 2018 (CC BY 4.0). Not included in this repository.
