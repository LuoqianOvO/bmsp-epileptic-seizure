# BMSP Epileptic Seizure Recognition

Course project for Biomedical Signal Processing (BMSP).

## Dataset
Kaggle: https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition

Download the CSV as `data.csv` and place it in the same folder as `seizure_main.m`.
The CSV is not uploaded to GitHub.

## Environment
- MATLAB R2021a or newer
- Statistics and Machine Learning Toolbox

## How to run
1. Download the dataset and rename it to `data.csv`.
2. Put `data.csv` and `seizure_main.m` in the same folder.
3. Open `seizure_main.m` in MATLAB.
4. Click **Run**.

## Method
- Binary classification: seizure (`y == 1`) vs non-seizure (`y = 2,3,4,5`)
- Stratified 80/20 train-test split
- Six time-domain features: Mean, Variance, Kurtosis, Maximum, Minimum, RMS
- Standardization using training-set statistics only
- Random Forest with 200 trees and equal class prior

## Results
- Accuracy: 0.95957
- Seizure Precision: 0.84952
- Seizure Recall: 0.96957
- Seizure F1-score: 0.90558

Confusion matrix:
- TN = 1761
- FP = 79
- FN = 14
- TP = 446

## Outputs
- confusion_matrix.png
- waveform_compare.png
- feature_importance.png

## Reproducibility
Random seed: `rng(42)`

## Note
This is a segment-level random split, not a subject-independent evaluation.
Therefore, the results do not represent clinical patient-level performance.
