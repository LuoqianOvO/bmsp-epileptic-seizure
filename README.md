# BMSP Epileptic Seizure Recognition

Biomedical Signal Processing (BMSP) course project.

This repository implements epileptic EEG segment classification in MATLAB using:
- baseline time-domain Random Forest
- extended time-domain, frequency-domain and wavelet features
- binary seizure vs non-seizure classification
- original five-class classification

> Important: this is a segment-level experiment, not a clinical patient-level detection system.

## Dataset

Kaggle dataset:
https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition

- `data.csv` contains 11,500 rows and 179 columns.
- `X1 ... X178`: 178 signal samples per segment.
- `y`: original label from 1 to 5.
- Label `1` is seizure.
- Labels `2,3,4,5` are treated as non-seizure in the binary task.
- Class counts for labels `1,2,3,4,5`: 2300 each.

The original long EEG recordings were split into shorter segments before constructing the CSV. The present split is a stratified random split at the segment level. It is **not** a subject-independent train/test split. Therefore, the reported performance should not be interpreted as generalization to unseen patients.

The CSV does not explicitly state the sampling rate. Frequency-band features in this project use an assumed sampling rate of `fs = 178 Hz`, so spectral results are exploratory.

## Environment

- MATLAB R2021a or later recommended
- Statistics and Machine Learning Toolbox
- Wavelet Toolbox

Place `data.csv` in the same folder as the MATLAB scripts. Do not upload `data.csv` to GitHub.

## Repository Files

- `check_data.m`: quick data inspection
- `seizure_main.m`: baseline binary experiment
- `seizure_extended.m`: extended feature and classifier experiment
- `results.txt`: baseline results
- `results_extended.txt`: extended results
- `features_extracted.csv`: extracted 31 features
- `confusion_matrix.png`: baseline confusion matrix
- `waveform_compare.png`: example waveform comparison
- `feature_importance.png`: baseline Random Forest feature importance

## How to Run

### Baseline

```matlab
seizure_main
```

### Extended experiment

```matlab
seizure_extended
```

The random seed is fixed with:

```matlab
rng(42);
```

This makes the reported stratified hold-out split and Random Forest training reproducible.

## Baseline Method

The baseline script:
1. removes the non-numeric ID column
2. defines binary labels: `y == 1`
3. performs a stratified 80/20 hold-out split
4. extracts six time-domain features:
   - Mean
   - Variance
   - Kurtosis
   - Maximum
   - Minimum
   - RMS
5. standardizes features using training-set statistics only
6. trains a 200-tree Random Forest with equal class priors
7. evaluates Accuracy, Precision, Recall, F1 and the confusion matrix

### Baseline Results

- Accuracy: 0.95957
- Seizure Precision: 0.84952
- Seizure Recall: 0.96957
- Seizure F1-score: 0.90558

Confusion matrix, rows = true class, columns = predicted class:

```text
1761    79
14      446
```

The baseline achieved high seizure recall, but produced 79 false positives.

## Extended Features

The extended experiment uses 31 features.

### Time Domain: 12

- Mean
- Variance
- Standard deviation
- Kurtosis
- Skewness
- Maximum
- Minimum
- RMS
- Peak-to-peak
- Zero crossing
- Line length
- Entropy

### Frequency Domain: 11

Under the assumed `fs = 178 Hz`:
- Total power
- Delta power and ratio
- Theta power and ratio
- Alpha power and ratio
- Beta power and ratio
- Spectral centroid
- Spectral entropy

### Wavelet: 8

Using `db4` with three decomposition levels:
- Approximation energy and entropy
- Detail 1 energy and entropy
- Detail 2 energy and entropy
- Detail 3 energy and entropy

Feature sets compared:
- `Time`: 12 features
- `TimeFreq`: 23 features
- `All`: 31 features

## Experimental Setup

- Binary task: label `1` versus labels `2,3,4,5`
- Five-class task: original labels `1,2,3,4,5`
- Stratified 80/20 hold-out split
- Training set: 9200 segments
- Test set: 2300 segments
- Binary classifiers:
  - Random Forest with equal priors
  - RBF-SVM with fixed `C = 1` and `gamma = 1/p`
- Five-class classifiers:
  - Random Forest with equal priors
  - one-vs-one ECOC RBF-SVM
- Standardization parameters are estimated from the training set only.
- The test set is used only for final evaluation.

## Extended Binary Results

| Feature Set | Model | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Time | RF | 0.97609 | 0.90909 | 0.97826 | 0.94241 | 1795 | 45 | 10 | 450 |
| Time | RBF-SVM | 0.96261 | 0.85551 | 0.97826 | 0.91278 | 1764 | 76 | 10 | 450 |
| TimeFreq | RF | 0.98957 | 0.96383 | 0.98478 | 0.97419 | 1823 | 17 | 7 | 453 |
| TimeFreq | RBF-SVM | 0.98000 | 0.91400 | 0.99348 | 0.95208 | 1797 | 43 | 3 | 457 |
| All | RF | **0.98957** | **0.95992** | 0.98913 | **0.97430** | 1821 | 19 | 5 | 455 |
| All | RBF-SVM | 0.98348 | 0.92713 | **0.99565** | 0.96017 | 1804 | 36 | 2 | 458 |

Best overall binary F1:
- Random Forest using all features
- F1 = 0.97430
- only 5 seizure segments missed

Highest binary recall:
- RBF-SVM using all features
- Recall = 0.99565
- only 2 seizure segments missed
- however, it produced 36 false positives

## Extended Five-Class Results

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Random Forest, All | **0.80739** | **0.80672** | 0.80672 |
| RBF-SVM, All | 0.74957 | 0.74791 | 0.74791 |

### Random Forest per-class F1

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| 1 | 0.94904 | 0.97174 | **0.96026** |
| 2 | 0.71560 | 0.67826 | 0.69643 |
| 3 | 0.72414 | 0.73043 | 0.72727 |
| 4 | 0.86591 | 0.82826 | 0.84667 |
| 5 | 0.77914 | 0.82826 | 0.80295 |

Random Forest confusion matrix, rows = true class, columns = predicted class `[1 2 3 4 5]`:

```text
447   10    1    2    0
 21  312   93    3   25
  3   97  336    7   17
  0    5    8  381   66
  0   12   20   47  381
```

### RBF-SVM per-class F1

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| 1 | 0.95279 | 0.96522 | **0.95896** |
| 2 | 0.66667 | 0.50870 | 0.57707 |
| 3 | 0.59720 | 0.74130 | 0.66149 |
| 4 | 0.84804 | 0.75217 | 0.79724 |
| 5 | 0.71230 | 0.78043 | 0.74481 |

RBF-SVM confusion matrix:

```text
444   12    1    3    0
 19  234  174    9   24
  2   87  341    9   21
  1    4    9  346  100
  0   14   46   41  359
```

## Discussion

- Adding frequency and wavelet information substantially improved binary performance over the six-feature baseline.
- The full-feature Random Forest gave the best balance between seizure recall and false alarms.
- The full-feature RBF-SVM achieved the highest seizure recall, but with lower precision.
- Five-class classification was more difficult, mainly because classes 2/3 and 4/5 were frequently confused.
- Class 1, corresponding to seizure, remained the easiest class and achieved the highest F1 in both models.
- The reported SVM results use fixed hyperparameters and were not tuned on the test set.

## Limitations

- Segment-level random splitting may allow highly similar segments from the same original recording to appear in both training and testing sets.
- No subject-independent evaluation was performed.
- No external validation dataset was used.
- The assumed sampling rate may affect frequency-band interpretation.
- Results should not be presented as evidence of clinical diagnostic performance.
- Future work should use subject-independent validation, cross-validation and training-only hyperparameter tuning.

## Outputs

- `results.txt`: baseline numerical results
- `results_extended.txt`: extended experiment metrics
- `features_extracted.csv`: extracted feature table with labels
- baseline confusion matrix and figures
