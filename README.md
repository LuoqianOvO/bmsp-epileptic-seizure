# BMSP Epileptic Seizure Recognition

## Project Overview

This project uses the Kaggle dataset `harunshimanto/epileptic-seizure-recognition`. Each row is a preprocessed EEG segment with 178 signal columns and one label. Label 1 is seizure. Labels 2 to 5 are non-seizure.

The dataset contains 11,500 segments: 2,300 seizure segments and 9,200 non-seizure segments. The original recordings were divided into short segments before this dataset was created. Therefore, all results are segment-level results from random splits. They are not subject-independent or patient-level clinical results.

## Research Question

Can preprocessed EEG segments be classified as seizure or non-seizure using a simple time-domain feature baseline and engineered time, frequency, and wavelet features?

The secondary question is how well the five original classes can be distinguished.

## Workflow

1. Load and understand the dataset.
2. Check dimensions, missing values, and class labels.
3. Build a Random Forest baseline using six simple time-domain features.
4. Extract time, frequency, and wavelet features.
5. Compare Random Forest and RBF-SVM models.
6. Perform five-class classification as an additional analysis.
7. Use a locked test set, inner cross-validation, and stratified five-fold validation to evaluate model performance.

## Dataset Note

The CSV does not provide the sampling rate. The frequency and wavelet calculations use an assumed sampling rate of 178 Hz. These results should therefore be described as exploratory.

The CSV file is not included in this repository. Download it from Kaggle and place it in the project folder before running the code.

## Repository Files

- `check_data.m`: Data dimensions, labels, and missing-value checks.
- `seizure_main.m`: Baseline Random Forest using six simple time-domain features.
- `confusion_matrix.png`: Baseline binary confusion matrix.
- `waveform_compare.png`: Example seizure and non-seizure waveforms.
- `feature_importance.png`: Baseline Random Forest feature importance.
- `results.txt`: Baseline metrics and confusion matrix.
- `seizure_extended.m`: Time, frequency, and wavelet feature experiments.
- `results_extended.txt`: Extended model performance.
- `features_extracted.csv`: Extracted features and labels; included.
- `seizure_cv_tuned.m`: Locked test set, SVM tuning, and stratified five-fold validation.
- `results_cv_tuned.txt`: Best parameters, locked-test results, and cross-validation summary.

## Requirements

- MATLAB
- Statistics and Machine Learning Toolbox
- Wavelet Toolbox

## How to Run

### 1. Prepare the Dataset

Download the CSV file from Kaggle:

[https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition)

Rename the downloaded file to `data.csv`. The file should contain 11,500 rows, 178 signal columns, and one label column.

Place `data.csv` in the same folder as the MATLAB scripts. The final folder should contain `data.csv`, `check_data.m`, `seizure_main.m`, `seizure_extended.m`, `seizure_cv_tuned.m`, and the supporting result files.

The dataset is not included in the GitHub repository because of its size.

### 2. Open MATLAB

Open MATLAB and change the current working folder to the project folder. In the MATLAB Command Window, use the `cd` command if needed:

```matlab
cd('C:/path/to/bmsp-epileptic-seizure')
```

Replace `C:/path/to/bmsp-epileptic-seizure` with the actual folder path.

### 3. Check the Data

Run `check_data.m` first. It checks the data dimensions, missing values, and class labels.

```matlab
check_data
```

The expected dataset size is 11,500 by 179, where the first 178 columns are signal values and the final column is the label. The binary task uses label 1 as seizure and labels 2 to 5 as non-seizure.

### 4. Run the Baseline Model

Run `seizure_main.m` to train the six-feature Random Forest baseline.

```matlab
seizure_main
```

This script extracts mean, variance, kurtosis, maximum, minimum, and RMS from each segment, trains a Random Forest with 200 trees and equal class priors, and saves the baseline metrics and confusion matrix in `results.txt`. It also generates the baseline figures.

### 5. Run the Extended Feature Experiments

Run `seizure_extended.m` to extract time-domain, frequency-domain, and wavelet features and compare the extended Random Forest and RBF-SVM models.

```matlab
seizure_extended
```

The extracted features are saved in `features_extracted.csv`. The extended metrics and confusion matrices are saved in `results_extended.txt`.

### 6. Run Cross-Validation and SVM Tuning

Run `seizure_cv_tuned.m` to perform the locked-test evaluation, inner stratified five-fold SVM tuning, and complete stratified five-fold comparison.

```matlab
seizure_cv_tuned
```

The best `C` and `gamma` values, locked-test metrics, and cross-validation summary are saved in `results_cv_tuned.txt`.

### 7. Run All Scripts in One Command

After `data.csv` is placed in the project folder, all scripts can be run in order with:

```matlab
check_data, seizure_main, seizure_extended, seizure_cv_tuned
```

### 8. Expected Outputs

The scripts generate or update the following files:

- `results.txt`: Baseline metrics and confusion matrix.
- `confusion_matrix.png`: Baseline confusion matrix.
- `waveform_compare.png`: Example seizure and non-seizure waveforms.
- `feature_importance.png`: Baseline feature importance.
- `features_extracted.csv`: Extracted features and labels.
- `results_extended.txt`: Extended model results.
- `results_cv_tuned.txt`: Tuned SVM and cross-validation results.

### 9. Common Issues

- If MATLAB cannot find `data.csv`, confirm that the current working folder contains the file and that its name is exactly `data.csv`.
- If a toolbox is missing, install the Statistics and Machine Learning Toolbox and Wavelet Toolbox through MATLAB Add-Ons.
- If a different MATLAB or toolbox version produces slightly different numbers, keep the random seed and model settings unchanged and compare the overall trend rather than expecting identical decimal values.
- The frequency and wavelet calculations use an assumed sampling rate of 178 Hz because the CSV does not provide the actual sampling rate.
- If MATLAB reports that a function is already declared in this scope, search for duplicate local function definitions and keep only one complete function with a matching `end`.
- If a table row name cannot be accessed directly, use `Properties.RowNames` instead of `RowNames`.

## Baseline Result

The baseline Random Forest uses six simple time-domain features, equal class priors, 200 trees, and a fixed random seed of 42.

| Metric | Value |
|---|---:|
| Accuracy | 0.95957 |
| Precision | 0.84952 |
| Recall | 0.96957 |
| F1-score | 0.90558 |
| TN | 1761 |
| FP | 79 |
| FN | 14 |
| TP | 446 |

## Extended Binary Results

The extended feature set contains 12 time-domain features, 11 frequency-domain features, and 8 wavelet features.

| Model | Feature set | Accuracy | Precision | Recall | F1-score | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | Time | 0.97609 | 0.90909 | 0.97826 | 0.94241 | 1795 | 45 | 10 | 450 |
| RBF-SVM | Time | 0.96261 | 0.85551 | 0.97826 | 0.91278 | 1764 | 76 | 10 | 450 |
| Random Forest | TimeFreq | 0.98957 | 0.96383 | 0.98478 | 0.97419 | 1823 | 17 | 7 | 453 |
| RBF-SVM | TimeFreq | 0.98000 | 0.91400 | 0.99348 | 0.95208 | 1797 | 43 | 3 | 457 |
| Random Forest | All | 0.98957 | 0.95992 | 0.98913 | 0.97430 | 1821 | 19 | 5 | 455 |
| RBF-SVM | All | 0.98348 | 0.92713 | 0.99565 | 0.96017 | 1804 | 36 | 2 | 458 |

The full-feature Random Forest achieves the highest binary F1-score of 0.97430. The fixed full-feature RBF-SVM has the highest recall of 0.99565, but it also produces more false positives.

## Five-Class Result

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Random Forest | 0.80739 | 0.80672 | 0.80672 |
| RBF-SVM | 0.74957 | 0.74791 | 0.74791 |

The seizure class performs best. Most errors occur between adjacent non-seizure classes. Five-class recognition is therefore more difficult than binary seizure recognition.

## Tuned and Locked Test Result

An 80/20 split creates a locked test set. The remaining training pool is used for inner stratified five-fold parameter tuning. The final model is evaluated only once on the locked test set.

- Best `C`: 100
- Best `gamma`: 0.01
- Inner cross-validation F1-score: 0.969913
- Accuracy: 0.988696
- Precision: 0.959746
- Recall: 0.984783
- F1-score: 0.972103
- TN: 1821
- FP: 19
- FN: 7
- TP: 453

In the complete stratified five-fold comparison:

| Model | Mean F1-score ± standard deviation |
|---|---:|
| Random Forest | 0.971664 ± 0.009771 |
| Fixed SVM | 0.961927 ± 0.009749 |
| Tuned SVM | 0.970973 ± 0.010184 |

The Random Forest has a slightly higher mean F1-score than the tuned SVM, but the difference is small. The tuned SVM also gives strong and stable performance.

## Conclusion

Engineered time, frequency, and wavelet features substantially improve seizure-segment recognition over the simple six-feature baseline. The full-feature Random Forest and the tuned SVM both achieve F1-scores above 0.97. This answers the main research question positively for segment-level classification.

The results do not prove clinical performance. The random segment-level split may place related segments from the same original recording in both training and testing sets. Future evaluation should use subject-independent splits, external data, and validation at the original recording or patient level.

## Reproducibility

The main scripts use fixed random seeds. Standardization and model selection are performed using training data only. The locked test set is not used for feature selection or hyperparameter tuning.

## References

- Dataset: `harunshimanto/epileptic-seizure-recognition`, Kaggle.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5-32.
- Cortes, C., and Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20, 273-297.
