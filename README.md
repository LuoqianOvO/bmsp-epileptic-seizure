# BMSP Epileptic Seizure Recognition

Biomedical Signal Processing (BMSP) individual project.

## Project overview
This project performs binary epileptic seizure recognition on the Kaggle dataset:

harunshimanto/epileptic-seizure-recognition

https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition

Each CSV row is a preprocessed EEG segment. The column y == 1 denotes a seizure segment, while y = 2, 3, 4, 5 are treated as non-seizure.

This is a segment-level random-split experiment. It is not a subject-independent evaluation and must not be interpreted as clinical patient-level seizure detection.

## Dataset notes
- 11,500 segments in total
- 178 signal columns: X1 through X178
- Labels: 1, 2, 3, 4, 5, with 2,300 segments per class
- Binary positive class: y == 1 (2,300 seizure segments)
- Binary negative class: y != 1 (9,200 non-seizure segments)
- The first column may appear as Unnamed after export and is removed
- The original recording was divided into approximately one-second segments

The dataset does not provide the sampling rate. Frequency-domain and wavelet experiments therefore assume fs = 178 Hz; these results should be described as exploratory.

## Environment
- MATLAB
- Statistics and Machine Learning Toolbox
- Wavelet Toolbox
- Random seed: rng(42)

Place the scripts and data.csv in the same local folder. Do not upload data.csv to GitHub.

## Repository files
### Core baseline
- check_data.m: Data dimensions, labels, and missing-value checks.
- seizure_main.m: Baseline Random Forest using 178 raw values.
- confusion_matrix.png: Baseline binary confusion matrix.
- waveform_compare.png: Example seizure and non-seizure waveforms.
- feature_importance.png: Baseline Random Forest feature importance.
- results.txt: Baseline metrics and confusion matrix.

### Extended feature experiments
- seizure_extended.m: Time, frequency, and wavelet feature experiments.
- results_extended.txt: Extended model performance.
- features_extracted.csv: Extracted features and labels; optional.

### Cross-validation and tuned SVM
- seizure_cv_tuned.m: Locked test set, SVM tuning, and stratified five-fold validation.
- results_cv_tuned.txt: Best parameters, locked-test results, and cross-validation summary.

## How to run
1. Download the dataset and rename the CSV to data.csv.
2. Put data.csv in the same folder as the MATLAB scripts.
3. Run:

check_data
seizure_main
seizure_extended
seizure_cv_tuned

## Baseline method
The baseline uses all 178 raw values as features and trains a balanced Random Forest with 200 trees.

Baseline split: stratified 80% training / 20% testing.

Baseline result:

| Metric | Value |
|---|---:|
| Accuracy | 0.95957 |
| Seizure Precision | 0.84952 |
| Recall | 0.96957 |
| F1 | 0.90558 |

Confusion matrix, rows = true, columns = predicted:

1761   79
  14  446

TN = 1761, FP = 79, FN = 14, TP = 446

## Extended features
A total of 31 features are extracted:

- 12 time-domain features: Mean, Variance, Std, Kurtosis, Skewness, Maximum, Minimum, RMS, Peak-to-Peak, Zero Crossing, Line Length, Entropy
- 11 frequency-domain features: Total Power, Delta/Theta/Alpha/Beta power and ratios, Spectral Centroid, Spectral Entropy
- 8 wavelet features: Approximation and D1-D3 energy and entropy using db4 at level 3

Feature sets compared:
- Time
- Time + Frequency
- All (Time + Frequency + Wavelet)

### Binary extended results
Single stratified 80/20 split:

| Features | Model | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Time | RF | 0.97609 | 0.90909 | 0.97826 | 0.94241 |
| Time | RBF-SVM | 0.96261 | 0.85551 | 0.97826 | 0.91278 |
| TimeFreq | RF | 0.98957 | 0.96383 | 0.98478 | 0.97419 |
| TimeFreq | RBF-SVM | 0.98000 | 0.91400 | 0.99348 | 0.95208 |
| All | RF | 0.98957 | 0.95992 | 0.98913 | 0.97430 |
| All | RBF-SVM | 0.98348 | 0.92713 | 0.99565 | 0.96017 |

The All-feature RF achieves the highest F1. The All-feature SVM has the highest recall but more false positives.

### Five-class results
All-feature models:

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| RF | 0.80739 | 0.80672 | 0.80672 |
| RBF-SVM | 0.74957 | 0.74791 | 0.74791 |

RF per-class F1:

| Class | F1 |
|---|---:|
| Class 1 | 0.96026 |
| Class 2 | 0.69643 |
| Class 3 | 0.72727 |
| Class 4 | 0.84667 |
| Class 5 | 0.80295 |

The strongest confusion occurs between Classes 2 and 3 and between Classes 4 and 5. The seizure class, Class 1, is recognized most accurately.

## Cross-validation and tuned SVM
A locked 20% final test set is separated first. The remaining 80% training pool is used for hyperparameter selection.

Inside the training pool, stratified five-fold cross-validation searches:

C = [0.1, 1, 10, 100]
gamma = [1e-3, 1e-2, 1e-1]

The selection metric is F1. Standardization parameters are estimated only from each inner training fold. After selecting the parameters, the SVM is retrained on the full training pool and evaluated on the locked test set only once.

Selected parameters:

C = 100
gamma = 0.01
Inner CV best F1 = 0.969913

### Tuned SVM on locked final test
2,300 segments:

| Metric | Value |
|---|---:|
| Accuracy | 0.988696 |
| Precision | 0.959746 |
| Recall | 0.984783 |
| F1 | 0.972103 |

TN = 1821, FP = 19, FN = 7, TP = 453

### Full stratified five-fold comparison
Mean ± standard deviation:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.988522 ± 0.004016 | 0.961026 ± 0.014896 | 0.982609 ± 0.006700 | 0.971664 ± 0.009771 |
| Fixed SVM | 0.984261 ± 0.004197 | 0.933631 ± 0.018204 | 0.992174 ± 0.005874 | 0.961927 ± 0.009749 |
| Tuned SVM | 0.988261 ± 0.004170 | 0.961349 ± 0.014131 | 0.980870 ± 0.009771 | 0.970973 ± 0.010184 |

The tuned SVM reaches F1 = 0.972103 on the locked test set, close to the All-feature RF result of 0.97430. Across the full five-fold comparison, RF has a slightly higher mean F1 than tuned SVM: 0.971664 versus 0.970973.

The fixed SVM has the highest mean recall but lower precision, indicating more false positives.

## Leakage-control summary
- The final 20% test set is locked before SVM tuning.
- Hyperparameter selection uses only the 80% training pool.
- Standardization mean and standard deviation are estimated within each training fold.
- The final tuned model is evaluated only once on the locked test set.
- The complete five-fold experiment retrains each model from scratch in every fold.

## Discussion
Time-frequency and wavelet features substantially improve performance over the raw-value baseline. RF provides the most stable overall F1, while SVM tuning improves precision and maintains high recall.

The tuned SVM and RF results are very close, so neither model should be described as decisively superior based only on these segment-level splits.

## Limitations
- Segments are randomly divided rather than separated by subject.
- Segments from the same original recording may appear in both training and testing sets.
- No external dataset validation is performed.
- fs = 178 Hz is an assumption rather than metadata supplied by the dataset.
- Results are not suitable for clinical deployment or patient-level diagnostic claims.
- MLP and 1D-CNN are optional extensions and are not required for the completed experiments.

## References
- Kaggle dataset: harunshimanto/epileptic-seizure-recognition
- MATLAB Statistics and Machine Learning Toolbox documentation
- MATLAB Wavelet Toolbox documentation
