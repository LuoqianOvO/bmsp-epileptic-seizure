# BMSP Epileptic Seizure Recognition

## Project overview
This project builds a reproducible pipeline for EEG seizure recognition. The dataset contains 11,500 preprocessed EEG segments. Each segment has 178 signal values. Label 1 indicates seizure, and labels 2 to 5 indicate non-seizure.

## Research question
Can preprocessed EEG segments be classified as seizure or non-seizure using raw-signal baseline models and engineered time, frequency, and wavelet features?

The secondary question is how well the five original classes can be distinguished.

## Pipeline
Data understanding, label construction, feature extraction, classification, evaluation, and result comparison.

This study uses segment-level random splits. It is not a subject-independent or patient-level clinical validation. The sampling rate is not provided in the dataset. Frequency and wavelet experiments use an exploratory assumption of fs = 178 Hz.

## Dataset
Kaggle dataset: harunshimanto/epileptic-seizure-recognition

Binary labels are constructed as follows:

- y = 1 becomes seizure.
- y = 2, 3, 4, or 5 becomes non-seizure.

The binary dataset contains 2,300 seizure segments and 9,200 non-seizure segments. The five-class analysis retains the original labels.

The CSV file is not included in the repository because of its size. Place the downloaded file in the project folder before running the code.

## Environment
- MATLAB
- Statistics and Machine Learning Toolbox
- Wavelet Toolbox

## How to run
1. Download the dataset.
2. Rename the CSV file to data.csv.
3. Place it in the project folder.
4. Run check_data.m.
5. Run seizure_main.m.
6. Run seizure_extended.m.
7. Run seizure_cv_tuned.m.

## Repository files
- check_data.m: Data dimensions, labels, and missing-value checks.
- seizure_main.m: Baseline Random Forest using 178 raw values.
- confusion_matrix.png: Baseline binary confusion matrix.
- waveform_compare.png: Example seizure and non-seizure waveforms.
- feature_importance.png: Baseline Random Forest feature importance.
- results.txt: Baseline metrics and confusion matrix.
- seizure_extended.m: Time, frequency, and wavelet feature experiments.
- results_extended.txt: Extended model performance.
- features_extracted.csv: Extracted features and labels; optional.
- seizure_cv_tuned.m: Locked test set, SVM tuning, and stratified five-fold validation.
- results_cv_tuned.txt: Best parameters, locked-test results, and cross-validation summary.

## Methods
The baseline model is a balanced Random Forest using 178 raw values.

The extended models use 31 engineered features:

- 12 time-domain features.
- 11 frequency-domain features.
- 8 db4 three-level wavelet features.

The extended models compare Random Forest and RBF-SVM using time-only, time-frequency, and all-feature sets.

For tuned SVM, the data are divided into an 80 percent training pool and a 20 percent locked test set. C and gamma are selected through stratified five-fold inner cross-validation on the training pool. The final model is evaluated once on the locked test set.

## Results
### Raw-value Random Forest
- Accuracy: 0.95957
- Precision: 0.84952
- Recall: 0.96957
- F1-score: 0.90558
- TN: 1761
- FP: 79
- FN: 14
- TP: 446

### Extended binary results
- Time Random Forest: Accuracy 0.97609 and F1-score 0.94241.
- Time RBF-SVM: Accuracy 0.96261 and F1-score 0.91278.
- Time-frequency Random Forest: Accuracy 0.98957 and F1-score 0.97419.
- Time-frequency RBF-SVM: Accuracy 0.98000 and F1-score 0.95208.
- All-feature Random Forest: Accuracy 0.98957 and F1-score 0.97430.
- All-feature RBF-SVM: Accuracy 0.98348 and F1-score 0.96017.

The all-feature Random Forest achieves the highest extended F1-score. The all-feature SVM has the highest recall but produces more false positives.

### Five-class results
- Random Forest: Accuracy 0.80739 and Macro-F1 0.80672.
- RBF-SVM: Accuracy 0.74957 and Macro-F1 0.74791.

The seizure class performs best. Most errors occur between adjacent classes, especially Class 2 versus Class 3 and Class 4 versus Class 5.

### Tuned SVM
- Best C: 100
- Best gamma: 0.01
- Inner cross-validation F1-score: 0.969913
- Locked-test Accuracy: 0.988696
- Locked-test Precision: 0.959746
- Locked-test Recall: 0.984783
- Locked-test F1-score: 0.972103
- TN: 1821
- FP: 19
- FN: 7
- TP: 453

### Stratified five-fold validation
- Random Forest: F1-score 0.971664 ± 0.009771.
- Fixed SVM: F1-score 0.961927 ± 0.009749.
- Tuned SVM: F1-score 0.970973 ± 0.010184.

## Conclusion
The results support the feasibility of automatic seizure-segment recognition on this dataset. Engineered features substantially improve performance over the raw-value baseline. Random Forest and tuned SVM achieve comparable results.

These findings remain limited to segment-level random evaluation and should not be interpreted as patient-independent clinical performance.

## Reproducibility
Fixed random seeds are used in the experiments. Preprocessing and feature-based model fitting are performed within the corresponding training folds for cross-validation. The locked test set is used only for the final evaluation.

## Academic integrity
This project is completed independently for BMSP coursework. Public references and dataset sources are cited in the course report.
