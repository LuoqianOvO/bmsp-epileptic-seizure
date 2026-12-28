# BMSP Epileptic Seizure Recognition

## Project Overview
This project uses the Kaggle dataset harunshimanto/epileptic-seizure-recognition. Each row is a preprocessed EEG segment with 178 signal columns and one label. Label 1 is seizure. Labels 2 to 5 are non-seizure.

The dataset contains 11500 segments: 2300 seizure segments and 9200 non-seizure segments. The original recordings were divided into short segments before this dataset was created. Therefore, all results are segment-level results from random splits. They are not subject-independent or patient-level clinical results.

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
- check_data.m: Data dimensions, labels, and missing-value checks.
- seizure_main.m: Baseline Random Forest using six simple time-domain features.
- confusion_matrix.png: Baseline binary confusion matrix.
- waveform_compare.png: Example seizure and non-seizure waveforms.
- feature_importance.png: Baseline Random Forest feature importance.
- results.txt: Baseline metrics and confusion matrix.
- seizure_extended.m: Time, frequency, and wavelet feature experiments.
- results_extended.txt: Extended model performance.
- features_extracted.csv: Extracted features and labels; included.
- seizure_cv_tuned.m: Locked test set, SVM tuning, and stratified five-fold validation.
- results_cv_tuned.txt: Best parameters, locked-test results, and cross-validation summary.

## Requirements
- MATLAB
- Statistics and Machine Learning Toolbox
- Wavelet Toolbox

## How to Run
1. Download the dataset from Kaggle.
2. Rename the CSV file to data.csv.
3. Put data.csv and all MATLAB files in the same folder.
4. Run check_data.m.
5. Run seizure_main.m.
6. Run seizure_extended.m.
7. Run seizure_cv_tuned.m.

## Baseline Result
The baseline Random Forest uses six simple time-domain features, equal class priors, 200 trees, and a fixed random seed of 42.

- Accuracy: 0.95957
- Seizure precision: 0.84952
- Recall: 0.96957
- F1-score: 0.90558
- TN: 1761
- FP: 79
- FN: 14
- TP: 446

## Extended Binary Results
The extended feature set contains 12 time-domain features, 11 frequency-domain features, and 8 wavelet features.

The full feature Random Forest gives the strongest overall binary result:

- Accuracy: 0.98957
- Precision: 0.95992
- Recall: 0.98913
- F1-score: 0.97430

The fixed RBF-SVM reaches a recall of 0.99565 with the full feature set, but it produces more false positives than the Random Forest.

## Five-Class Result
The five-class Random Forest gives:

- Accuracy: 0.80739
- Macro-F1: 0.80672
- Weighted-F1: 0.80672

The seizure class performs best. Most errors occur between adjacent non-seizure classes. Five-class recognition is therefore more difficult than binary seizure recognition.

## Tuned and Locked Test Result
An 80/20 split creates a locked test set. The remaining training pool is used for inner stratified five-fold parameter tuning. The final model is evaluated only once on the locked test set.

- Best C: 100
- Best gamma: 0.01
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

- Random Forest F1-score: 0.971664 plus or minus 0.009771
- Tuned SVM F1-score: 0.970973 plus or minus 0.010184

The two models perform very similarly. The Random Forest has a slightly higher mean F1-score, while the tuned SVM gives strong and stable performance.

## Conclusion
Engineered time, frequency, and wavelet features substantially improve seizure-segment recognition over the simple six-feature baseline. The full feature Random Forest and the tuned SVM both achieve F1-scores above 0.97. This answers the main research question positively for segment-level classification.

The results do not prove clinical performance. The random segment-level split may place related segments from the same original recording in both training and testing sets. Future evaluation should use subject-independent splits, external data, and validation at the original recording or patient level.

## Reproducibility
The main scripts use fixed random seeds. Standardization and model selection are performed using training data only. The locked test set is not used for feature selection or hyperparameter tuning.

## References
- Dataset: harunshimanto/epileptic-seizure-recognition, Kaggle.
- Breiman, L. (2001). Random Forests. Machine Learning, 45, 5-32.
- Cortes, C., and Vapnik, V. (1995). Support-vector networks. Machine Learning, 20, 273-297.
