clear; clc; close all;
rng(42);

%% 1. Load data
dataFile = 'data.csv';
T = readtable(dataFile);

% Remove the first ID column if present
if ismember('Unnamed', T.Properties.VariableNames)
    T.Unnamed = [];
end

% Labels: seizure = 1 (y == 1), non-seizure = 0 (y = 2,3,4,5)
y = double(T.y == 1);
T.y = [];

% Convert to numeric matrix
X = table2array(T);
X = double(X);

fprintf('X size: %d x %d\n', size(X,1), size(X,2));
fprintf('Seizure = %d, Non-seizure = %d\n', sum(y==1), sum(y==0));

%% 2. Stratified 80/20 split
cv = cvpartition(y, 'HoldOut', 0.2, 'Stratify', true);

XtrainRaw = X(cv.training, :);
ytrain    = y(cv.training);
XtestRaw  = X(cv.test, :);
ytest     = y(cv.test);

fprintf('Training set: %d segments\n', size(XtrainRaw,1));
fprintf('Test set: %d segments\n', size(XtestRaw,1));

%% 3. Time-domain feature extraction
featureNames = {'Mean','Variance','Kurtosis','Maximum','Minimum','RMS'};

Xtrain = extract_features(XtrainRaw);
Xtest  = extract_features(XtestRaw);

fprintf('Extracted feature size: %d x %d\n', size(Xtrain,1), size(Xtrain,2));

%% 4. Standardize using training statistics only
mu = mean(Xtrain, 1);
sd = std(Xtrain, 0, 1);
sd(sd == 0) = 1;

Xtrain = (Xtrain - mu) ./ sd;
Xtest  = (Xtest  - mu) ./ sd;

%% 5. Random Forest (TreeBagger)
nTrees = 200;

% Equal class prior
priorStruct = struct();
priorStruct.ClassNames = [0 1];
priorStruct.ClassProbs = [0.5 0.5];

model = TreeBagger(nTrees, Xtrain, ytrain, ...
    'Method', 'classification', ...
    'Prior', priorStruct, ...
    'OOBPredictorImportance', 'on');

%% 6. Predict test set
predCell = predict(model, Xtest);
pred = str2double(predCell);

%% 7. Metrics
C = confusionmat(ytest, pred, 'Order', [0 1]);
TN = C(1,1);
FP = C(1,2);
FN = C(2,1);
TP = C(2,2);

Accuracy  = (TP + TN) / (TP + TN + FP + FN);
Precision = TP / (TP + FP);
Recall    = TP / (TP + FN);
F1        = 2 * Precision * Recall / (Precision + Recall);

fprintf('\n========== Test Results ==========\n');
fprintf('Accuracy           = %.5f\n', Accuracy);
fprintf('Seizure Precision = %.5f\n', Precision);
fprintf('Seizure Recall    = %.5f\n', Recall);
fprintf('Seizure F1-score  = %.5f\n', F1);
fprintf('Confusion matrix (rows: true; columns: predicted):\n');
disp(C);

%% 8. Confusion matrix figure
figure;
imagesc(C);
colorbar;
axis equal;
xticks([1 2]);
yticks([1 2]);
xticklabels({'Non-seizure','Seizure'});
yticklabels({'Non-seizure','Seizure'});
xlabel('Predicted');
ylabel('True');
title('Confusion Matrix');

for i = 1:2
    for j = 1:2
        text(j, i, num2str(C(i,j)), ...
            'HorizontalAlignment','center', ...
            'FontSize',14, 'Color','white');
    end
end

exportgraphics(gcf, 'confusion_matrix.png', 'Resolution', 300);

%% 9. Example waveform
idxSeizure = find(ytest == 1, 1);
idxNon     = find(ytest == 0, 1);

figure;
subplot(2,1,1);
plot(XtestRaw(idxSeizure,:));
title('Example Seizure Segment');
xlabel('Sample');
ylabel('EEG amplitude');

subplot(2,1,2);
plot(XtestRaw(idxNon,:));
title('Example Non-seizure Segment');
xlabel('Sample');
ylabel('EEG amplitude');

exportgraphics(gcf, 'waveform_compare.png', 'Resolution', 300);

%% 10. Feature importance (safe version)
try
    imp = model.OOBPermutedPredictorDeltaError;

    figure;
    bar(imp);
    set(gca, 'XTickLabel', featureNames);
    ylabel('Importance (OOB delta error)');
    title('Random Forest Feature Importance');
    exportgraphics(gcf, 'feature_importance.png', 'Resolution', 300);

    disp('Feature importance saved: feature_importance.png');
catch ME
    fprintf('Feature importance plot skipped: %s\n', ME.message);
end

fprintf('\nAll finished.\n');

%% Local function
function feat = extract_features(X)
    n = size(X,1);
    feat = zeros(n, 6);

    for i = 1:n
        x = X(i,:);
        x = x(:);

        m  = mean(x);
        v  = var(x);
        ku = kurtosis(x);
        mx = max(x);
        mn = min(x);
        r  = sqrt(mean(x.^2));

        feat(i,:) = [m, v, ku, mx, mn, r];
    end
end
