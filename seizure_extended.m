clear; clc; close all;
rng(42);

%% 1. Read and clean data
T = readtable('data.csv');

if ismember('Unnamed', T.Properties.VariableNames)
    T.Unnamed = [];
end

yRaw = double(T.y);
T.y = [];
X = table2array(T);

assert(size(X,2) == 178, 'Signal columns are not 178.');
assert(all(ismember(yRaw, [1 2 3 4 5])), 'Labels outside 1-5.');

fprintf('X size: %d x %d\n', size(X,1), size(X,2));
fprintf('Class counts (1,2,3,4,5): ');
fprintf('%d  ', ...
    sum(yRaw==1), sum(yRaw==2), sum(yRaw==3), ...
    sum(yRaw==4), sum(yRaw==5));
fprintf('\n');

% Sampling rate was not explicitly given in the CSV.
% Results involving frequency bands are exploratory.
fs = 178;
waveName = 'db4';
waveLevel = 3;

%% 2. Feature extraction
fprintf('Extracting time-domain features...\n');
timeFeat = extractTimeFeatures(X);

fprintf('Extracting frequency-domain features...\n');
freqFeat = extractFrequencyFeatures(X, fs);

fprintf('Extracting wavelet features...\n');
waveFeat = extractWaveletFeatures(X, waveName, waveLevel);

featureNames = {
    'Mean'; 'Variance'; 'Std'; 'Kurtosis'; 'Skewness'; ...
    'Maximum'; 'Minimum'; 'RMS'; 'PeakToPeak'; 'ZeroCrossing'; ...
    'LineLength'; 'Entropy'
    };

freqNames = {
    'TotalPower'; 'DeltaPower'; 'ThetaPower'; 'AlphaPower'; ...
    'BetaPower'; 'DeltaRatio'; 'ThetaRatio'; 'AlphaRatio'; ...
    'BetaRatio'; 'SpectralCentroid'; 'SpectralEntropy'
    };

waveNames = {
    'Approx_E'; 'Detail1_E'; 'Detail2_E'; 'Detail3_E'; ...
    'Approx_H'; 'Detail1_H'; 'Detail2_H'; 'Detail3_H'
    };

allFeat = [timeFeat, freqFeat, waveFeat];
allNames = [featureNames; freqNames; waveNames];

assert(numel(allNames) == size(allFeat,2), ...
    'Feature-name count does not match feature count.');

% Remove NaN/Inf rows if any
validRow = all(isfinite(allFeat), 2);
X = X(validRow,:);
yRaw = yRaw(validRow);
allFeat = allFeat(validRow,:);

timeIdx = 1:size(timeFeat,2);
freqIdx = size(timeFeat,2) + (1:size(freqFeat,2));
waveIdx = size(timeFeat,2) + size(freqFeat,2) + ...
          (1:size(waveFeat,2));

featureSets = {
    'Time', timeIdx;
    'TimeFreq', [timeIdx, freqIdx];
    'All', 1:size(allFeat,2)
    };

%% 3. Binary split
yBin = double(yRaw == 1);

cvBin = cvpartition(yBin, 'HoldOut', 0.2, 'Stratify', true);
trBin = training(cvBin);
teBin = test(cvBin);

fprintf('\nBinary: training %d, test %d\n', sum(trBin), sum(teBin));
fprintf('Binary training seizure ratio: %.4f\n', mean(yBin(trBin)));
fprintf('Binary test seizure ratio: %.4f\n', mean(yBin(teBin)));

%% 4. Five-class split
cv5 = cvpartition(yRaw, 'HoldOut', 0.2, 'Stratify', true);
tr5 = training(cv5);
te5 = test(cv5);

fprintf('5-class: training %d, test %d\n', sum(tr5), sum(te5));

%% 5. Open result file
fileID = fopen('results_extended.txt', 'w');
cleanupObj = onCleanup(@() fclose(fileID));

fprintf(fileID, 'Extended BMSP experiment results\n');
fprintf(fileID, 'Random seed: 42\n');
fprintf(fileID, 'Assumed fs: %g Hz\n', fs);
fprintf(fileID, 'Wavelet: %s, level %d\n\n', waveName, waveLevel);

%% 6. Binary experiments
for k = 1:size(featureSets,1)
    setName = featureSets{k,1};
    idx = featureSets{k,2};

    Z = standardizeUsingTraining(allFeat, trBin, idx);

    fprintf('\n===== Binary | Random Forest | %s =====\n', setName);
    resultRF = runBinaryRF(Z, yBin, trBin, teBin);
    printBinaryResult(fileID, 'Binary RF', setName, resultRF);

    fprintf('===== Binary | RBF-SVM | %s =====\n', setName);
    resultSVM = runBinarySVM(Z, yBin, trBin, teBin);
    printBinaryResult(fileID, 'Binary SVM', setName, resultSVM);
end

%% 7. Five-class experiments
idxAll = 1:size(allFeat,2);
Z5 = standardizeUsingTraining(allFeat, tr5, idxAll);

fprintf('\n===== 5-class | Random Forest | All =====\n');
res5RF = runFiveClassRF(Z5, yRaw, tr5, te5);
printFiveResult(fileID, '5-class RF', res5RF);

fprintf('===== 5-class | RBF-SVM | All =====\n');
res5SVM = runFiveClassSVM(Z5, yRaw, tr5, te5);
printFiveResult(fileID, '5-class SVM', res5SVM);

%% 8. Save features
featureTable = array2table(allFeat, 'VariableNames', allNames);
featureTable.y = yRaw;
writetable(featureTable, 'features_extracted.csv');

disp('Extended experiment finished.');
disp('Outputs: results_extended.txt, features_extracted.csv');

%% ===================== Local functions =====================

function timeFeat = extractTimeFeatures(X)
    N = size(X,1);
    timeFeat = zeros(N,12);

    for i = 1:N
        x = X(i,:);
        xc = x - mean(x);

        timeFeat(i,1) = mean(x);
        timeFeat(i,2) = var(x, 0);
        timeFeat(i,3) = std(x, 0);
        timeFeat(i,4) = kurtosis(x);
        timeFeat(i,5) = skewness(x);
        timeFeat(i,6) = max(x);
        timeFeat(i,7) = min(x);
        timeFeat(i,8) = rms(x);
        timeFeat(i,9) = max(x) - min(x);
        timeFeat(i,10) = sum(diff(sign(x)) ~= 0);
        timeFeat(i,11) = sum(abs(diff(x)));
        timeFeat(i,12) = -sum(xc.^2 .* log(xc.^2 + eps)) / ...
                         (sum(xc.^2) + eps);
    end
end

function freqFeat = extractFrequencyFeatures(X, fs)
    [N, L] = size(X);
    nFFT = 2^nextpow2(L);
    freqFeat = zeros(N,11);

    f = (0:nFFT/2) * fs / nFFT;   % row vector
    band = f <= fs/2;
    f = f(band);

    delta = f >= 0.5 & f < 4;
    theta = f >= 4 & f < 8;
    alpha = f >= 8 & f < 13;
    beta  = f >= 13 & f < 30;

    for i = 1:N
        x = X(i,:) - mean(X(i,:));
        Xf = fft(x, nFFT);
        P = abs(Xf(1:nFFT/2+1)).^2;  % row vector
        P = P(band);

        f = f(:)';
        P = P(:)';

        totalP = sum(P) + eps;
        pNorm = P / totalP;

        pDelta = sum(P(delta));
        pTheta = sum(P(theta));
        pAlpha = sum(P(alpha));
        pBeta  = sum(P(beta));

        freqFeat(i,1)  = totalP;
        freqFeat(i,2)  = pDelta;
        freqFeat(i,3)  = pTheta;
        freqFeat(i,4)  = pAlpha;
        freqFeat(i,5)  = pBeta;
        freqFeat(i,6)  = pDelta / totalP;
        freqFeat(i,7)  = pTheta / totalP;
        freqFeat(i,8)  = pAlpha / totalP;
        freqFeat(i,9)  = pBeta / totalP;
        freqFeat(i,10) = sum(f .* P) / totalP;
        freqFeat(i,11) = -sum(pNorm .* log(pNorm + eps));
    end
end

function waveFeat = extractWaveletFeatures(X, waveName, level)
    N = size(X,1);
    coeffCount = 1 + level;
    waveFeat = zeros(N, coeffCount*2);

    for i = 1:N
        [C,L] = wavedec(X(i,:), level, waveName);
        detailCell = detcoef(C, L, 1:level);
        approx = appcoef(C, L, waveName);

        allC = cell(coeffCount,1);
        allC{1} = approx(:);
        for k = 1:level
            allC{k+1} = detailCell{k}(:);
        end

        energies = zeros(coeffCount,1);
        entropies = zeros(coeffCount,1);

        for k = 1:coeffCount
            c = allC{k};
            energies(k) = sum(c.^2);
            p = c.^2 / (energies(k) + eps);
            entropies(k) = -sum(p .* log(p + eps));
        end

        waveFeat(i,:) = [energies', entropies'];
    end
end

function Z = standardizeUsingTraining(F, trIdx, featureIdx)
    Zraw = F(:, featureIdx);
    mu = mean(Zraw(trIdx,:), 1);
    sd = std(Zraw(trIdx,:), 0, 1);
    sd(sd < eps) = 1;
    Z = (Zraw - mu) ./ sd;
end

function result = runBinaryRF(Z, y, trIdx, teIdx)
    priorStruct = struct();
    priorStruct.ClassNames = [0 1];
    priorStruct.ClassProbs = [0.5 0.5];

    model = TreeBagger(200, Z(trIdx,:), y(trIdx), ...
        'Method', 'classification', ...
        'Prior', priorStruct, ...
        'OOBPredictorImportance', 'on');

    pred = str2double(predict(model, Z(teIdx,:)));
    [TP,TN,FP,FN] = binaryCounts(y(teIdx), pred);

    result.TP = TP; result.TN = TN;
    result.FP = FP; result.FN = FN;
    result.Accuracy = (TP+TN) / (TP+TN+FP+FN);
    result.Precision = TP / (TP+FP+eps);
    result.Recall = TP / (TP+FN+eps);
    result.F1 = 2*result.Precision*result.Recall / ...
                (result.Precision+result.Recall+eps);
end

function result = runBinarySVM(Z, y, trIdx, teIdx)
    classes = [0;1];
    C = 1;
    gamma = 1 / size(Z,2);

    model = fitcsvm(Z(trIdx,:), y(trIdx), ...
        'KernelFunction', 'rbf', ...
        'BoxConstraint', C, ...
        'KernelScale', 1/sqrt(gamma), ...
        'ClassNames', classes, ...
        'Prior', 'uniform');

    pred = predict(model, Z(teIdx,:));
    [TP,TN,FP,FN] = binaryCounts(y(teIdx), pred);

    result.TP = TP; result.TN = TN;
    result.FP = FP; result.FN = FN;
    result.Accuracy = (TP+TN) / (TP+TN+FP+FN);
    result.Precision = TP / (TP+FP+eps);
    result.Recall = TP / (TP+FN+eps);
    result.F1 = 2*result.Precision*result.Recall / ...
                (result.Precision+result.Recall+eps);
end

function [TP,TN,FP,FN] = binaryCounts(yTrue, yPred)
    TP = sum(yTrue==1 & yPred==1);
    TN = sum(yTrue==0 & yPred==0);
    FP = sum(yTrue==0 & yPred==1);
    FN = sum(yTrue==1 & yPred==0);
end


function result = runFiveClassRF(Z, y, trIdx, teIdx)
    classes = [1 2 3 4 5];
    priorStruct = struct();
    priorStruct.ClassNames = classes;
    priorStruct.ClassProbs = ones(1,5)/5;

    model = TreeBagger(200, Z(trIdx,:), y(trIdx), ...
        'Method', 'classification', ...
        'Prior', priorStruct);

    pred = str2double(predict(model, Z(teIdx,:)));
    result.CM = confusionmat(y(teIdx), pred, 'Order', classes);
    result = calculateFiveMetrics(result, result.CM);
end

function result = runFiveClassSVM(Z, y, trIdx, teIdx)
    classes = [1 2 3 4 5];
    C = 1;
    gamma = 1 / size(Z,2);

    template = templateSVM( ...
        'KernelFunction', 'rbf', ...
        'BoxConstraint', C, ...
        'KernelScale', 1/sqrt(gamma), ...
        'Prior', 'uniform');

    model = fitcecoc(Z(trIdx,:), y(trIdx), ...
        'Learners', template, ...
        'Coding', 'onevsone');

    pred = predict(model, Z(teIdx,:));
    result.CM = confusionmat(y(teIdx), pred, 'Order', classes);
    result = calculateFiveMetrics(result, result.CM);
end

function result = calculateFiveMetrics(result, CM)
    classes = [1 2 3 4 5];
    result.CM = CM;
    result.Accuracy = sum(diag(CM)) / sum(CM(:));

    precision = zeros(5,1);
    recall = zeros(5,1);
    f1 = zeros(5,1);

    for i = 1:5
        TP = CM(i,i);
        FP = sum(CM(:,i)) - TP;
        FN = sum(CM(i,:)) - TP;

        precision(i) = TP / (TP+FP+eps);
        recall(i) = TP / (TP+FN+eps);
        f1(i) = 2*precision(i)*recall(i) / ...
                (precision(i)+recall(i)+eps);
    end

    result.Precision = array2table(precision, ...
        'RowNames', "Class"+string(classes), ...
        'VariableNames', "Precision");
    result.Recall = array2table(recall, ...
        'RowNames', "Class"+string(classes), ...
        'VariableNames', "Recall");
    result.F1 = array2table(f1, ...
        'RowNames', "Class"+string(classes), ...
        'VariableNames', "F1");
    result.MacroF1 = mean(f1);
    result.WeightedF1 = sum(f1 .* sum(CM,2)) / sum(CM(:));
end

function printBinaryResult(fid, modelName, setName, r)
    line = sprintf(['%s | %s | Accuracy=%.5f | Precision=%.5f | ' ...
        'Recall=%.5f | F1=%.5f | TN=%d FP=%d FN=%d TP=%d'], ...
        modelName, setName, ...
        r.Accuracy, r.Precision, r.Recall, r.F1, ...
        r.TN, r.FP, r.FN, r.TP);

    fprintf('%s\n', line);
    fprintf(fid, '%s\n', line);
end


function printFiveResult(fid, modelName, r)
    fprintf('\n===== %s =====\n', modelName);
    fprintf('Accuracy = %.5f\n', r.Accuracy);
    fprintf('Macro-F1 = %.5f\n', r.MacroF1);
    fprintf('Weighted-F1 = %.5f\n', r.WeightedF1);

    fprintf('Confusion matrix:\n');
    disp(r.CM);

    fprintf('Per-class Precision:\n');
    disp(r.Precision);

    fprintf('Per-class Recall:\n');
    disp(r.Recall);

    fprintf('Per-class F1:\n');
    disp(r.F1);

    fprintf(fid, '\n===== %s =====\n', modelName);
    fprintf(fid, 'Accuracy = %.5f\n', r.Accuracy);
    fprintf(fid, 'Macro-F1 = %.5f\n', r.MacroF1);
    fprintf(fid, 'Weighted-F1 = %.5f\n', r.WeightedF1);

    fprintf(fid, 'Confusion matrix:\n');
    for i = 1:size(r.CM, 1)
        fprintf(fid, '%d  ', r.CM(i, :));
        fprintf(fid, '\n');
    end

    fprintf(fid, 'Per-class Precision:\n');
    for i = 1:height(r.Precision)
        fprintf(fid, '%s: %.5f\n', ...
            r.Precision.Properties.RowNames{i}, ...
            r.Precision.Precision(i));
    end

    fprintf(fid, 'Per-class Recall:\n');
    for i = 1:height(r.Recall)
        fprintf(fid, '%s: %.5f\n', ...
            r.Recall.Properties.RowNames{i}, ...
            r.Recall.Recall(i));
    end

    fprintf(fid, 'Per-class F1:\n');
    for i = 1:height(r.F1)
        fprintf(fid, '%s: %.5f\n', ...
            r.F1.Properties.RowNames{i}, ...
            r.F1.F1(i));
    end
end
