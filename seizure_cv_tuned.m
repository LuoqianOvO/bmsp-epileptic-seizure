clear; clc; close all;
rng(42);

%% 1. Read and clean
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

fs = 178;
waveName = 'db4';
waveLevel = 3;

%% 2. Features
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

validRow = all(isfinite(allFeat), 2);
X = X(validRow,:);
yRaw = yRaw(validRow);
allFeat = allFeat(validRow,:);

yBin = double(yRaw == 1);

%% 3. Locked final hold-out
cvHold = cvpartition(yBin, 'HoldOut', 0.2, 'Stratify', true);
trAll = training(cvHold);
teFinal = test(cvHold);

fprintf('\nFinal locked split: training pool %d, final test %d\n', ...
    sum(trAll), sum(teFinal));

%% 4. Inner 5-fold grid search on training pool
CList = [0.1 1 10 100];
gammaList = [1e-3 1e-2 1e-1];

cvInner = cvpartition(yBin(trAll), 'KFold', 5, 'Stratify', true);

bestF1 = -1;
bestC = CList(1);
bestGamma = gammaList(1);
gridLog = cell(0);

fprintf('\n===== Inner 5-fold SVM grid search =====\n');

for iC = 1:numel(CList)
    C = CList(iC);

    for iG = 1:numel(gammaList)
        gamma = gammaList(iG);
        foldF1 = zeros(5,1);
        foldRecall = zeros(5,1);
        foldPrecision = zeros(5,1);

        for k = 1:5
            localTrain = trAll;
            localTest = false(size(trAll));

            innerTrainLocal = cvInner.training(k);
            innerValLocal = cvInner.test(k);

            idxAll = find(trAll);
            inTrainIdx = idxAll(innerTrainLocal);
            inValIdx = idxAll(innerValLocal);

            mu = mean(allFeat(inTrainIdx,:), 1);
            sd = std(allFeat(inTrainIdx,:), 0, 1);
            sd(sd < eps) = 1;

            Ztr = (allFeat(inTrainIdx,:) - mu) ./ sd;
            Zva = (allFeat(inValIdx,:) - mu) ./ sd;

            model = fitcsvm(Ztr, yBin(inTrainIdx), ...
                'KernelFunction', 'rbf', ...
                'BoxConstraint', C, ...
                'KernelScale', 1/sqrt(gamma), ...
                'Prior', 'uniform');

            pred = predict(model, Zva);
            [TP,TN,FP,FN] = binaryCounts(yBin(inValIdx), pred);

            prec = TP / (TP + FP + eps);
            rec = TP / (TP + FN + eps);
            foldPrecision(k) = prec;
            foldRecall(k) = rec;
            foldF1(k) = 2*prec*rec / (prec + rec + eps);
        end

        meanF1 = mean(foldF1);
        sdF1 = std(foldF1);
        meanRecall = mean(foldRecall);
        meanPrecision = mean(foldPrecision);

        line = sprintf(['C=%.4g gamma=%.4g | inner F1=%.5f ± %.5f | ', ...
                        'Precision=%.5f Recall=%.5f'], ...
                        C, gamma, meanF1, sdF1, meanPrecision, meanRecall);
        disp(line);
        gridLog{end+1,1} = line;

        if meanF1 > bestF1
            bestF1 = meanF1;
            bestC = C;
            bestGamma = gamma;
        end
    end
end

fprintf('\nBest SVM: C=%.4g, gamma=%.4g, inner CV F1=%.5f\n', ...
    bestC, bestGamma, bestF1);

%% 5. Retrain best SVM on full training pool, evaluate once
muFinal = mean(allFeat(trAll,:), 1);
sdFinal = std(allFeat(trAll,:), 0, 1);
sdFinal(sdFinal < eps) = 1;

ZtrAll = (allFeat(trAll,:) - muFinal) ./ sdFinal;
ZteFinal = (allFeat(teFinal,:) - muFinal) ./ sdFinal;

svmTuned = fitcsvm(ZtrAll, yBin(trAll), ...
    'KernelFunction', 'rbf', ...
    'BoxConstraint', bestC, ...
    'KernelScale', 1/sqrt(bestGamma), ...
    'Prior', 'uniform');

predTuned = predict(svmTuned, ZteFinal);
resTuned = makeResult(yBin(teFinal), predTuned);

fprintf('\n===== Tuned SVM on locked final test (one time) =====\n');
printResult(resTuned);

%% 6. Full stratified 5-fold CV
cvFull = cvpartition(yBin, 'KFold', 5, 'Stratify', true);

rfAcc = zeros(5,1); rfPrec = rfAcc; rfRec = rfAcc; rfF1 = rfAcc;
svmAcc = zeros(5,1); svmPrec = svmAcc; svmRec = svmAcc; svmF1 = svmAcc;
tunedAcc = zeros(5,1); tunedPrec = tunedAcc;
tunedRec = tunedAcc; tunedF1 = tunedAcc;

fprintf('\n===== Full stratified 5-fold CV =====\n');

for k = 1:5
    tr = training(cvFull, k);
    va = test(cvFull, k);

    mu = mean(allFeat(tr,:), 1);
    sd = std(allFeat(tr,:), 0, 1);
    sd(sd < eps) = 1;

    Ztr = (allFeat(tr,:) - mu) ./ sd;
    Zva = (allFeat(va,:) - mu) ./ sd;

    % Random Forest
    priorStruct = struct();
    priorStruct.ClassNames = [0 1];
    priorStruct.ClassProbs = [0.5 0.5];

    rf = TreeBagger(200, Ztr, yBin(tr), ...
        'Method', 'classification', ...
        'Prior', priorStruct);
    predRF = str2double(predict(rf, Zva));
    rRF = makeResult(yBin(va), predRF);

    rfAcc(k) = rRF.Accuracy;
    rfPrec(k) = rRF.Precision;
    rfRec(k) = rRF.Recall;
    rfF1(k) = rRF.F1;

    % Fixed SVM: C=1, gamma=1/p
    p = size(Ztr,2);
    fixedGamma = 1/p;
    svmFixed = fitcsvm(Ztr, yBin(tr), ...
        'KernelFunction', 'rbf', ...
        'BoxConstraint', 1, ...
        'KernelScale', 1/sqrt(fixedGamma), ...
        'Prior', 'uniform');
    predSVM = predict(svmFixed, Zva);
    rSVM = makeResult(yBin(va), predSVM);

    svmAcc(k) = rSVM.Accuracy;
    svmPrec(k) = rSVM.Precision;
    svmRec(k) = rSVM.Recall;
    svmF1(k) = rSVM.F1;

    % Tuned hyperparameters, refit inside this fold
    tunedModel = fitcsvm(Ztr, yBin(tr), ...
        'KernelFunction', 'rbf', ...
        'BoxConstraint', bestC, ...
        'KernelScale', 1/sqrt(bestGamma), ...
        'Prior', 'uniform');
    predT = predict(tunedModel, Zva);
    rT = makeResult(yBin(va), predT);

    tunedAcc(k) = rT.Accuracy;
    tunedPrec(k) = rT.Precision;
    tunedRec(k) = rT.Recall;
    tunedF1(k) = rT.F1;

    fprintf(['Fold %d: RF F1=%.5f | FixedSVM F1=%.5f | ', ...
             'TunedSVM F1=%.5f\n'], ...
        k, rfF1(k), svmF1(k), tunedF1(k));
end

fprintf('\n----- CV summary (mean ± std) -----\n');
printSummary('RF', rfAcc, rfPrec, rfRec, rfF1);
printSummary('Fixed SVM', svmAcc, svmPrec, svmRec, svmF1);
printSummary('Tuned SVM', tunedAcc, tunedPrec, tunedRec, tunedF1);

%% 7. Save
fileID = fopen('results_cv_tuned.txt', 'w');
cleanupObj = onCleanup(@() fclose(fileID));

fprintf(fileID, 'CV and tuned SVM results\n');
fprintf(fileID, 'Random seed: 42\n');
fprintf(fileID, 'Assumed fs: %g Hz\n', fs);
fprintf(fileID, 'Wavelet: %s level %d\n\n', waveName, waveLevel);

fprintf(fileID, 'Locked final test: %d segments\n', sum(teFinal));
fprintf(fileID, 'Inner grid search metric: F1\n\n');

for i = 1:numel(gridLog)
    fprintf(fileID, '%s\n', gridLog{i});
end

fprintf(fileID, '\nBest C = %.6g\n', bestC);
fprintf(fileID, 'Best gamma = %.6g\n', bestGamma);
fprintf(fileID, 'Inner CV best F1 = %.6f\n', bestF1);

fprintf(fileID, '\nTuned SVM locked final test:\n');
writeResult(fileID, resTuned);

fprintf(fileID, '\nFull stratified 5-fold CV summary:\n');
writeSummary(fileID, 'RF', rfAcc, rfPrec, rfRec, rfF1);
writeSummary(fileID, 'Fixed SVM', svmAcc, svmPrec, svmRec, svmF1);
writeSummary(fileID, 'Tuned SVM', tunedAcc, tunedPrec, tunedRec, tunedF1);

disp(' ');
disp('Finished: results_cv_tuned.txt');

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

    f = (0:nFFT/2) * fs / nFFT;
    band = f <= fs/2;
    f = f(band);

    delta = f >= 0.5 & f < 4;
    theta = f >= 4 & f < 8;
    alpha = f >= 8 & f < 13;
    beta  = f >= 13 & f < 30;

    for i = 1:N
        x = X(i,:) - mean(X(i,:));
        Xf = fft(x, nFFT);
        P = abs(Xf(1:nFFT/2+1)).^2;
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

function r = makeResult(yTrue, yPred)
    [TP,TN,FP,FN] = binaryCounts(yTrue, yPred);
    r.TP = TP; r.TN = TN; r.FP = FP; r.FN = FN;
    r.Accuracy = (TP+TN) / (TP+TN+FP+FN);
    r.Precision = TP / (TP+FP+eps);
    r.Recall = TP / (TP+FN+eps);
    r.F1 = 2*r.Precision*r.Recall / (r.Precision+r.Recall+eps);
end

function [TP,TN,FP,FN] = binaryCounts(yTrue, yPred)
    TP = sum(yTrue==1 & yPred==1);
    TN = sum(yTrue==0 & yPred==0);
    FP = sum(yTrue==0 & yPred==1);
    FN = sum(yTrue==1 & yPred==0);
end

function printResult(r)
    fprintf('Accuracy = %.5f\n', r.Accuracy);
    fprintf('Precision = %.5f\n', r.Precision);
    fprintf('Recall = %.5f\n', r.Recall);
    fprintf('F1 = %.5f\n', r.F1);
    fprintf('TN=%d FP=%d FN=%d TP=%d\n', ...
        r.TN, r.FP, r.FN, r.TP);
end

function writeResult(fid, r)
    fprintf(fid, 'Accuracy = %.6f\n', r.Accuracy);
    fprintf(fid, 'Precision = %.6f\n', r.Precision);
    fprintf(fid, 'Recall = %.6f\n', r.Recall);
    fprintf(fid, 'F1 = %.6f\n', r.F1);
    fprintf(fid, 'TN=%d FP=%d FN=%d TP=%d\n', ...
        r.TN, r.FP, r.FN, r.TP);
end

function printSummary(name, acc, prec, rec, f1)
    fprintf('%s: Acc %.5f ± %.5f | Precision %.5f ± %.5f | Recall %.5f ± %.5f | F1 %.5f ± %.5f\n', ...
        name, mean(acc), std(acc), mean(prec), std(prec), ...
        mean(rec), std(rec), mean(f1), std(f1));
end

function writeSummary(fid, name, acc, prec, rec, f1)
    fprintf(fid, '%s: Acc %.6f ± %.6f | Precision %.6f ± %.6f | Recall %.6f ± %.6f | F1 %.6f ± %.6f\n', ...
        name, mean(acc), std(acc), mean(prec), std(prec), ...
        mean(rec), std(rec), mean(f1), std(f1));
end
