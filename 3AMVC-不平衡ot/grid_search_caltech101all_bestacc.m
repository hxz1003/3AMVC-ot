% GRID_SEARCH_CALTECH101ALL_BESTACC
% 用途：
%   对 Caltech101-all 数据集执行 beta 和 UOT 边缘松弛倍率 lambda 的网格搜索，
%   并以平均 ACC 作为最优参数选择准则，同时保存 NMI、Purity、Fscore、
%   Precision、Recall、AR、Entropy 等其余指标。
%
% 运行方式：
%   1) 直接运行本脚本，使用默认搜索范围。
%   2) 若需自定义参数，可在运行前先在工作区定义 gridConfig，例如：
%      gridConfig = struct( ...
%          'betaList', 10.^(-1:1:2), ...
%          'lambdaList', [5, 10, 20], ...
%          'numRuns', 2);
%      run('grid_search_caltech101all_bestacc.m');
%
% 输出结果：
%   - res/grid_search_caltech101all_uot_bestacc_summary.csv
%   - res/grid_search_caltech101all_uot_bestacc_detail.mat
%   smoke 命名的运行默认不保存结果；如确需保存，可设置
%   gridConfig.saveSmokeResults = true。

clearvars('-except', 'gridConfig');
clc;
warning off;

scriptFullPath = mfilename('fullpath');
if isempty(scriptFullPath)
    error('请从脚本文件所在目录运行本脚本，避免路径解析失败。');
end
scriptDir = fileparts(scriptFullPath);
addpath(genpath(scriptDir));

defaultConfig = struct();
defaultConfig.datasetName = 'Caltech101-all';
% betaList：algo_qp 中锚图 Z 的 Frobenius 正则权重候选集合。
defaultConfig.betaList = 10.^(-2:1:3);
% lambdaList：UOT 的 rho/epsilon 倍率候选集合；5 更宽松，20 更接近平衡 OT。
defaultConfig.lambdaList = [5, 10, 20];
% numRuns/baseSeed：控制 Neighbor 随机初始化重复次数及可复现随机种子。
defaultConfig.numRuns = 2;
defaultConfig.baseSeed = 1;
defaultConfig.saveDir = fullfile(scriptDir, 'res');
defaultConfig.savePrefix = 'grid_search_caltech101all_uot_bestacc';
defaultConfig.saveResults = true;
defaultConfig.saveSmokeResults = false;
% alignmentOptions：UOT 对齐参数。rhoRatio 留空表示每个组合使用 lambdaList 当前值。
defaultConfig.alignmentOptions = struct( ...
    'method', 'uot', ...
    'entropyScale', 0.05, ...
    'rhoRatio', [], ...
    'topK', 3, ...
    'maxIter', 30, ...
    'tol', 1e-6, ...
    'minEpsilon', 1e-3, ...
    'maxColumnMass', 1);

if ~exist('gridConfig', 'var') || ~isstruct(gridConfig)
    gridConfig = struct();
end
config = localMergeConfig(defaultConfig, gridConfig);

[summaryTable, detailResults, bestResult] = localRunGridSearch(config);

disp(' ');
disp('========== 最优参数（按平均 ACC 选择） ==========');
fprintf('数据集: %s\n', config.datasetName);
fprintf('beta = %.6g, UOT rhoRatio(lambda) = %.6g\n', bestResult.beta, bestResult.lambda);
fprintf('基准视图 = %d\n', bestResult.SelectedTargetView);
fprintf('各视图锚点数量 = %s\n', bestResult.AnchorCounts_mode);
fprintf('ACC = %.6f +/- %.6f\n', bestResult.ACC_mean, bestResult.ACC_std);
fprintf('NMI = %.6f +/- %.6f\n', bestResult.NMI_mean, bestResult.NMI_std);
fprintf('Purity = %.6f +/- %.6f\n', bestResult.Purity_mean, bestResult.Purity_std);
fprintf('Fscore = %.6f +/- %.6f\n', bestResult.Fscore_mean, bestResult.Fscore_std);
fprintf('Precision = %.6f +/- %.6f\n', bestResult.Precision_mean, bestResult.Precision_std);
fprintf('Recall = %.6f +/- %.6f\n', bestResult.Recall_mean, bestResult.Recall_std);
fprintf('AR = %.6f +/- %.6f\n', bestResult.AR_mean, bestResult.AR_std);
fprintf('Entropy = %.6f +/- %.6f\n', bestResult.Entropy_mean, bestResult.Entropy_std);
fprintf('平均运行时间 = %.6f 秒\n', bestResult.Time_mean);
if localShouldSaveResults(config)
    fprintf('结果汇总已保存到: %s\n', fullfile(config.saveDir, [config.savePrefix, '_summary.csv']));
    fprintf('详细结果已保存到: %s\n', fullfile(config.saveDir, [config.savePrefix, '_detail.mat']));
else
    fprintf('检测到烟雾测试配置，本次结果未保存到磁盘。\n');
end

function [summaryTable, detailResults, bestResult] = localRunGridSearch(config)
% LOCALRUNGIRDSEARCH 执行网格搜索并保存结果。

    localValidateConfig(config);

    dataPath = fullfile(fileparts(mfilename('fullpath')), 'dataset', [config.datasetName, '.mat']);
    datasetInfo = load_mvc_dataset(dataPath);
    X = datasetInfo.X;
    Y = datasetInfo.Y;
    numView = datasetInfo.numView;
    numClass = datasetInfo.numClass;
    betaList = config.betaList(:)';
    lambdaList = config.lambdaList(:)';
    numBeta = numel(betaList);
    numLambda = numel(lambdaList);
    numPairs = numBeta * numLambda;

    summaryRows(numPairs, 1) = localEmptySummaryRow();
    detailResults(numPairs, 1) = localEmptyDetailRow();
    pairIndex = 0;

    fprintf('开始网格搜索: dataset=%s, views=%d, classes=%d, samples=%d\n', ...
        config.datasetName, numView, numClass, datasetInfo.numSample);
    fprintf('标签字段: %s\n', datasetInfo.labelField);
    fprintf('beta 个数=%d, UOT rhoRatio 个数=%d, 组合总数=%d, 每组重复=%d, baseSeed=%d\n', ...
        numBeta, numLambda, numPairs, config.numRuns, config.baseSeed);
    fprintf('UOT 参数: method=%s, entropyScale=%.4g, topK=%d, maxIter=%d, minEpsilon=%.4g, maxColumnMass=%.4g\n', ...
        char(config.alignmentOptions.method), config.alignmentOptions.entropyScale, ...
        config.alignmentOptions.topK, config.alignmentOptions.maxIter, ...
        config.alignmentOptions.minEpsilon, config.alignmentOptions.maxColumnMass);

    for betaIdx = 1:numBeta
        betaValue = betaList(betaIdx);
        for lambdaIdx = 1:numLambda
            lambdaValue = lambdaList(lambdaIdx);
            pairIndex = pairIndex + 1;

            runMetrics = zeros(config.numRuns, 8);
            runTimes = zeros(config.numRuns, 1);
            runIters = zeros(config.numRuns, 1);
            runFinalObj = zeros(config.numRuns, 1);
            runTargetView = zeros(config.numRuns, 1);
            runAnchorCounts = zeros(config.numRuns, numView);
            runSeeds = zeros(config.numRuns, 1);

            for runIdx = 1:config.numRuns
                currentSeed = config.baseSeed + runIdx - 1;
                rng(currentSeed, 'twister');
                runSeeds(runIdx) = currentSeed;
                alignmentOptions = config.alignmentOptions;
                alignmentOptions.rhoRatio = lambdaValue;

                thetaAll = cell(numView, 1);
                objectSum = zeros(numView, 1);
                anchorCounts = zeros(1, numView);

                tic;
                for viewIdx = 1:numView
                    [~, ~, ~, objectValue, thetaValue] = Neighbor(X{viewIdx}, Y);
                    thetaAll{viewIdx} = thetaValue;
                    objectSum(viewIdx) = sum(objectValue);
                    anchorCounts(viewIdx) = size(thetaValue, 1);
                end

                [~, targetView] = min(objectSum);
                [U, ~, ~, iterValue, objValue] = algo_qp( ...
                    X, Y, thetaAll, betaValue, lambdaValue, targetView, alignmentOptions);
                runMetrics(runIdx, :) = myNMIACCwithmean(U, Y, numClass);
                runTimes(runIdx) = toc;
                runIters(runIdx) = iterValue;
                runFinalObj(runIdx) = objValue(end);
                runTargetView(runIdx) = targetView;
                runAnchorCounts(runIdx, :) = anchorCounts;
            end

            summaryRows(pairIndex) = localBuildSummaryRow(betaValue, lambdaValue, runMetrics, runTimes, runIters, runFinalObj, runTargetView, runAnchorCounts);
            detailResults(pairIndex) = localBuildDetailRow(betaValue, lambdaValue, runMetrics, runTimes, runIters, runFinalObj, runTargetView, runAnchorCounts, runSeeds);

            fprintf(['[%3d/%3d] beta=%-10.4g rhoRatio=%-7.4g ACC=%.6f +/- %.6f ', ...
                'NMI=%.6f Time=%.2fs TargetView=%d Anchors=%s\n'], ...
                pairIndex, numPairs, betaValue, lambdaValue, ...
                summaryRows(pairIndex).ACC_mean, summaryRows(pairIndex).ACC_std, ...
                summaryRows(pairIndex).NMI_mean, summaryRows(pairIndex).Time_mean, ...
                summaryRows(pairIndex).SelectedTargetView, summaryRows(pairIndex).AnchorCounts_mode);
        end
    end

    summaryTable = struct2table(summaryRows);
    bestIndex = localSelectBestRow(summaryRows);
    bestResult = summaryRows(bestIndex);

    if localShouldSaveResults(config)
        if ~exist(config.saveDir, 'dir')
            mkdir(config.saveDir);
        end
        writetable(summaryTable, fullfile(config.saveDir, [config.savePrefix, '_summary.csv']));
        save(fullfile(config.saveDir, [config.savePrefix, '_detail.mat']), ...
            'summaryTable', 'detailResults', 'bestResult', 'config');
    else
        fprintf('检测到烟雾测试配置，跳过 summary/detail 文件保存。\n');
    end
end

function config = localMergeConfig(defaultConfig, userConfig)
% LOCALMERGECONFIG 使用用户配置覆盖默认配置。

    config = defaultConfig;
    userFields = fieldnames(userConfig);
    for fieldIdx = 1:numel(userFields)
        fieldName = userFields{fieldIdx};
        if isfield(config, fieldName) && isstruct(config.(fieldName)) && isstruct(userConfig.(fieldName))
            config.(fieldName) = localMergeConfig(config.(fieldName), userConfig.(fieldName));
        else
            config.(fieldName) = userConfig.(fieldName);
        end
    end
end

function localValidateConfig(config)
% LOCALVALIDATECONFIG 检查网格搜索配置是否合法。

    if ~ischar(config.datasetName) && ~isstring(config.datasetName)
        error('datasetName 必须为字符串。');
    end
    if isempty(config.betaList) || ~isnumeric(config.betaList) || any(~isfinite(config.betaList(:))) || any(config.betaList(:) <= 0)
        error('betaList 必须为有限正数数组。');
    end
    if isempty(config.lambdaList) || ~isnumeric(config.lambdaList) || any(~isfinite(config.lambdaList(:))) || any(config.lambdaList(:) <= 0)
        error('lambdaList 必须为有限正数数组。');
    end
    if ~isscalar(config.numRuns) || config.numRuns < 1 || floor(config.numRuns) ~= config.numRuns
        error('numRuns 必须为正整数。');
    end
    if ~isscalar(config.baseSeed) || floor(config.baseSeed) ~= config.baseSeed
        error('baseSeed 必须为整数。');
    end
    if ~ischar(config.saveDir) && ~isstring(config.saveDir)
        error('saveDir 必须为字符串。');
    end
    if ~ischar(config.savePrefix) && ~isstring(config.savePrefix)
        error('savePrefix 必须为字符串。');
    end
    if ~islogical(config.saveResults) && ~(isnumeric(config.saveResults) && isscalar(config.saveResults))
        error('saveResults 必须为标量逻辑值。');
    end
    if ~islogical(config.saveSmokeResults) && ~(isnumeric(config.saveSmokeResults) && isscalar(config.saveSmokeResults))
        error('saveSmokeResults 必须为标量逻辑值。');
    end
    if ~isfield(config, 'alignmentOptions') || ~isstruct(config.alignmentOptions)
        error('alignmentOptions 必须为结构体。');
    end
end

function summaryRow = localBuildSummaryRow(betaValue, lambdaValue, runMetrics, runTimes, runIters, runFinalObj, runTargetView, runAnchorCounts)
% LOCALBUILDSUMMARYROW 构造用于汇总表的一行结果。

    metricMean = mean(runMetrics, 1);
    metricStd = localSafeStd(runMetrics, 1);
    selectedTargetView = mode(runTargetView);
    anchorCountsMode = localColumnMode(runAnchorCounts);

    summaryRow = localEmptySummaryRow();
    summaryRow.beta = betaValue;
    summaryRow.lambda = lambdaValue;
    summaryRow.ACC_mean = metricMean(1);
    summaryRow.ACC_std = metricStd(1);
    summaryRow.NMI_mean = metricMean(2);
    summaryRow.NMI_std = metricStd(2);
    summaryRow.Purity_mean = metricMean(3);
    summaryRow.Purity_std = metricStd(3);
    summaryRow.Fscore_mean = metricMean(4);
    summaryRow.Fscore_std = metricStd(4);
    summaryRow.Precision_mean = metricMean(5);
    summaryRow.Precision_std = metricStd(5);
    summaryRow.Recall_mean = metricMean(6);
    summaryRow.Recall_std = metricStd(6);
    summaryRow.AR_mean = metricMean(7);
    summaryRow.AR_std = metricStd(7);
    summaryRow.Entropy_mean = metricMean(8);
    summaryRow.Entropy_std = metricStd(8);
    summaryRow.Time_mean = mean(runTimes);
    summaryRow.Time_std = localSafeStd(runTimes, 1);
    summaryRow.Iter_mean = mean(runIters);
    summaryRow.Iter_std = localSafeStd(runIters, 1);
    summaryRow.FinalObj_mean = mean(runFinalObj);
    summaryRow.FinalObj_std = localSafeStd(runFinalObj, 1);
    summaryRow.SelectedTargetView = selectedTargetView;
    summaryRow.TargetView_mode = selectedTargetView;
    summaryRow.AnchorCounts_mode = localFormatNumericVector(anchorCountsMode);
    summaryRow.AnchorCounts_mean = localFormatNumericVector(mean(runAnchorCounts, 1));
end

function detailRow = localBuildDetailRow(betaValue, lambdaValue, runMetrics, runTimes, runIters, runFinalObj, runTargetView, runAnchorCounts, runSeeds)
% LOCALBUILDDETAILROW 保存每组参数的逐次运行明细。

    detailRow = localEmptyDetailRow();
    detailRow.beta = betaValue;
    detailRow.lambda = lambdaValue;
    detailRow.runMetrics = runMetrics;
    detailRow.runTimes = runTimes;
    detailRow.runIters = runIters;
    detailRow.runFinalObj = runFinalObj;
    detailRow.runTargetView = runTargetView;
    detailRow.runAnchorCounts = runAnchorCounts;
    detailRow.runSeeds = runSeeds;
end

function bestIndex = localSelectBestRow(summaryRows)
% LOCALSELECTBESTROW 以平均 ACC 为主、NMI/Purity/Fscore 为辅选择最优参数。

    scoreMatrix = [[summaryRows.ACC_mean]' [summaryRows.NMI_mean]' [summaryRows.Purity_mean]' [summaryRows.Fscore_mean]'];
    [~, sortIndex] = sortrows(scoreMatrix, [-1, -2, -3, -4]);
    bestIndex = sortIndex(1);
end

function summaryRow = localEmptySummaryRow()
% LOCALEMPTYSUMMARYROW 生成空的汇总结果结构体。

    summaryRow = struct( ...
        'beta', 0, ...
        'lambda', 0, ...
        'ACC_mean', 0, ...
        'ACC_std', 0, ...
        'NMI_mean', 0, ...
        'NMI_std', 0, ...
        'Purity_mean', 0, ...
        'Purity_std', 0, ...
        'Fscore_mean', 0, ...
        'Fscore_std', 0, ...
        'Precision_mean', 0, ...
        'Precision_std', 0, ...
        'Recall_mean', 0, ...
        'Recall_std', 0, ...
        'AR_mean', 0, ...
        'AR_std', 0, ...
        'Entropy_mean', 0, ...
        'Entropy_std', 0, ...
        'Time_mean', 0, ...
        'Time_std', 0, ...
        'Iter_mean', 0, ...
        'Iter_std', 0, ...
        'FinalObj_mean', 0, ...
        'FinalObj_std', 0, ...
        'SelectedTargetView', 0, ...
        'TargetView_mode', 0, ...
        'AnchorCounts_mode', '', ...
        'AnchorCounts_mean', '');
end

function detailRow = localEmptyDetailRow()
% LOCALEMPTYDETAILROW 生成空的详细结果结构体。

    detailRow = struct( ...
        'beta', 0, ...
        'lambda', 0, ...
        'runMetrics', [], ...
        'runTimes', [], ...
        'runIters', [], ...
        'runFinalObj', [], ...
        'runTargetView', [], ...
        'runAnchorCounts', [], ...
        'runSeeds', []);
end

function value = localSafeStd(dataValue, dim)
% LOCALSAFESTD 在样本数为 1 时返回 0，避免标准差为 NaN。

    if nargin < 2
        dim = 1;
    end
    if size(dataValue, dim) <= 1
        value = zeros(size(mean(dataValue, dim)));
    else
        value = std(dataValue, 0, dim);
    end
end

function modeValue = localColumnMode(dataValue)
% LOCALCOLUMNMODE 逐列计算众数，用于汇总多次运行的锚点数量。

    if isempty(dataValue)
        modeValue = [];
        return;
    end
    modeValue = zeros(1, size(dataValue, 2));
    for colIdx = 1:size(dataValue, 2)
        modeValue(colIdx) = mode(dataValue(:, colIdx));
    end
end

function textValue = localFormatNumericVector(dataValue)
% LOCALFORMATNUMERICVECTOR 将向量格式化为逗号分隔字符串，便于写入 CSV。

    if isempty(dataValue)
        textValue = '';
        return;
    end
    textValue = strjoin(arrayfun(@(x) sprintf('%g', x), dataValue(:)', 'UniformOutput', false), ',');
end

function shouldSave = localShouldSaveResults(config)
% LOCALSHOULDSAVERESULTS 判断当前运行是否需要写入结果文件。

    smokeRun = localIsSmokeRun(config);
    shouldSave = logical(config.saveResults) && (~smokeRun || logical(config.saveSmokeResults));
end

function smokeRun = localIsSmokeRun(config)
% LOCALISSMOKERUN 识别 smoke 命名的运行。

    saveText = '';
    if isfield(config, 'saveDir')
        saveText = [saveText, ' ', char(config.saveDir)];
    end
    if isfield(config, 'savePrefix')
        saveText = [saveText, ' ', char(config.savePrefix)];
    end
    smokeRun = contains(lower(saveText), 'smoke');
end
