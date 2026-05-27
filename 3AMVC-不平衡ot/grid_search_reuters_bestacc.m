% GRID_SEARCH_REUTERS_BESTACC
% 用途：
%   对 Reuters 数据集执行 beta 和 UOT 边缘松弛倍率 lambda 的网格搜索，并以
%   平均 ACC 作为最优参数选择准则，同时保存 NMI、Purity、Fscore、
%   Precision、Recall、AR、Entropy 等完整指标。
%
% 输入说明：
%   默认读取 dataset/Reuters.mat，要求数据集中包含 X 和 Y、gnd 或 gt
%   标签字段。可在运行前通过工作区变量 gridConfig 覆盖参数。
%
% 输出说明：
%   - res/grid_search_reuters_uot_bestacc_summary.csv
%   - res/grid_search_reuters_uot_bestacc_detail.mat
%
% 运行方式：
%   1) 直接运行本脚本，使用全量 Reuters 数据和默认搜索范围。
%   2) 若需先做快速调试，可启用抽样模式：
%      gridConfig = struct( ...
%          'sampleSize', 1500, ...
%          'betaList', [10, 100], ...
%          'lambdaList', [5, 10, 20], ...
%          'numRuns', 1, ...
%          'evaluationOptions', struct('numRuns', 1, 'kmeansReplicates', 1));
%      run('grid_search_reuters_bestacc.m');
%
% 潜在影响：
%   Reuters 特征维度和样本数较大，默认不自动创建并行池，避免并行复制数据
%   带来的内存峰值。抽样结果只适合脚本调试，不应作为全量最终性能。

clearvars('-except', 'gridConfig');
clc;
warning off;

scriptFullPath = mfilename('fullpath');
if isempty(scriptFullPath)
    error('请从脚本文件所在目录运行本脚本，避免路径解析失败。');
end
scriptDir = fileparts(scriptFullPath);
addpath(genpath(scriptDir));

defaultGridConfig = struct();
defaultGridConfig.datasetName = 'Reuters-1200';
% betaList：锚图 Z 的 Frobenius 正则权重候选集合。
defaultGridConfig.betaList = 10.^(-2:1:3);
% lambdaList：UOT 的 rho/epsilon 倍率候选集合；按推荐只搜索 5、10、20。
defaultGridConfig.lambdaList = [5, 10, 20];
defaultGridConfig.numRuns = 2;
defaultGridConfig.baseSeed = 1;
defaultGridConfig.sampleSize = [];
defaultGridConfig.saveDir = fullfile(scriptDir, 'res');
defaultGridConfig.savePrefix = 'grid_search_reuters_uot_bestacc';
defaultGridConfig.saveResults = true;
defaultGridConfig.saveSmokeResults = false;
defaultGridConfig.enableNeighborParallel = false;
defaultGridConfig.autoCreateParallelPool = false;
defaultGridConfig.parallelProfile = 'Processes';
defaultGridConfig.alignmentOptions = struct( ...
    'method', 'uot', ...
    'entropyScale', 0.05, ...
    'rhoRatio', [], ...
    'topK', 3, ...
    'maxIter', 30, ...
    'tol', 1e-6, ...
    'minEpsilon', 1e-3, ...
    'maxColumnMass', 1);
defaultGridConfig.evaluationOptions = struct( ...
    'numRuns', 10, ...
    'kmeansReplicates', 1, ...
    'kmeansMaxIter', 100, ...
    'useParallel', false, ...
    'baseSeed', 1);

if exist('gridConfig', 'var') && isstruct(gridConfig)
    userGridConfig = gridConfig;
else
    userGridConfig = struct();
end

gridConfig = localMergeDatasetGridConfig(defaultGridConfig, userGridConfig);
fprintf('使用 Reuters 网格搜索配置：beta=%s, UOT rhoRatio=%s, numRuns=%d, baseSeed=%d, sampleSize=%s\n', ...
    mat2str(gridConfig.betaList), mat2str(gridConfig.lambdaList), ...
    gridConfig.numRuns, gridConfig.baseSeed, localFormatSampleSize(gridConfig.sampleSize));

run(fullfile(scriptDir, 'grid_search_caltech256_bestacc.m'));

function config = localMergeDatasetGridConfig(defaultConfig, userConfig)
% LOCALMERGEDATASETGRIDCONFIG 合并默认配置和用户覆盖项。

    config = defaultConfig;
    userFields = fieldnames(userConfig);
    for fieldIdx = 1:numel(userFields)
        fieldName = userFields{fieldIdx};
        if isfield(config, fieldName) && isstruct(config.(fieldName)) && isstruct(userConfig.(fieldName))
            config.(fieldName) = localMergeDatasetGridConfig( ...
                config.(fieldName), userConfig.(fieldName));
        else
            config.(fieldName) = userConfig.(fieldName);
        end
    end
end

function textValue = localFormatSampleSize(sampleSize)
% LOCALFORMATSAMPLESIZE 将抽样规模格式化为日志文本。

    if isempty(sampleSize)
        textValue = '[]';
    else
        textValue = sprintf('%d', sampleSize);
    end
end
