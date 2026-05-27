% GRID_SEARCH_FORESTTYPES_BESTACC
% 用途：
%   对 ForestTypes 数据集执行 beta 和 UOT 边缘松弛倍率 lambda 的网格搜索，
%   并以平均 ACC 作为最优参数选择准则，同时保存 NMI、Purity、Fscore、
%   Precision、Recall、AR、Entropy 等完整指标。
%
% 输入说明：
%   默认读取 dataset/ForestTypes.mat，要求数据集中包含 X 和 Y、gnd 或 gt
%   标签字段。可在运行前通过工作区变量 gridConfig 覆盖参数。
%
% 输出说明：
%   - res/grid_search_foresttypes_uot_bestacc_summary.csv
%   - res/grid_search_foresttypes_uot_bestacc_detail.mat
%
% 运行方式：
%   1) 直接运行本脚本，使用默认搜索范围。
%   2) 若需自定义参数，可在运行前先定义 gridConfig，例如：
%      gridConfig = struct( ...
%          'betaList', [0.75, 1, 1.25, 100], ...
%          'lambdaList', [5, 10, 20], ...
%          'numRuns', 5, ...
%          'evaluationOptions', struct('numRuns', 10, 'kmeansReplicates', 1));
%      run('grid_search_foresttypes_bestacc.m');
%
% 潜在影响：
%   本脚本不修改核心算法，只复用 grid_search_caltech256_bestacc.m 中的通用
%   网格搜索流程。默认不自动创建并行池，便于在无并行工具箱环境下运行。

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
defaultGridConfig.datasetName = 'ForestTypes';
% betaList：锚图 Z 的 Frobenius 正则权重候选集合，围绕 ForestTypes 稳定区域细化。
defaultGridConfig.betaList = [0.3, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 50, 75, 100, 150];
% lambdaList：UOT 的 rho/epsilon 倍率候选集合；5 更宽松，20 更接近平衡 OT。
defaultGridConfig.lambdaList = [5, 10, 20];
defaultGridConfig.numRuns = 10;
defaultGridConfig.baseSeed = 1;
defaultGridConfig.sampleSize = [];
defaultGridConfig.saveDir = fullfile(scriptDir, 'res');
defaultGridConfig.savePrefix = 'grid_search_foresttypes_uot_bestacc';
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
    'numRuns', 20, ...
    'kmeansReplicates', 3, ...
    'kmeansMaxIter', 100, ...
    'useParallel', false, ...
    'baseSeed', 1);

if exist('gridConfig', 'var') && isstruct(gridConfig)
    userGridConfig = gridConfig;
else
    userGridConfig = struct();
end

gridConfig = localMergeDatasetGridConfig(defaultGridConfig, userGridConfig);
fprintf('使用 ForestTypes 网格搜索配置：beta=%s, UOT rhoRatio=%s, numRuns=%d, baseSeed=%d\n', ...
    mat2str(gridConfig.betaList), mat2str(gridConfig.lambdaList), ...
    gridConfig.numRuns, gridConfig.baseSeed);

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
