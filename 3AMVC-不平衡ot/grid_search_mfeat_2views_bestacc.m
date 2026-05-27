% GRID_SEARCH_MFEAT_2VIEWS_BESTACC
% 用途：
%   对 MFeat_2Views 数据集执行 beta 和 UOT 边缘松弛倍率 lambda 的网格搜索，
%   并以平均 ACC 作为最优参数选择准则，同时保存 NMI、Purity、Fscore、
%   Precision、Recall、AR、Entropy 等完整指标。
%
% 输入说明：
%   默认读取 dataset/MFeat_2Views.mat，要求数据集中包含 X 和 Y、gnd 或 gt
%   标签字段。可在运行前通过工作区变量 gridConfig 覆盖参数。
%
% 输出说明：
%   - res/grid_search_mfeat_2views_uot_bestacc_summary.csv
%   - res/grid_search_mfeat_2views_uot_bestacc_detail.mat
%
% 运行方式：
%   1) 直接运行本脚本，使用默认搜索范围。
%   2) 若需快速复现实验入口，可先定义较小网格：
%      gridConfig = struct( ...
%          'betaList', [80, 100, 120], ...
%          'lambdaList', [5, 10, 20], ...
%          'numRuns', 1, ...
%          'evaluationOptions', struct('numRuns', 1, 'kmeansReplicates', 1));
%      run('grid_search_mfeat_2views_bestacc.m');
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
defaultGridConfig.datasetName = 'MFeat_2Views';
% betaList：锚图 Z 的 Frobenius 正则权重候选集合，沿用上一轮 MFeat 稳定区域。
defaultGridConfig.betaList = [50, 70, 90, 100, 120, 150, 200, 300, 500, 700, 1000, 1300];
% lambdaList：UOT 的 rho/epsilon 倍率候选集合；默认只搜索推荐的 5、10、20。
defaultGridConfig.lambdaList = [5, 10, 20];
defaultGridConfig.numRuns = 5;
defaultGridConfig.baseSeed = 1;
defaultGridConfig.sampleSize = [];
defaultGridConfig.saveDir = fullfile(scriptDir, 'res');
defaultGridConfig.savePrefix = 'grid_search_mfeat_2views_uot_bestacc';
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
fprintf('使用 MFeat_2Views 网格搜索配置：beta=%s, UOT rhoRatio=%s, numRuns=%d, baseSeed=%d\n', ...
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
