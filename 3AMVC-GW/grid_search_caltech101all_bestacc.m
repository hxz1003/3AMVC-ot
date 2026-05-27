% GRID_SEARCH_CALTECH101ALL_BESTACC
% 用途：
%   对 Caltech101-all 数据集执行 beta 和 GW 结构权重 lambda_s 的网格搜索，
%   并以平均 ACC 作为最优参数选择准则，同时保存 NMI、Purity、Fscore、
%   Precision、Recall、AR、Entropy 等完整指标。
%
% 输入说明：
%   默认读取 dataset/Caltech101-all.mat，要求数据集中包含 X 和 Y、y、
%   gnd 或 gt 标签字段。可在运行前通过工作区变量 gridConfig 覆盖参数。
%
% 输出说明：
%   - res/grid_search_caltech101all_qtgw_bestacc_summary.csv
%   - res/grid_search_caltech101all_qtgw_bestacc_detail.mat
%
% 运行方式：
%   1) 直接运行本脚本，使用默认 QT+GW 搜索范围。
%   2) 若需快速调试，可先定义较小网格：
%      gridConfig = struct( ...
%          'sampleSize', 800, ...
%          'betaList', [10, 100], ...
%          'lambdaList', [0, 0.1], ...
%          'numRuns', 1, ...
%          'evaluationOptions', struct('numRuns', 1, 'kmeansReplicates', 1));
%      run('grid_search_caltech101all_bestacc.m');
%
% 参数说明：
%   betaList:
%       algo_qp 中锚图 Frobenius 正则权重候选集合。默认覆盖 1e-2 到
%       1e3，用于兼顾不同视图尺度下的欠正则和过正则区域。
%   lambdaList:
%       在 QT+GW 后端中表示 lambda_s，即 GW 结构代价权重候选集合。
%       0 表示 feature-only OT 消融；0.05 到 0.5 是轻量结构正则主搜索区间。
%   alignmentOptions:
%       控制 QT+GW 对齐后端。structureNeighbor 为结构近邻数 K_g，topL 为
%       每个源锚点保留的目标锚点数，numStructIter 为结构修正轮数，eta 为
%       Sinkhorn 熵正则比例，sinkhornMaxIter 和 sinkhornTol 控制 Sinkhorn
%       迭代，useUnbalanced/rhoRatio 控制非平衡 OT。
%   evaluationOptions:
%       控制最终谱嵌入上 k-means 的重复次数、Replicates、最大迭代次数、
%       是否复用已有并行池和评价随机种子。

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
defaultGridConfig.datasetName = 'Caltech101-all';
defaultGridConfig.betaList = 10.^(-2:1:3);
defaultGridConfig.lambdaList = [0, 0.05, 0.1, 0.2, 0.5];
defaultGridConfig.numRuns = 2;
defaultGridConfig.baseSeed = 1;
defaultGridConfig.sampleSize = [];
defaultGridConfig.saveDir = fullfile(scriptDir, 'res');
defaultGridConfig.savePrefix = 'grid_search_caltech101all_qtgw_bestacc';
defaultGridConfig.saveResults = true;
defaultGridConfig.saveSmokeResults = false;
defaultGridConfig.enableNeighborParallel = false;
defaultGridConfig.autoCreateParallelPool = false;
defaultGridConfig.parallelProfile = 'Processes';
defaultGridConfig.alignmentOptions = struct( ...
    'method', 'qtgw', ...
    'structureNeighbor', 10, ...
    'topL', 3, ...
    'numStructIter', 1, ...
    'eta', 0.05, ...
    'sinkhornMaxIter', 50, ...
    'sinkhornTol', 1e-6, ...
    'useUnbalanced', false, ...
    'rhoRatio', 10, ...
    'minMass', 1e-12, ...
    'costEps', 1e-12);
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
fprintf('使用 Caltech101-all QT+GW 网格搜索配置：beta=%s, lambda_s=%s, numRuns=%d, baseSeed=%d\n', ...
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
