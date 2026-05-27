% GRID_SEARCH_REUTERS_BESTACC
% 用途：
%   对 Reuters-1200 数据集执行 beta 和 lambda_s 的网格搜索，并以平均
%   ACC 作为最优参数选择准则，同时保存 NMI、Purity、Fscore、Precision、
%   Recall、AR、Entropy 等完整指标。
%
% 输入说明：
%   默认读取 dataset/Reuters-1200.mat。该数据集标签字段为小写 y，
%   load_mvc_dataset.m 已兼容 Y、y、gnd 和 gt。
%
% 输出说明：
%   - res/grid_search_reuters1200_otgw_bestacc_summary.csv
%   - res/grid_search_reuters1200_otgw_bestacc_detail.mat
%
% 运行方式：
%   1) 直接运行本脚本，使用 Reuters-1200 和默认 OT+GW 搜索范围。
%   2) 若需快速调试，可在运行前定义较小配置：
%      gridConfig = struct( ...
%          'betaList', [10, 100], ...
%          'lambdaList', [0, 0.1], ...
%          'numRuns', 1, ...
%          'evaluationOptions', struct('numRuns', 1, 'kmeansReplicates', 1));
%      run('grid_search_reuters_bestacc.m');
%
% 参数说明：
%   betaList:
%       algo_qp 中锚图 Frobenius 正则权重候选集合。beta 越大，锚图连接
%       会更平滑、更保守；Reuters-1200 规模较小但视图较多，默认覆盖
%       1 到 1000 的对数候选，兼顾欠正则和过正则区域。
%   lambdaList:
%       在 OT+GW 后端中解释为 lambda_s，即 GW 结构代价权重候选集合。
%       0 表示 feature-only OT 消融；0.05 到 0.5 对应 Markdown 推荐的
%       轻量结构正则搜索范围。
%   numRuns:
%       每个 beta/lambda_s 组合重复运行次数。每次运行会固定 seed 并重新
%       预计算 HBNC 锚点，结果报告均值和标准差。
%   baseSeed:
%       第一次重复实验的随机种子，第 r 次重复使用 baseSeed+r-1。
%   sampleSize:
%       抽样调试规模。Reuters-1200 本身只有 1200 个样本，默认不抽样。
%   alignmentOptions.method:
%       'otgw' 表示启用 Sinkhorn OT + 轻量 GW 结构修正；'qtgw' 为同义别名。
%   alignmentOptions.structureNeighbor:
%       K_g，每个锚点结构图保留的近邻数。默认 10，避免结构矩阵过密。
%   alignmentOptions.topL:
%       L，每个源锚点映射到基准锚点时保留的最大目标数。默认 3，用于
%       保持映射稀疏并控制 Z_v Q_v 的计算量。
%   alignmentOptions.numStructIter:
%       T_struct，GW 结构代价线性修正轮数。默认 1，符合轻量化设计。
%   alignmentOptions.eta:
%       Sinkhorn 熵正则比例，epsilon=eta*median(C)。默认 0.05。
%   alignmentOptions.sinkhornMaxIter:
%       Sinkhorn 最大迭代次数。默认 50，在锚点级 OT 上通常足够。
%   alignmentOptions.sinkhornTol:
%       Sinkhorn 尺度向量收敛阈值。默认 1e-6。
%   alignmentOptions.useUnbalanced:
%       是否使用非平衡 OT。默认 false；若发现锚点质量差异很大，可设 true。
%   alignmentOptions.rhoRatio:
%       非平衡 OT 中 rho/epsilon 的比例。默认 10，仅在 useUnbalanced=true 时生效。
%   alignmentOptions.minMass:
%       锚点质量和 Sinkhorn 分母的数值下界，默认 1e-12。
%   alignmentOptions.costEps:
%       代价归一化和结构归一化中的 eps 保护项，默认 1e-12。
%   evaluationOptions:
%       控制最终谱嵌入上 k-means 的重复次数、每次 k-means 的 Replicates、
%       最大迭代次数、是否复用已有并行池和评价随机种子。
%
% 潜在影响：
%   本脚本将原 Reuters 全量搜索入口替换为 Reuters-1200 的 OT+GW 搜索。
%   若需要跑全量 Reuters，可在运行前覆盖 gridConfig.datasetName='Reuters'，
%   同时适当放宽 betaList、numRuns 和评价次数。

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
defaultGridConfig.betaList = [1, 3, 10, 30, 100, 300, 1000];
defaultGridConfig.lambdaList = [0, 0.05, 0.1, 0.2, 0.5];
defaultGridConfig.numRuns = 5;
defaultGridConfig.baseSeed = 1;
defaultGridConfig.sampleSize = [];
defaultGridConfig.saveDir = fullfile(scriptDir, 'res');
defaultGridConfig.savePrefix = 'grid_search_reuters1200_otgw_bestacc';
defaultGridConfig.saveResults = true;
defaultGridConfig.saveSmokeResults = false;
defaultGridConfig.enableNeighborParallel = false;
defaultGridConfig.autoCreateParallelPool = false;
defaultGridConfig.parallelProfile = 'Processes';
defaultGridConfig.alignmentOptions = struct( ...
    'method', 'otgw', ...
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
fprintf(['使用 Reuters-1200 OT+GW 网格搜索配置：beta=%s, lambda_s=%s, ', ...
    'numRuns=%d, baseSeed=%d, sampleSize=%s\n'], ...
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
