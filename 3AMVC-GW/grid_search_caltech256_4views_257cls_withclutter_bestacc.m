% GRID_SEARCH_CALTECH256_4VIEWS_257CLS_WITHCLUTTER_BESTACC
% 用途：
%   对 Caltech256_4Views_257cls_withClutter 数据集执行 beta 和 GW 结构
%   权重 lambda_s 的小规模超参数搜索，以平均 ACC 作为最优参数选择准则，
%   并保存完整评价指标。
%
% 输入说明：
%   默认读取 dataset/Caltech256_4Views_257cls_withClutter.mat，要求数据集中
%   包含 X 和 Y 或 gnd 字段。可在运行前通过工作区变量 gridConfig 覆盖参数。
%
% 输出说明：
%   - res/grid_search_caltech256_4views_257cls_withclutter_refined4_bestacc_summary.csv
%   - res/grid_search_caltech256_4views_257cls_withclutter_refined4_bestacc_detail.mat
%
% 运行方式：
%   1) 直接运行本脚本，默认搜索 9 x 9 共 81 组细化参数。
%   2) 如需扩大搜索，可先定义 gridConfig，例如：
%      gridConfig = struct( ...
%          'betaList', [10, 100, 1000], ...
%          'lambdaList', [0, 0.1, 0.2], ...
%          'numRuns', 1, ...
%          'sampleSize', [], ...
%          'evaluationOptions', struct('numRuns', 20, 'kmeansReplicates', 2));
%      run('grid_search_caltech256_4views_257cls_withclutter_bestacc.m');
%   3) 如只需快速检查脚本是否能跑通，可设置 sampleSize，例如：
%      gridConfig = struct('sampleSize', 800, ...
%          'betaList', 100, 'lambdaList', 0.1, ...
%          'evaluationOptions', struct('numRuns', 1, 'kmeansReplicates', 1));
%      run('grid_search_caltech256_4views_257cls_withclutter_bestacc.m');
%      抽样调试运行默认不保存 summary/detail 文件。
%
% 潜在影响：
%   该脚本不修改核心算法，只复用 grid_search_caltech256_bestacc.m 的搜索流程。
%   由于数据集较大，默认关闭 Neighbor 和评价阶段的并行池自动创建，降低内存峰值。
%   sampleSize 默认为空，表示正式搜索时使用全量数据；抽样结果只适合调试。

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
defaultGridConfig.datasetName = 'Caltech256_4Views_257cls_withClutter';
% beta 控制锚图 Frobenius 正则强度，保留历史较优的局部细化候选。
defaultGridConfig.betaList = [22, 24, 26, 28, 30, 32, 34, 36, 40];
% lambdaList 在 QT+GW 后端中表示 lambda_s；0 是 feature-only OT 消融。
defaultGridConfig.lambdaList = [0, 0.05, 0.1, 0.2, 0.5];
defaultGridConfig.numRuns = 1;
defaultGridConfig.baseSeed = 1;
defaultGridConfig.sampleSize = [];
defaultGridConfig.saveDir = fullfile(scriptDir, 'res');
defaultGridConfig.savePrefix = 'grid_search_caltech256_4views_257cls_withclutter_qtgw_bestacc';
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

gridConfig = localMergeSmallGridConfig(defaultGridConfig, userGridConfig);
fprintf('使用 Caltech256_4Views_257cls_withClutter QT+GW 小网格搜索配置：beta=%s, lambda_s=%s\n', ...
    mat2str(gridConfig.betaList), mat2str(gridConfig.lambdaList));
fprintf('外层重复次数=%d，kmeans 评价次数=%d，kmeans Replicates=%d\n', ...
    gridConfig.numRuns, gridConfig.evaluationOptions.numRuns, ...
    gridConfig.evaluationOptions.kmeansReplicates);

run(fullfile(scriptDir, 'grid_search_caltech256_bestacc.m'));

function config = localMergeSmallGridConfig(defaultConfig, userConfig)
% LOCALMERGESMALLGRIDCONFIG 合并默认配置和用户覆盖项。

    config = defaultConfig;
    userFields = fieldnames(userConfig);
    for fieldIdx = 1:numel(userFields)
        fieldName = userFields{fieldIdx};
        if isfield(config, fieldName) && isstruct(config.(fieldName)) && isstruct(userConfig.(fieldName))
            config.(fieldName) = localMergeSmallGridConfig( ...
                config.(fieldName), userConfig.(fieldName));
        else
            config.(fieldName) = userConfig.(fieldName);
        end
    end
end
