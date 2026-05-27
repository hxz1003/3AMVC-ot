% GRID_SEARCH_FORESTTYPES_BESTACC
% 用途：
%   对 ForestTypes 数据集执行 beta 和 eta 的网格搜索，并以平均 ACC
%   作为最优参数选择准则。eta 是 Sparse Rectangular OT Alignment 的
%   熵正则比例，直接传给 aligned.m，不再由旧 lambda 映射得到。
%   eta 越小对齐越尖锐，eta 越大对齐越平滑。
%
% 输入说明：
%   默认读取 dataset/ForestTypes.mat，要求数据集中包含 X 和 Y/gnd/gt/y
%   标签字段。可在运行前通过工作区变量 gridConfig 覆盖默认配置。
%
% 输出结果：
%   - res/grid_search_foresttypes_bestacc_summary.csv
%   - res/grid_search_foresttypes_bestacc_detail.mat
%
% 运行方式：
%   1) 直接运行本脚本，使用默认搜索范围。
%   2) 若需快速烟雾测试，可在运行前设置：
%      gridConfig = struct('betaList', 100, 'etaList', 0.05, ...
%          'numRuns', 1, 'savePrefix', 'smoke_foresttypes');
%      run('grid_search_foresttypes_bestacc.m');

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
% 粗网格结果显示 ForestTypes 在 beta=100 附近最优，beta=10 和
% beta=1000 均明显下降，因此这里围绕 100 做局部细化。
defaultGridConfig.betaList = [40, 60, 80, 100, 120, 150, 200, 300];
% 旧结果中的 lambda=100 对应 eta=0.1 且 ACC 最优，lambda=1e4
% 对应 eta=0.05 且性能接近。因此保留 0.05 到 0.1 的主区间，
% 并向更平滑的 0.12、0.15 轻微外扩。
defaultGridConfig.etaList = [0.04, 0.05, 0.0666667, 0.08, 0.1, 0.12, 0.15];
defaultGridConfig.numRuns = 2;
defaultGridConfig.baseSeed = 1;
defaultGridConfig.sampleSize = [];
defaultGridConfig.saveDir = fullfile(scriptDir, 'res');
defaultGridConfig.savePrefix = 'grid_search_foresttypes_bestacc';
defaultGridConfig.saveResults = true;
defaultGridConfig.saveSmokeResults = false;
defaultGridConfig.enableNeighborParallel = false;
defaultGridConfig.autoCreateParallelPool = false;
defaultGridConfig.parallelProfile = 'Processes';
defaultGridConfig.evaluationOptions = struct( ...
    'numRuns', 50, ...
    'kmeansReplicates', 3, ...
    'kmeansMaxIter', 100, ...
    'useParallel', false, ...
    'baseSeed', 1);

if exist('gridConfig', 'var') && isstruct(gridConfig)
    userGridConfig = gridConfig;
else
    userGridConfig = struct();
end

gridConfig = localMergeGridConfig(defaultGridConfig, userGridConfig);
fprintf('使用 ForestTypes 网格搜索配置：beta=%s, eta=%s, numRuns=%d\n', ...
    mat2str(gridConfig.betaList), mat2str(gridConfig.etaList), gridConfig.numRuns);

run(fullfile(scriptDir, 'grid_search_caltech256_bestacc.m'));

function config = localMergeGridConfig(defaultConfig, userConfig)
% LOCALMERGEGRIDCONFIG 合并默认配置和用户覆盖项。

    config = defaultConfig;
    userFields = fieldnames(userConfig);
    for fieldIdx = 1:numel(userFields)
        fieldName = userFields{fieldIdx};
        if strcmp(fieldName, 'evaluationOptions') && isstruct(userConfig.(fieldName))
            config.evaluationOptions = localMergeGridConfig( ...
                config.evaluationOptions, userConfig.(fieldName));
        else
            config.(fieldName) = userConfig.(fieldName);
        end
    end
end

