% GRID_SEARCH_REUTERS_1200_BESTACC
% 用途：
%   对 Reuters-1200 数据集执行 beta 和 eta 的网格搜索，并以平均 ACC
%   作为最优参数选择准则。eta 是 Sparse Rectangular OT Alignment 的
%   熵正则比例，直接传给 aligned.m，不再由旧 lambda 映射得到。
%   eta 越小对齐越尖锐，eta 越大对齐越平滑。
%
% 输入说明：
%   默认读取 dataset/Reuters-1200.mat，要求数据集中包含 X 和 Y/gnd/gt/y
%   标签字段。Reuters-1200.mat 使用小写 y，已由 load_mvc_dataset 兼容。
%
% 输出结果：
%   - res/grid_search_reuters_1200_bestacc_summary.csv
%   - res/grid_search_reuters_1200_bestacc_detail.mat
%
% 运行方式：
%   1) 直接运行本脚本，使用默认搜索范围。
%   2) 若需快速烟雾测试，可在运行前设置：
%      gridConfig = struct('betaList', 100, 'etaList', 0.05, ...
%          'numRuns', 1, 'savePrefix', 'smoke_reuters_1200', ...
%          'evaluationOptions', struct('numRuns', 1, 'kmeansReplicates', 1));
%      run('grid_search_reuters_1200_bestacc.m');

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
% 粗网格结果显示 Reuters-1200 在 beta=1000 附近最优，beta=100 次优，
% 因此本轮围绕 1000 细化并向更大的 beta 外扩。
defaultGridConfig.betaList = [500, 800, 1000, 1200, 1500, 2000, 3000];
% 旧结果中的 lambda=1000 对应 eta≈0.0666667 且 ACC 最优，
% lambda=1e4/1e5 对应 0.05/0.04 且性能接近。这里围绕 0.0666667 细化。
defaultGridConfig.etaList = [0.04, 0.05, 0.06, 0.0666667, 0.075, 0.085, 0.1];
defaultGridConfig.numRuns = 2;
defaultGridConfig.baseSeed = 1;
defaultGridConfig.sampleSize = [];
defaultGridConfig.saveDir = fullfile(scriptDir, 'res');
defaultGridConfig.savePrefix = 'grid_search_reuters_1200_bestacc';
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
fprintf('使用 Reuters-1200 网格搜索配置：beta=%s, eta=%s, numRuns=%d\n', ...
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

