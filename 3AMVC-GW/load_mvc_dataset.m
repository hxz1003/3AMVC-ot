function datasetInfo = load_mvc_dataset(datasetPath)
%LOAD_MVC_DATASET 加载多视图聚类数据集并统一标签字段。
%   datasetInfo = LOAD_MVC_DATASET(datasetPath) 从 .mat 数据集中读取多视图特征
%   X 和标签，并兼容标签字段名为 Y、y、gnd 或 gt 的情况。
%
%   输入参数：
%       datasetPath - 字符串或字符向量，数据集 .mat 文件路径。
%
%   输出参数：
%       datasetInfo - 结构体，包含以下字段：
%           X          - 1 x V 或 V x 1 的 cell，每个元素为 n x d_v 特征矩阵
%           Y          - n x 1 标签列向量
%           labelField - 实际采用的标签字段名
%           numView    - 视图数 V
%           numSample  - 样本数 n
%           numClass   - 类别数
%           datasetPath- 数据集完整路径
%
%   维度说明：
%       若第 v 个视图为 X{v}，则 size(X{v}, 1) 必须等于 numel(Y)。
%
%   注意事项：
%       1. 当前默认支持标签字段名 Y、y、gnd 和 gt。
%       2. 函数只加载 X 和标签字段，避免大数据集中无关变量占用额外内存。
%       3. 函数会检查空数据、类型错误、样本数不一致以及 NaN/Inf。
%
%   See also LOAD, FILEPARTS

    if nargin < 1 || (~ischar(datasetPath) && ~isstring(datasetPath))
        error('datasetPath 必须为字符串或字符向量。');
    end

    datasetPath = char(datasetPath);
    if isempty(strtrim(datasetPath))
        error('datasetPath 不能为空。');
    end
    if ~exist(datasetPath, 'file')
        error('未找到数据集文件：%s', datasetPath);
    end

    fileInfo = whos('-file', datasetPath);
    variableNames = {fileInfo.name};
    if ~ismember('X', variableNames)
        error('数据集 %s 中缺少合法的 X cell 变量。', datasetPath);
    end

    labelCandidates = {'Y', 'y', 'gnd', 'gt'};
    labelField = '';
    for fieldIdx = 1:numel(labelCandidates)
        currentField = labelCandidates{fieldIdx};
        if ismember(currentField, variableNames)
            labelField = currentField;
            break;
        end
    end

    if isempty(labelField)
        error('数据集 %s 中未找到标签字段，当前仅支持字段名：%s。', ...
            datasetPath, strjoin(labelCandidates, ', '));
    end

    rawData = load(datasetPath, 'X', labelField);
    X = rawData.X;
    if ~iscell(X) || isempty(X)
        error('数据集 %s 中缺少合法的 X cell 变量。', datasetPath);
    end

    Y = rawData.(labelField);
    if ~isnumeric(Y) && ~islogical(Y)
        error('数据集 %s 的标签字段 %s 必须为数值或逻辑数组。', datasetPath, labelField);
    end

    Y = double(Y(:));
    if isempty(Y)
        error('数据集 %s 的标签字段 %s 为空。', datasetPath, labelField);
    end
    if any(~isfinite(Y))
        error('数据集 %s 的标签字段 %s 含有 NaN 或 Inf。', datasetPath, labelField);
    end

    numSample = numel(Y);
    numView = numel(X);
    for viewIdx = 1:numView
        Xi = X{viewIdx};
        if isempty(Xi) || ~isnumeric(Xi) || ~ismatrix(Xi)
            error('数据集 %s 的第 %d 个视图不是合法的二维数值矩阵。', datasetPath, viewIdx);
        end
        if size(Xi, 1) ~= numSample
            error('数据集 %s 的第 %d 个视图样本数为 %d，与标签数 %d 不一致。', ...
                datasetPath, viewIdx, size(Xi, 1), numSample);
        end
        if any(~isfinite(Xi(:)))
            error('数据集 %s 的第 %d 个视图含有 NaN 或 Inf。', datasetPath, viewIdx);
        end
    end

    datasetInfo = struct();
    datasetInfo.X = X;
    datasetInfo.Y = Y;
    datasetInfo.labelField = labelField;
    datasetInfo.numView = numView;
    datasetInfo.numSample = numSample;
    datasetInfo.numClass = numel(unique(Y));
    datasetInfo.datasetPath = datasetPath;
end
