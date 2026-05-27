function [S,T,alignmentInfo] = aligned(Z,c,target_view,options)
%ALIGNED 将不同视图锚图对齐到基准视图锚点空间。
%   [S,T] = ALIGNED(Z,c,target_view) 以 target_view 指定的视图为基准，
%   先通过 DSPFP 学习结构保持硬匹配，再对未覆盖的基准锚点补充最相似
%   候选边，并在候选边上按锚图关系向量相似度构造加权映射。
%
%   [S,T] = ALIGNED(...,options) 可通过 options.method 切换对齐后端：
%       'dspfp' - 默认值，沿用原始 3AMVC 的投影固定点硬匹配。
%       'otgw'  - 使用轻量 OT+GW 软传输对齐，c 解释为结构权重 lambda_s。
%       'qtgw'  - 'otgw' 的别名，用于兼容“QT+GW”命名。
%
%   输入参数：
%       Z           - V x 1 或 1 x V 的 cell，第 v 个元素为 m_v x n 锚图，
%                     每行对应一个锚点，每列对应一个样本。
%       c           - 对 dspfp 为跨视图关系项正则权重；对 otgw/qtgw 为
%                     GW 结构代价权重 lambda_s，必须为有限非负数。
%       target_view - 基准视图编号，取值范围为 1 到 V。
%       options     - 可选结构体。method='otgw' 时支持 structureNeighbor、
%                     topL、numStructIter、eta、sinkhornMaxIter 等字段，
%                     具体含义见 aligned_otgw.m。
%
%   输出参数：
%       S             - m_b x n 的融合锚图，m_b 为基准视图锚点数。
%       T             - V x 1 cell，第 v 个元素为 m_b x m_v 的对齐映射。
%       alignmentInfo - 可选结构体，记录每个视图的覆盖修复和归一化方式。
%
%   维度说明：
%       若 Z{v} 为 m_v x n，则 T{v} * Z{v} 的尺寸为 m_b x n，可与
%       基准锚图相加融合。
%
%   注意事项：
%       1. 当 m_v < m_b 时，覆盖修复可能使同一个非基准锚点分配到多个
%          基准锚点，权重按非基准锚点方向归一化，实现一对多分配。
%       2. 当 m_v >= m_b 时，多个非基准锚点可汇聚到同一基准锚点，
%          权重按基准锚点方向归一化，实现多对一加权聚合。
%       3. 每次对齐后都会做列归一化，保证样本到锚点的关系非负且列和为 1。
%
%   See also DSPFP, ALIGNED_OTGW

    if nargin < 4 || ~isstruct(options)
        options = struct();
    end
    alignmentMethod = localGetAlignmentMethod(options);
    if strcmp(alignmentMethod, 'otgw') || strcmp(alignmentMethod, 'qtgw')
        [S,T,alignmentInfo] = aligned_otgw(Z, c, target_view, options);
        return;
    elseif ~strcmp(alignmentMethod, 'dspfp')
        error('未知对齐方法：%s。当前支持 dspfp、otgw 和 qtgw。', alignmentMethod);
    end

    localValidateInputs(Z, c, target_view);

    numview = numel(Z);
    baseGraph = localNormalizeAnchorGraphColumns(Z{target_view});
    baseAnchorCount = size(baseGraph, 1);
    T = cell(numview, 1);
    S = baseGraph;
    T{target_view} = eye(baseAnchorCount);

    needInfo = nargout >= 3;
    if needInfo
        alignmentInfo = struct();
        alignmentInfo.targetView = target_view;
        alignmentInfo.numView = numview;
        alignmentInfo.baseAnchorCount = baseAnchorCount;
        alignmentInfo.viewInfo = cell(numview, 1);
        alignmentInfo.viewInfo{target_view} = localBuildBaseInfo(target_view, baseAnchorCount);
    else
        alignmentInfo = [];
    end

    for nv = 1:numview
        if nv == target_view
            continue;
        end

        viewGraph = localNormalizeAnchorGraphColumns(Z{nv});
        viewAnchorCount = size(viewGraph, 1);

        K = baseGraph * viewGraph';
        S1 = baseGraph * baseGraph';
        S2 = viewGraph * viewGraph';
        if needInfo
            [hardMatch, pairInfo] = DSPFP(S1, S2, K, c);
        else
            hardMatch = DSPFP(S1, S2, K, c);
            pairInfo = [];
        end

        similarityMatrix = localComputeAnchorGraphSimilarity(baseGraph, viewGraph, K);
        [edgeMask, repairInfo] = localRepairCoverage(hardMatch, similarityMatrix);
        [weightMatrix, alignMode] = localBuildWeightMatrix(edgeMask, similarityMatrix);

        alignedGraph = weightMatrix * viewGraph;
        alignedGraph = localNormalizeAnchorGraphColumns(alignedGraph);

        T{nv} = weightMatrix;
        S = S + alignedGraph;

        if needInfo
            alignmentInfo.viewInfo{nv} = localBuildViewInfo( ...
                nv, viewAnchorCount, alignMode, repairInfo, pairInfo);
        end
    end

    S = S / numview;
    S = localNormalizeAnchorGraphColumns(S);
end

function alignmentMethod = localGetAlignmentMethod(options)
% LOCALGETALIGNMENTMETHOD 解析对齐后端名称，默认使用 DSPFP。

    alignmentMethod = 'dspfp';
    if isfield(options, 'method')
        alignmentMethod = char(options.method);
    elseif isfield(options, 'alignmentMethod')
        alignmentMethod = char(options.alignmentMethod);
    end
    alignmentMethod = lower(strtrim(alignmentMethod));
end

function localValidateInputs(Z, c, target_view)
% LOCALVALIDATEINPUTS 检查锚图 cell、匹配权重和基准视图编号。

    if nargin < 3
        error('aligned 至少需要输入 Z、c 和 target_view。');
    end
    if ~iscell(Z) || isempty(Z)
        error('Z 必须为非空 cell，每个元素为 m_v x n 的锚图矩阵。');
    end
    if ~isnumeric(c) || ~isscalar(c) || ~isfinite(c) || c < 0
        error('c 必须为有限非负标量。');
    end
    if ~isnumeric(target_view) || ~isscalar(target_view) || ...
            target_view < 1 || target_view > numel(Z) || floor(target_view) ~= target_view
        error('target_view 必须为 1 到视图数之间的整数。');
    end

    sampleCount = [];
    for viewIdx = 1:numel(Z)
        currentGraph = Z{viewIdx};
        if isempty(currentGraph) || ~isnumeric(currentGraph) || ~ismatrix(currentGraph)
            error('Z{%d} 必须为非空二维数值矩阵。', viewIdx);
        end
        if any(~isfinite(currentGraph(:)))
            error('Z{%d} 含有 NaN 或 Inf，请先检查锚图学习过程。', viewIdx);
        end
        if any(currentGraph(:) < -sqrt(eps))
            error('Z{%d} 含有明显负值，不满足锚图非负约束。', viewIdx);
        end
        if isempty(sampleCount)
            sampleCount = size(currentGraph, 2);
        elseif size(currentGraph, 2) ~= sampleCount
            error('Z{%d} 的样本数为 %d，与其他视图的样本数 %d 不一致。', ...
                viewIdx, size(currentGraph, 2), sampleCount);
        end
    end
end

function similarityMatrix = localComputeAnchorGraphSimilarity(baseGraph, viewGraph, innerProduct)
% LOCALCOMPUTEANCHORGRAPHSIMILARITY 计算锚图行向量余弦相似度。

    baseNorm = sqrt(sum(baseGraph.^2, 2));
    viewNorm = sqrt(sum(viewGraph.^2, 2));
    denominator = max(baseNorm * viewNorm', eps);
    similarityMatrix = innerProduct ./ denominator;
    similarityMatrix(~isfinite(similarityMatrix)) = 0;
    similarityMatrix = max(similarityMatrix, 0);
end

function [edgeMask, repairInfo] = localRepairCoverage(hardMatch, similarityMatrix)
% LOCALREPAIRCOVERAGE 保留硬匹配边，并为未覆盖锚点补充最高相似度边。

    if ~isequal(size(hardMatch), size(similarityMatrix))
        error('hardMatch 与 similarityMatrix 的尺寸不一致。');
    end

    edgeMask = hardMatch > 0;
    baseCoverBefore = sum(edgeMask, 2);
    viewCoverBefore = sum(edgeMask, 1);
    uncoveredBase = find(baseCoverBefore == 0);
    uncoveredView = find(viewCoverBefore == 0);

    addedBaseEdges = zeros(numel(uncoveredBase), 2);
    for idx = 1:numel(uncoveredBase)
        baseIndex = uncoveredBase(idx);
        [~, bestViewAnchor] = max(similarityMatrix(baseIndex, :));
        edgeMask(baseIndex, bestViewAnchor) = true;
        addedBaseEdges(idx, :) = [baseIndex, bestViewAnchor];
    end

    addedViewEdges = zeros(numel(uncoveredView), 2);
    for idx = 1:numel(uncoveredView)
        viewIndex = uncoveredView(idx);
        [~, bestBaseAnchor] = max(similarityMatrix(:, viewIndex));
        edgeMask(bestBaseAnchor, viewIndex) = true;
        addedViewEdges(idx, :) = [bestBaseAnchor, viewIndex];
    end

    repairInfo = struct();
    repairInfo.uncoveredBaseBefore = uncoveredBase(:)';
    repairInfo.uncoveredViewBefore = uncoveredView(:)';
    repairInfo.addedBaseEdges = addedBaseEdges;
    repairInfo.addedViewEdges = addedViewEdges;
    repairInfo.baseCoverAfter = sum(edgeMask, 2)';
    repairInfo.viewCoverAfter = sum(edgeMask, 1);
end

function [weightMatrix, alignMode] = localBuildWeightMatrix(edgeMask, similarityMatrix)
% LOCALBUILDWEIGHTMATRIX 根据锚点数关系构造一对多或多对一加权映射。

    [baseAnchorCount, viewAnchorCount] = size(edgeMask);
    positiveSimilarity = max(similarityMatrix, 0);
    weightMatrix = zeros(baseAnchorCount, viewAnchorCount);

    if viewAnchorCount < baseAnchorCount
        alignMode = 'oneToManyByViewAnchor';
        for viewIndex = 1:viewAnchorCount
            baseSet = find(edgeMask(:, viewIndex));
            if isempty(baseSet)
                [~, bestBaseAnchor] = max(positiveSimilarity(:, viewIndex));
                baseSet = bestBaseAnchor;
            end
            weights = localNormalizeEdgeWeights(positiveSimilarity(baseSet, viewIndex));
            weightMatrix(baseSet, viewIndex) = weights;
        end
    else
        alignMode = 'manyToOneByBaseAnchor';
        for baseIndex = 1:baseAnchorCount
            viewSet = find(edgeMask(baseIndex, :));
            if isempty(viewSet)
                [~, bestViewAnchor] = max(positiveSimilarity(baseIndex, :));
                viewSet = bestViewAnchor;
            end
            weights = localNormalizeEdgeWeights(positiveSimilarity(baseIndex, viewSet));
            weightMatrix(baseIndex, viewSet) = weights;
        end
    end
end

function weights = localNormalizeEdgeWeights(weights)
% LOCALNORMALIZEEDGEWEIGHTS 将候选边权重归一化，退化时使用均匀权重。

    weights = double(weights(:)');
    weights(~isfinite(weights)) = 0;
    weights = max(weights, 0);
    weightSum = sum(weights);
    if weightSum <= eps
        weights = ones(size(weights)) / max(numel(weights), 1);
    else
        weights = weights / weightSum;
    end
end

function normalizedGraph = localNormalizeAnchorGraphColumns(anchorGraph)
% LOCALNORMALIZEANCHORGRAPHCOLUMNS 归一化锚图列，保持非负和列和为 1。

    normalizedGraph = double(anchorGraph);
    normalizedGraph(~isfinite(normalizedGraph)) = 0;
    normalizedGraph = max(normalizedGraph, 0);

    anchorCount = size(normalizedGraph, 1);
    columnSum = sum(normalizedGraph, 1);
    zeroColumn = columnSum <= eps;
    if any(zeroColumn)
        normalizedGraph(:, zeroColumn) = 1 / anchorCount;
        columnSum = sum(normalizedGraph, 1);
    end
    normalizedGraph = bsxfun(@rdivide, normalizedGraph, max(columnSum, eps));
end

function baseInfo = localBuildBaseInfo(viewIndex, baseAnchorCount)
% LOCALBUILDBASEINFO 记录基准视图信息。

    baseInfo = struct();
    baseInfo.viewIndex = viewIndex;
    baseInfo.viewAnchorCount = baseAnchorCount;
    baseInfo.alignMode = 'baseView';
    baseInfo.uncoveredBaseBefore = [];
    baseInfo.uncoveredViewBefore = [];
    baseInfo.addedBaseEdges = [];
    baseInfo.addedViewEdges = [];
    baseInfo.dspfpInfo = [];
end

function viewInfo = localBuildViewInfo(viewIndex, viewAnchorCount, alignMode, repairInfo, pairInfo)
% LOCALBUILDVIEWINFO 记录非基准视图的对齐诊断信息。

    viewInfo = struct();
    viewInfo.viewIndex = viewIndex;
    viewInfo.viewAnchorCount = viewAnchorCount;
    viewInfo.alignMode = alignMode;
    viewInfo.uncoveredBaseBefore = repairInfo.uncoveredBaseBefore;
    viewInfo.uncoveredViewBefore = repairInfo.uncoveredViewBefore;
    viewInfo.addedBaseEdges = repairInfo.addedBaseEdges;
    viewInfo.addedViewEdges = repairInfo.addedViewEdges;
    viewInfo.baseCoverAfter = repairInfo.baseCoverAfter;
    viewInfo.viewCoverAfter = repairInfo.viewCoverAfter;
    viewInfo.dspfpInfo = pairInfo;
end
