function [S,T,alignmentInfo] = aligned(Z,c,target_view,alignmentOptions)
%ALIGNED 将不同视图锚图对齐到基准视图锚点空间。
%   [S,T] = ALIGNED(Z,c,target_view) 默认使用非平衡最优传输
%   (Unbalanced Optimal Transport, UOT) 学习矩形软映射，允许多余或低质量
%   anchors 只传输部分质量，避免被强制硬匹配到语义不相近的基准 anchors。
%
%   [S,T,alignmentInfo] = ALIGNED(...) 额外返回每个视图的 OT 参数、边缘
%   偏差、传输质量和截断信息，便于实验记录与调试。
%
%   输入参数：
%       Z                - V x 1 或 1 x V 的 cell，第 v 个元素为 m_v x n
%                          锚图；每行对应一个 anchor，每列对应一个样本。
%       c                - UOT 模式下表示 rho/epsilon 的边缘松弛倍率；
%                          推荐取 5、10 或 20。数值越大越接近平衡 OT，
%                          数值越小越允许低质量 anchors 少传输质量。
%                          若 method='dspfp'，该参数保留为 DSPFP 关系项权重。
%       target_view      - 基准视图编号，取值范围为 1 到 V。
%       alignmentOptions - 可选结构体，控制对齐方式和 UOT 参数：
%           method       - 'uot' 或 'dspfp'。默认 'uot'。
%           entropyScale - epsilon = entropyScale * median(C)，控制熵正则
%                          强度；默认 0.05，不建议作为主网格参数。
%           rhoRatio     - rho/epsilon。默认使用输入 c；若设置该字段则覆盖 c。
%           topK         - 每个源 anchor 只保留最可信的 topK 个基准 anchors；
%                          默认 3，用于保持映射稀疏。
%           maxIter      - UOT Sinkhorn 最大迭代次数，默认 30。
%           tol          - Sinkhorn 标度向量收敛阈值，默认 1e-6。
%           minEpsilon   - epsilon 下界，默认 1e-3，防止核矩阵数值下溢。
%           minCost      - cost 下界，默认 0，防止极端相似锚点导致零代价。
%           maxColumnMass- 单个源 anchor 的最大保留质量比例，默认 1。
%
%   输出参数：
%       S             - m_b x n 的融合锚图，m_b 为基准视图锚点数。
%       T             - V x 1 cell，第 v 个元素为 m_b x m_v 的对齐映射。
%       alignmentInfo - 结构体，记录每个视图的对齐诊断信息。
%
%   维度说明：
%       若 Z{v} 为 m_v x n，则 T{v} * Z{v} 的尺寸为 m_b x n，可与
%       基准锚图相加融合。UOT 映射中 T{v} 的第 a 列表示源 anchor a
%       被分配到各基准 anchors 的质量比例。
%
%   注意事项：
%       1. UOT 不要求 m_v 与 m_b 相同，天然支持异构锚点数。
%       2. 低质量源 anchors 可获得小于 1 的列质量，融合前会被自然降权。
%       3. 每个视图对齐后都会做列归一化，保证融合锚图非负且列和为 1。
%
%   See also DSPFP

    if nargin < 4
        alignmentOptions = struct();
    end

    localValidateInputs(Z, c, target_view);
    options = localMergeAlignmentOptions(c, alignmentOptions);
    localValidateAlignmentOptions(options);

    numview = numel(Z);
    baseGraph = localNormalizeAnchorGraphColumns(Z{target_view});
    baseAnchorCount = size(baseGraph, 1);
    T = cell(numview, 1);
    S = baseGraph;
    T{target_view} = eye(baseAnchorCount);

    needInfo = nargout >= 3;
    if needInfo
        alignmentInfo = struct();
        alignmentInfo.method = options.method;
        alignmentInfo.targetView = target_view;
        alignmentInfo.numView = numview;
        alignmentInfo.baseAnchorCount = baseAnchorCount;
        alignmentInfo.options = options;
        alignmentInfo.viewInfo = cell(numview, 1);
        alignmentInfo.viewInfo{target_view} = localBuildBaseInfo( ...
            target_view, baseAnchorCount, options.method);
    else
        alignmentInfo = [];
    end

    for nv = 1:numview
        if nv == target_view
            continue;
        end

        viewGraph = localNormalizeAnchorGraphColumns(Z{nv});
        switch options.method
            case 'uot'
                [weightMatrix, viewInfo] = localBuildUOTWeightMatrix( ...
                    baseGraph, viewGraph, options);
            case 'dspfp'
                [weightMatrix, viewInfo] = localBuildDSPFPWeightMatrix( ...
                    baseGraph, viewGraph, c, needInfo);
            otherwise
                error('未知的对齐方式：%s。', options.method);
        end

        alignedGraph = weightMatrix * viewGraph;
        alignedGraph = localNormalizeAnchorGraphColumns(alignedGraph);

        T{nv} = weightMatrix;
        S = S + alignedGraph;

        if needInfo
            viewInfo.viewIndex = nv;
            viewInfo.viewAnchorCount = size(viewGraph, 1);
            alignmentInfo.viewInfo{nv} = viewInfo;
        end
    end

    S = S / numview;
    S = localNormalizeAnchorGraphColumns(S);
end

function options = localMergeAlignmentOptions(c, userOptions)
% LOCALMERGEALIGNMENTOPTIONS 合并 UOT 默认参数和用户覆盖项。

    options = struct();
    options.method = 'uot';
    options.entropyScale = 0.05;
    options.rhoRatio = c;
    options.topK = 3;
    options.maxIter = 30;
    options.tol = 1e-6;
    options.minEpsilon = 1e-3;
    options.minCost = 0;
    options.maxColumnMass = 1;

    if isempty(userOptions)
        return;
    end
    if ~isstruct(userOptions)
        error('alignmentOptions 必须为结构体。');
    end

    optionFields = fieldnames(userOptions);
    for fieldIdx = 1:numel(optionFields)
        fieldName = optionFields{fieldIdx};
        options.(fieldName) = userOptions.(fieldName);
    end
    if isempty(options.rhoRatio)
        options.rhoRatio = c;
    end
    options.method = lower(char(options.method));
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

function localValidateAlignmentOptions(options)
% LOCALVALIDATEALIGNMENTOPTIONS 检查 UOT 与回退匹配参数。

    validMethods = {'uot', 'dspfp'};
    if ~ismember(options.method, validMethods)
        error('alignmentOptions.method 必须为 ''uot'' 或 ''dspfp''。');
    end
    if ~isscalar(options.entropyScale) || ~isnumeric(options.entropyScale) || ...
            ~isfinite(options.entropyScale) || options.entropyScale <= 0
        error('alignmentOptions.entropyScale 必须为有限正数。');
    end
    if ~isscalar(options.rhoRatio) || ~isnumeric(options.rhoRatio) || ...
            ~isfinite(options.rhoRatio) || options.rhoRatio <= 0
        error('alignmentOptions.rhoRatio 必须为有限正数。');
    end
    if ~isscalar(options.topK) || ~isnumeric(options.topK) || ...
            ~isfinite(options.topK) || options.topK < 1 || floor(options.topK) ~= options.topK
        error('alignmentOptions.topK 必须为正整数。');
    end
    if ~isscalar(options.maxIter) || ~isnumeric(options.maxIter) || ...
            ~isfinite(options.maxIter) || options.maxIter < 1 || floor(options.maxIter) ~= options.maxIter
        error('alignmentOptions.maxIter 必须为正整数。');
    end
    if ~isscalar(options.tol) || ~isnumeric(options.tol) || ...
            ~isfinite(options.tol) || options.tol <= 0
        error('alignmentOptions.tol 必须为有限正数。');
    end
    if ~isscalar(options.minEpsilon) || ~isnumeric(options.minEpsilon) || ...
            ~isfinite(options.minEpsilon) || options.minEpsilon <= 0
        error('alignmentOptions.minEpsilon 必须为有限正数。');
    end
    if ~isscalar(options.minCost) || ~isnumeric(options.minCost) || ...
            ~isfinite(options.minCost) || options.minCost < 0
        error('alignmentOptions.minCost 必须为有限非负数。');
    end
    if ~isscalar(options.maxColumnMass) || ~isnumeric(options.maxColumnMass) || ...
            ~isfinite(options.maxColumnMass) || options.maxColumnMass <= 0
        error('alignmentOptions.maxColumnMass 必须为有限正数。');
    end
end

function [weightMatrix, viewInfo] = localBuildUOTWeightMatrix(baseGraph, viewGraph, options)
% LOCALBUILDUOTWEIGHTMATRIX 使用 UOT 构造源 anchors 到基准 anchors 的软映射。

    costMatrix = localComputeAnchorCost(viewGraph, baseGraph, options.minCost);
    sourcePrior = localComputeAnchorPrior(viewGraph);
    targetPrior = localComputeAnchorPrior(baseGraph);
    epsilonValue = localSelectEntropy(costMatrix, options);
    rhoValue = options.rhoRatio * epsilonValue;

    [transportPlan, sinkhornInfo] = localUnbalancedSinkhorn( ...
        costMatrix, sourcePrior, targetPrior, epsilonValue, rhoValue, options);
    weightMatrix = localTransportToWeightMatrix( ...
        transportPlan, sourcePrior, options.topK, options.maxColumnMass);

    viewInfo = struct();
    viewInfo.alignMode = 'unbalancedOT';
    viewInfo.costMedian = median(costMatrix(:));
    viewInfo.epsilon = epsilonValue;
    viewInfo.rho = rhoValue;
    viewInfo.rhoRatio = options.rhoRatio;
    viewInfo.topK = options.topK;
    viewInfo.transportMass = sum(transportPlan(:));
    viewInfo.sourceMarginalL1 = sum(abs(sum(transportPlan, 2) - sourcePrior));
    viewInfo.targetMarginalL1 = sum(abs(sum(transportPlan, 1)' - targetPrior));
    viewInfo.columnMass = sum(weightMatrix, 1);
    viewInfo.sinkhornInfo = sinkhornInfo;
end

function costMatrix = localComputeAnchorCost(sourceGraph, targetGraph, minCost)
% LOCALCOMPUTEANCHORCOST 以锚图关系向量余弦距离构造 OT 代价矩阵。

    innerProduct = sourceGraph * targetGraph';
    sourceNorm = sqrt(sum(sourceGraph.^2, 2));
    targetNorm = sqrt(sum(targetGraph.^2, 2));
    denominator = max(sourceNorm * targetNorm', eps);
    similarityMatrix = innerProduct ./ denominator;
    similarityMatrix(~isfinite(similarityMatrix)) = 0;
    similarityMatrix = min(max(similarityMatrix, 0), 1);

    costMatrix = 1 - similarityMatrix;
    costMatrix(~isfinite(costMatrix)) = 1;
    costMatrix = max(costMatrix, minCost);
end

function prior = localComputeAnchorPrior(anchorGraph)
% LOCALCOMPUTEANCHORPRIOR 根据 anchor 覆盖质量估计离散边缘分布。

    prior = sum(anchorGraph, 2);
    prior(~isfinite(prior)) = 0;
    prior = max(prior, 0);
    priorSum = sum(prior);
    if priorSum <= eps
        prior = ones(size(anchorGraph, 1), 1) / size(anchorGraph, 1);
    else
        prior = prior / priorSum;
    end
    prior = max(prior, eps);
    prior = prior / sum(prior);
end

function epsilonValue = localSelectEntropy(costMatrix, options)
% LOCALSELECTENTROPY 根据代价矩阵自适应选择 Sinkhorn 熵正则强度。

    finiteCost = costMatrix(isfinite(costMatrix));
    positiveCost = finiteCost(finiteCost > options.minCost + eps);
    if isempty(positiveCost)
        costScale = median(finiteCost(:));
    else
        costScale = median(positiveCost(:));
    end
    if isempty(costScale) || ~isfinite(costScale) || costScale <= eps
        costScale = 1;
    end
    epsilonValue = max(options.entropyScale * costScale, options.minEpsilon);
end

function [transportPlan, info] = localUnbalancedSinkhorn(costMatrix, sourcePrior, targetPrior, epsilonValue, rhoValue, options)
% LOCALUNBALANCEDSINKHORN 求解带 KL 边缘松弛的熵正则 UOT。

    kernel = exp(-costMatrix / max(epsilonValue, eps));
    kernel(~isfinite(kernel)) = 0;
    kernel = max(kernel, realmin);

    tau = rhoValue / (rhoValue + epsilonValue);
    sourceScale = ones(size(sourcePrior));
    targetScale = ones(size(targetPrior));
    residual = inf;

    for iter = 1:options.maxIter
        oldSourceScale = sourceScale;
        oldTargetScale = targetScale;

        sourceDenominator = max(kernel * targetScale, realmin);
        sourceScale = (sourcePrior ./ sourceDenominator) .^ tau;

        targetDenominator = max(kernel' * sourceScale, realmin);
        targetScale = (targetPrior ./ targetDenominator) .^ tau;

        sourceScale(~isfinite(sourceScale)) = 0;
        targetScale(~isfinite(targetScale)) = 0;
        sourceScale = max(sourceScale, realmin);
        targetScale = max(targetScale, realmin);

        residual = max([abs(sourceScale - oldSourceScale); abs(targetScale - oldTargetScale)]);
        if residual <= options.tol
            break;
        end
    end

    transportPlan = bsxfun(@times, sourceScale, bsxfun(@times, kernel, targetScale'));
    transportPlan(~isfinite(transportPlan)) = 0;
    transportPlan = max(transportPlan, 0);

    info = struct();
    info.numIter = iter;
    info.residual = residual;
    info.tau = tau;
end

function weightMatrix = localTransportToWeightMatrix(transportPlan, sourcePrior, topK, maxColumnMass)
% LOCALTRANSPORTTOWEIGHTMATRIX 将源到基准的传输计划转成 m_b x m_v 对齐矩阵。

    [sourceAnchorCount, targetAnchorCount] = size(transportPlan);
    weightMatrix = zeros(targetAnchorCount, sourceAnchorCount);
    keepCount = min(topK, targetAnchorCount);
    sourceMass = sum(transportPlan, 2);

    for sourceIdx = 1:sourceAnchorCount
        columnMass = sourceMass(sourceIdx) / max(sourcePrior(sourceIdx), eps);
        columnMass = min(max(columnMass, 0), maxColumnMass);
        if columnMass <= eps
            continue;
        end

        sourceRow = transportPlan(sourceIdx, :);
        [sortedWeight, sortedIndex] = sort(sourceRow, 'descend');
        keptIndex = sortedIndex(1:keepCount);
        keptWeight = sortedWeight(1:keepCount);
        keptSum = sum(keptWeight);
        if keptSum <= eps
            [~, bestIndex] = max(sourceRow);
            keptIndex = bestIndex;
            keptWeight = 1;
            keptSum = 1;
        end
        weightMatrix(keptIndex, sourceIdx) = columnMass * keptWeight / keptSum;
    end

    if any(~isfinite(weightMatrix(:))) || any(weightMatrix(:) < -sqrt(eps))
        error('UOT 映射矩阵出现非法数值，请检查 epsilon、rhoRatio 或锚图输入。');
    end
end

function [weightMatrix, viewInfo] = localBuildDSPFPWeightMatrix(baseGraph, viewGraph, c, needInfo)
% LOCALBUILDDSPFPWEIGHTMATRIX 保留原 DSPFP 硬匹配作为兼容回退。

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
    [weightMatrix, alignMode] = localBuildLegacyWeightMatrix(edgeMask, similarityMatrix);

    viewInfo = localBuildLegacyViewInfo(alignMode, repairInfo, pairInfo);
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

function [weightMatrix, alignMode] = localBuildLegacyWeightMatrix(edgeMask, similarityMatrix)
% LOCALBUILDLEGACYWEIGHTMATRIX 根据锚点数关系构造旧版一对多或多对一映射。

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

function baseInfo = localBuildBaseInfo(viewIndex, baseAnchorCount, method)
% LOCALBUILDBASEINFO 记录基准视图信息。

    baseInfo = struct();
    baseInfo.viewIndex = viewIndex;
    baseInfo.viewAnchorCount = baseAnchorCount;
    baseInfo.alignMode = 'baseView';
    baseInfo.method = method;
    baseInfo.transportMass = 1;
    baseInfo.sourceMarginalL1 = 0;
    baseInfo.targetMarginalL1 = 0;
end

function viewInfo = localBuildLegacyViewInfo(alignMode, repairInfo, pairInfo)
% LOCALBUILDLEGACYVIEWINFO 记录旧版 DSPFP 对齐诊断信息。

    viewInfo = struct();
    viewInfo.alignMode = alignMode;
    viewInfo.uncoveredBaseBefore = repairInfo.uncoveredBaseBefore;
    viewInfo.uncoveredViewBefore = repairInfo.uncoveredViewBefore;
    viewInfo.addedBaseEdges = repairInfo.addedBaseEdges;
    viewInfo.addedViewEdges = repairInfo.addedViewEdges;
    viewInfo.baseCoverAfter = repairInfo.baseCoverAfter;
    viewInfo.viewCoverAfter = repairInfo.viewCoverAfter;
    viewInfo.dspfpInfo = pairInfo;
end
