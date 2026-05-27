function [S,T,alignmentInfo] = aligned_otgw(Z,lambda_s,target_view,options)
%ALIGNED_OTGW 使用轻量 OT+GW 软传输对齐异构锚图。
%   [S,T] = ALIGNED_OTGW(Z,lambda_s,target_view,options) 以 target_view
%   指定的视图为基准，将其他视图的锚图通过 Sinkhorn 最优传输和一到两轮
%   GW 结构线性修正映射到基准锚点空间，再进行平均融合。
%
%   输入参数：
%       Z           - V x 1 或 1 x V 的 cell，第 v 个元素为 m_v x n 锚图。
%                     m_v 为第 v 个视图的锚点数，n 为样本数。
%       lambda_s    - GW 结构代价权重。lambda_s=0 时退化为 feature-only OT。
%       target_view - 基准视图编号，取值范围为 1 到 V。
%       options     - 可选结构体，支持字段：
%           structureNeighbor - K_g，每个锚点结构图保留的近邻数，默认 10。
%           topL              - L，每个源锚点保留的目标锚点数，默认 3。
%           numStructIter     - T_struct，结构修正轮数，默认 1。
%           eta               - Sinkhorn 熵正则比例，epsilon=eta*median(C)，默认 0.05。
%           sinkhornMaxIter   - Sinkhorn 最大迭代次数，默认 50。
%           sinkhornTol       - Sinkhorn 边缘残差停止阈值，默认 1e-6。
%           useUnbalanced     - 是否使用非平衡 OT，默认 false。
%           rhoRatio          - 非平衡 OT 中 rho/epsilon，默认 10。
%           minMass           - 锚点质量下界，默认 1e-12。
%           costEps           - 代价归一化保护项，默认 1e-12。
%
%   输出参数：
%       S             - m_b x n 的融合锚图，m_b 为基准视图锚点数。
%       T             - V x 1 cell，第 v 个元素为 m_b x m_v 的对齐映射。
%       alignmentInfo - 可选结构体，记录各视图 OT/GW 对齐诊断信息。
%
%   维度说明：
%       若 Z{v} 为 m_v x n，则 T{v} * Z{v} 的尺寸为 m_b x n。
%
%   注意事项：
%       1. 本函数实现的是 Markdown 中推荐的轻量结构正则版本，不是完整
%          非凸 FGW 求解器；结构项只做少量线性化修正以控制复杂度。
%       2. Sinkhorn 得到的传输计划 P 会转换为行随机 Q，再执行 top-L 截断，
%          因此每个源锚点最多映射到 L 个基准锚点。
%       3. 当前实现不依赖外部 OT 工具箱。
%
%   See also ALIGNED, ALGO_QP

    if nargin < 4 || ~isstruct(options)
        options = struct();
    end
    options = localMergeOptions(options);
    localValidateInputs(Z, lambda_s, target_view, options);

    numview = numel(Z);
    baseGraph = localNormalizeAnchorGraphColumns(Z{target_view});
    baseAnchorCount = size(baseGraph, 1);

    T = cell(numview, 1);
    S = baseGraph;
    T{target_view} = speye(baseAnchorCount);

    needInfo = nargout >= 3;
    if needInfo
        alignmentInfo = struct();
        alignmentInfo.method = 'otgw';
        alignmentInfo.targetView = target_view;
        alignmentInfo.lambda_s = lambda_s;
        alignmentInfo.options = options;
        alignmentInfo.numView = numview;
        alignmentInfo.baseAnchorCount = baseAnchorCount;
        alignmentInfo.viewInfo = cell(numview, 1);
        alignmentInfo.viewInfo{target_view} = localBuildBaseInfo(target_view, baseAnchorCount);
    else
        alignmentInfo = [];
    end

    for viewIdx = 1:numview
        if viewIdx == target_view
            continue;
        end

        viewGraph = localNormalizeAnchorGraphColumns(Z{viewIdx});
        if needInfo
            [alignedGraph, mappingMatrix, viewInfo] = localAlignOneView( ...
                viewGraph, baseGraph, lambda_s, options);
            viewInfo.viewIndex = viewIdx;
            viewInfo.viewAnchorCount = size(viewGraph, 1);
            alignmentInfo.viewInfo{viewIdx} = viewInfo;
        else
            [alignedGraph, mappingMatrix] = localAlignOneView( ...
                viewGraph, baseGraph, lambda_s, options);
        end

        alignedGraph = localNormalizeAnchorGraphColumns(alignedGraph);
        T{viewIdx} = mappingMatrix;
        S = S + alignedGraph;
    end

    S = S / numview;
    S = localNormalizeAnchorGraphColumns(S);
end

function options = localMergeOptions(userOptions)
% LOCALMERGEOPTIONS 合并 OT+GW 对齐的默认超参数。

    options = struct();
    options.structureNeighbor = 10;
    options.topL = 3;
    options.numStructIter = 1;
    options.eta = 0.05;
    options.sinkhornMaxIter = 50;
    options.sinkhornTol = 1e-6;
    options.useUnbalanced = false;
    options.rhoRatio = 10;
    options.minMass = 1e-12;
    options.costEps = 1e-12;

    userFields = fieldnames(userOptions);
    for fieldIdx = 1:numel(userFields)
        options.(userFields{fieldIdx}) = userOptions.(userFields{fieldIdx});
    end
end

function localValidateInputs(Z, lambda_s, target_view, options)
% LOCALVALIDATEINPUTS 检查锚图、结构权重和 OT+GW 参数。

    if nargin < 3
        error('aligned_otgw 至少需要输入 Z、lambda_s 和 target_view。');
    end
    if ~iscell(Z) || isempty(Z)
        error('Z 必须为非空 cell，每个元素为 m_v x n 的锚图矩阵。');
    end
    if ~isnumeric(lambda_s) || ~isscalar(lambda_s) || ~isfinite(lambda_s) || lambda_s < 0
        error('lambda_s 必须为有限非负标量。');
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

    localValidatePositiveInteger(options.structureNeighbor, 'structureNeighbor');
    localValidatePositiveInteger(options.topL, 'topL');
    localValidateNonnegativeInteger(options.numStructIter, 'numStructIter');
    localValidatePositiveScalar(options.eta, 'eta');
    localValidatePositiveInteger(options.sinkhornMaxIter, 'sinkhornMaxIter');
    localValidatePositiveScalar(options.sinkhornTol, 'sinkhornTol');
    localValidatePositiveScalar(options.rhoRatio, 'rhoRatio');
    localValidatePositiveScalar(options.minMass, 'minMass');
    localValidatePositiveScalar(options.costEps, 'costEps');
    if ~islogical(options.useUnbalanced) && ...
            ~(isnumeric(options.useUnbalanced) && isscalar(options.useUnbalanced))
        error('useUnbalanced 必须为标量逻辑值。');
    end
end

function localValidatePositiveInteger(value, fieldName)
% LOCALVALIDATEPOSITIVEINTEGER 检查正整数参数。

    if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value) || value < 1 || floor(value) ~= value
        error('%s 必须为正整数。', fieldName);
    end
end

function localValidateNonnegativeInteger(value, fieldName)
% LOCALVALIDATENONNEGATIVEINTEGER 检查非负整数参数。

    if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value) || value < 0 || floor(value) ~= value
        error('%s 必须为非负整数。', fieldName);
    end
end

function localValidatePositiveScalar(value, fieldName)
% LOCALVALIDATEPOSITIVESCALAR 检查有限正标量参数。

    if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value) || value <= 0
        error('%s 必须为有限正标量。', fieldName);
    end
end

function [alignedGraph, mappingMatrix, viewInfo] = localAlignOneView(viewGraph, baseGraph, lambda_s, options)
% LOCALALIGNONEVIEW 将单个非基准视图映射到基准锚点空间。

    numSample = size(viewGraph, 2);
    sourceMass = localNormalizeMass(sum(viewGraph, 2) / max(numSample, 1), options.minMass);
    targetMass = localNormalizeMass(sum(baseGraph, 2) / max(numSample, 1), options.minMass);

    featureCost = localComputeFeatureCost(viewGraph, baseGraph, options.costEps);
    epsilonValue = localSelectEpsilon(featureCost, options);
    transportPlan = localSolveSinkhorn(sourceMass, targetMass, featureCost, epsilonValue, options);

    structIterationsUsed = 0;
    structureCost = zeros(size(featureCost));
    if lambda_s > 0 && options.numStructIter > 0
        sourceStructure = localBuildAnchorStructure(viewGraph, options);
        targetStructure = localBuildAnchorStructure(baseGraph, options);
        for iterIdx = 1:options.numStructIter
            structureCost = localComputeStructureCost( ...
                sourceStructure, targetStructure, transportPlan, options.costEps);
            totalCost = localNormalizeCost(featureCost, options.costEps) + lambda_s * structureCost;
            epsilonValue = localSelectEpsilon(totalCost, options);
            transportPlan = localSolveSinkhorn(sourceMass, targetMass, totalCost, epsilonValue, options);
            structIterationsUsed = iterIdx;
        end
    end

    rowStochasticMap = localTransportToRowMap(transportPlan, featureCost, options);
    rowStochasticMap = localTopLRowNormalize(rowStochasticMap, featureCost, options);
    mappingMatrix = sparse(rowStochasticMap');
    alignedGraph = mappingMatrix * viewGraph;

    if nargout >= 3
        viewInfo = struct();
        viewInfo.method = 'otgw';
        viewInfo.sourceAnchorCount = size(viewGraph, 1);
        viewInfo.baseAnchorCount = size(baseGraph, 1);
        viewInfo.lambda_s = lambda_s;
        viewInfo.epsilon = epsilonValue;
        viewInfo.structIterationsUsed = structIterationsUsed;
        viewInfo.transportMass = sum(transportPlan(:));
        viewInfo.transportMin = min(transportPlan(:));
        viewInfo.transportMax = max(transportPlan(:));
        viewInfo.featureCostMedian = localPositiveMedian(featureCost, options.costEps);
        viewInfo.structureCostMedian = localPositiveMedian(structureCost, options.costEps);
        viewInfo.topL = options.topL;
        viewInfo.structureNeighbor = options.structureNeighbor;
    end
end

function mass = localNormalizeMass(mass, minMass)
% LOCALNORMALIZEMASS 生成严格正且总和为 1 的锚点质量向量。

    mass = double(mass(:));
    mass(~isfinite(mass)) = 0;
    mass = max(mass, minMass);
    massSum = sum(mass);
    if massSum <= minMass
        mass = ones(size(mass)) / max(numel(mass), 1);
    else
        mass = mass / massSum;
    end
end

function costValue = localComputeFeatureCost(viewGraph, baseGraph, costEps)
% LOCALCOMPUTEFEATURECOST 基于锚图关系向量余弦距离构造特征代价。

    viewNorm = sqrt(sum(viewGraph.^2, 2));
    baseNorm = sqrt(sum(baseGraph.^2, 2));
    viewNormalized = bsxfun(@rdivide, viewGraph, max(viewNorm, costEps));
    baseNormalized = bsxfun(@rdivide, baseGraph, max(baseNorm, costEps));

    similarity = viewNormalized * baseNormalized';
    similarity(~isfinite(similarity)) = 0;
    similarity = min(max(similarity, -1), 1);
    costValue = localNormalizeCost(1 - similarity, costEps);
end

function structureGraph = localBuildAnchorStructure(anchorGraph, options)
% LOCALBUILDANCHORSTRUCTURE 构造稀疏化的 anchor-anchor 结构图。

    coAssociation = anchorGraph * anchorGraph';
    coAssociation(~isfinite(coAssociation)) = 0;
    coAssociation = max(coAssociation, 0);

    diagValue = diag(coAssociation);
    invSqrtDiag = 1 ./ sqrt(max(diagValue, options.costEps));
    structureGraph = bsxfun(@times, coAssociation, invSqrtDiag);
    structureGraph = bsxfun(@times, structureGraph, invSqrtDiag');

    diagIndex = 1:(size(structureGraph, 1) + 1):numel(structureGraph);
    structureGraph(diagIndex) = 0;
    structureGraph = localKeepTopKRows(structureGraph, options.structureNeighbor);
    structureGraph = 0.5 * (structureGraph + structureGraph');
    structureGraph(diagIndex) = 0;

    maxValue = max(structureGraph(:));
    if isfinite(maxValue) && maxValue > options.costEps
        structureGraph = structureGraph / maxValue;
    end
end

function sparseRows = localKeepTopKRows(matrixValue, topK)
% LOCALKEEPTOPKROWS 每行仅保留 top-K 较强结构邻居。

    [numRow, numCol] = size(matrixValue);
    if topK >= numCol
        sparseRows = matrixValue;
        return;
    end

    sparseRows = zeros(numRow, numCol);
    for rowIdx = 1:numRow
        rowValue = matrixValue(rowIdx, :);
        positiveIndex = find(rowValue > 0);
        if isempty(positiveIndex)
            continue;
        end
        if numel(positiveIndex) > topK
            [~, orderIndex] = sort(rowValue(positiveIndex), 'descend');
            positiveIndex = positiveIndex(orderIndex(1:topK));
        end
        sparseRows(rowIdx, positiveIndex) = rowValue(positiveIndex);
    end
end

function structureCost = localComputeStructureCost(sourceStructure, targetStructure, transportPlan, costEps)
% LOCALCOMPUTESTRUCTURECOST 计算线性化 GW 结构代价矩阵。

    effectiveSourceMass = sum(transportPlan, 2);
    effectiveTargetMass = sum(transportPlan, 1)';
    c1 = (sourceStructure.^2) * effectiveSourceMass;
    c2 = (targetStructure.^2) * effectiveTargetMass;
    crossTerm = sourceStructure * transportPlan * targetStructure';

    structureCost = bsxfun(@plus, c1, c2') - 2 * crossTerm;
    structureCost(~isfinite(structureCost)) = 0;
    structureCost = max(structureCost, 0);
    structureCost = localNormalizeCost(structureCost, costEps);
end

function normalizedCost = localNormalizeCost(costValue, costEps)
% LOCALNORMALIZECOST 将代价平移并用正中位数缩放。

    normalizedCost = double(costValue);
    normalizedCost(~isfinite(normalizedCost)) = 0;
    minValue = min(normalizedCost(:));
    normalizedCost = normalizedCost - minValue;

    scaleValue = localPositiveMedian(normalizedCost, costEps);
    if ~isfinite(scaleValue) || scaleValue <= costEps
        scaleValue = 1;
    end
    normalizedCost = normalizedCost / (scaleValue + costEps);
    normalizedCost(~isfinite(normalizedCost)) = 0;
    normalizedCost = max(normalizedCost, 0);
end

function medianValue = localPositiveMedian(value, costEps)
% LOCALPOSITIVEMEDIAN 计算大于保护阈值的有限元素中位数。

    finiteValue = value(isfinite(value));
    positiveValue = finiteValue(finiteValue > costEps);
    if isempty(positiveValue)
        medianValue = 1;
    else
        medianValue = median(positiveValue(:));
    end
end

function epsilonValue = localSelectEpsilon(costValue, options)
% LOCALSELECTEPSILON 根据代价尺度选择 Sinkhorn 熵正则强度。

    scaleValue = localPositiveMedian(costValue, options.costEps);
    epsilonValue = options.eta * scaleValue;
    if ~isfinite(epsilonValue) || epsilonValue <= options.costEps
        epsilonValue = options.eta;
    end
    epsilonValue = max(epsilonValue, options.costEps);
end

function transportPlan = localSolveSinkhorn(sourceMass, targetMass, costValue, epsilonValue, options)
% LOCALSOLVESINKHORN 求解平衡或非平衡熵正则 OT。

    kernelValue = exp(-min(costValue / max(epsilonValue, options.costEps), 700));
    kernelValue = max(kernelValue, realmin);

    numSource = numel(sourceMass);
    numTarget = numel(targetMass);
    leftScale = ones(numSource, 1) / max(numSource, 1);
    rightScale = ones(numTarget, 1) / max(numTarget, 1);
    useUnbalanced = logical(options.useUnbalanced);
    tauValue = 1;
    if useUnbalanced
        rhoValue = options.rhoRatio * epsilonValue;
        tauValue = rhoValue / (rhoValue + epsilonValue);
    end

    for iterIdx = 1:options.sinkhornMaxIter
        previousLeft = leftScale;
        previousRight = rightScale;

        leftDenominator = kernelValue * rightScale;
        leftDenominator = max(leftDenominator, options.minMass);
        leftScale = sourceMass ./ leftDenominator;
        if useUnbalanced
            leftScale = leftScale .^ tauValue;
        end

        rightDenominator = kernelValue' * leftScale;
        rightDenominator = max(rightDenominator, options.minMass);
        rightScale = targetMass ./ rightDenominator;
        if useUnbalanced
            rightScale = rightScale .^ tauValue;
        end

        if mod(iterIdx, 5) == 0
            scaleResidual = max([abs(leftScale - previousLeft); abs(rightScale - previousRight)]);
            if scaleResidual < options.sinkhornTol
                break;
            end
        end
    end

    transportPlan = bsxfun(@times, kernelValue, leftScale);
    transportPlan = bsxfun(@times, transportPlan, rightScale');
    transportPlan(~isfinite(transportPlan)) = 0;
    transportPlan = max(transportPlan, 0);

    totalMass = sum(transportPlan(:));
    if totalMass <= options.minMass
        transportPlan = sourceMass * targetMass';
    elseif useUnbalanced
        transportPlan = transportPlan / totalMass;
    end
end

function rowMap = localTransportToRowMap(transportPlan, featureCost, options)
% LOCALTRANSPORTTOROWMAP 将 OT 计划转换为源锚点行随机映射。

    rowSum = sum(transportPlan, 2);
    rowMap = bsxfun(@rdivide, transportPlan, max(rowSum, options.minMass));
    emptyRows = rowSum <= options.minMass;
    if any(emptyRows)
        for rowIdx = find(emptyRows)'
            [~, bestTarget] = min(featureCost(rowIdx, :));
            rowMap(rowIdx, :) = 0;
            rowMap(rowIdx, bestTarget) = 1;
        end
    end
    rowMap(~isfinite(rowMap)) = 0;
    rowMap = max(rowMap, 0);
end

function rowMap = localTopLRowNormalize(rowMap, featureCost, options)
% LOCALTOPLROWNORMALIZE 对源锚点映射做 top-L 截断和行归一化。

    [numSource, numTarget] = size(rowMap);
    topL = min(options.topL, numTarget);
    truncatedMap = zeros(numSource, numTarget);

    for rowIdx = 1:numSource
        rowValue = rowMap(rowIdx, :);
        if sum(rowValue) <= options.minMass
            [~, bestTarget] = min(featureCost(rowIdx, :));
            truncatedMap(rowIdx, bestTarget) = 1;
            continue;
        end

        if numTarget > topL
            [~, orderIndex] = sort(rowValue, 'descend');
            keepIndex = orderIndex(1:topL);
        else
            keepIndex = 1:numTarget;
        end
        truncatedMap(rowIdx, keepIndex) = rowValue(keepIndex);

        rowSum = sum(truncatedMap(rowIdx, :));
        if rowSum <= options.minMass
            [~, bestTarget] = min(featureCost(rowIdx, :));
            truncatedMap(rowIdx, bestTarget) = 1;
        else
            truncatedMap(rowIdx, :) = truncatedMap(rowIdx, :) / rowSum;
        end
    end

    rowMap = truncatedMap;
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
    baseInfo.method = 'otgw';
end
