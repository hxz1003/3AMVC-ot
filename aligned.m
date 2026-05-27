function [S,T] = aligned(Z,eta,target_view)
%ALIGNED 使用稀疏矩形最优传输对齐异构锚图。
%   [S,T] = ALIGNED(Z,eta,target_view) 将多个视图的锚图对齐到
%   target_view 指定的基准视图锚空间，并返回融合后的锚图 S 以及每个
%   视图到基准视图的映射矩阵 T。
%
%   输入参数：
%       Z           - V x 1 或 1 x V cell，第 v 个元素为 m_v x n 锚图，
%                     每列表示一个样本在 m_v 个锚点上的非负权重。
%       eta         - 正标量，Sparse Rectangular OT 的熵正则比例。
%                     实际 Sinkhorn 正则为 epsilon = eta * median(C)，
%                     其中 C 是跨视图 anchor 余弦距离代价矩阵。
%                     推荐取值为 0.03、0.05、0.1，默认建议 0.05。
%                     eta 越小，传输矩阵越尖锐，越接近硬匹配；
%                     eta 越大，传输矩阵越平滑，单个源锚点会分配到
%                     更多目标锚点。过小可能数值下溢，过大可能过度平滑。
%       target_view - 正整数，基准视图编号，输出公共锚点数为 m_target。
%
%   输出参数：
%       S           - m_target x n 融合锚图，各列近似非负且和为 1。
%       T           - V x 1 cell，T{v} 为 m_target x m_v 映射矩阵，
%                     使第 v 个视图的对齐锚图为 T{v} * Z{v}。
%
%   维度说明：
%       若 Z{v} 为 m_v x n，则 T{v} * Z{v} 为 m_target x n。
%       基准视图 T{target_view}=eye(m_target)。
%
%   注意事项：
%       1. 本函数实现“异构锚点数对齐分析.md”中推荐的 Sparse
%          Rectangular OT Alignment 主方法。
%       2. 当前版本使用 feature-only OT：cost 由不同视图锚点在样本集合
%          上的关系表示余弦距离构造，不再调用 DSPFP 的硬匹配。
%       3. Sinkhorn 传输计划会先条件化为行随机映射，再对每个源锚点
%          只保留 topK 个目标锚点以控制稀疏性。
%       4. 本函数不再把旧 lambda 映射为 eta。若继续传入 1e4、1e5
%          这类旧 lambda 数值，会被输入检查拦截。
%
%   See also ALGO_QP, DSPFP

localValidateInputs(Z,eta,target_view);

numview = numel(Z);
targetGraph = localNormalizeAnchorGraph(Z{target_view});
numTargetAnchor = size(targetGraph,1);

S = targetGraph;
T = cell(numview,1);
T{target_view} = eye(numTargetAnchor);

options = localDefaultOtOptions(eta);
targetMass = localAnchorMass(targetGraph);
targetNorm = localNormalizeAnchorRows(targetGraph);

for viewIdx = 1:numview
    if viewIdx == target_view
        continue;
    end

    sourceGraph = localNormalizeAnchorGraph(Z{viewIdx});
    costMatrix = localCosineCost(sourceGraph, targetNorm);
    sourceMass = localAnchorMass(sourceGraph);
    transportPlan = localSinkhornTransport(costMatrix, sourceMass, targetMass, options);
    sourceToTarget = localConditionAndSparsify(transportPlan, costMatrix, options.topK);

    T{viewIdx} = sourceToTarget';
    S = S + T{viewIdx} * sourceGraph;
end

S = S / numview;
S = localNormalizeAnchorGraph(S);
end

function localValidateInputs(Z,eta,target_view)
%LOCALVALIDATEINPUTS 检查对齐输入，避免维度错误静默传播。

    if nargin < 3
        error('aligned 需要输入 Z、eta 和 target_view。');
    end
    if ~iscell(Z) || isempty(Z)
        error('Z 必须是非空 cell，每个元素为 m_v x n 锚图。');
    end
    if ~isscalar(target_view) || ~isnumeric(target_view) || ...
            target_view < 1 || target_view > numel(Z) || floor(target_view) ~= target_view
        error('target_view 必须是 1 到视图数之间的正整数。');
    end
    if ~isscalar(eta) || ~isnumeric(eta) || ~isfinite(eta) || eta <= 0
        error('eta 必须是有限正标量，推荐取值为 0.03、0.05 或 0.1。');
    end
    if eta > 1
        error(['eta 当前为 %.6g，数值过大。当前接口要求直接传入 OT 熵正则比例 eta，', ...
            '不再支持把旧 lambda 映射为 eta；请使用 0.03、0.05、0.1 等候选值。'], eta);
    end

    numSample = [];
    for viewIdx = 1:numel(Z)
        currentGraph = Z{viewIdx};
        if isempty(currentGraph) || ~isnumeric(currentGraph) || ~ismatrix(currentGraph)
            error('Z{%d} 必须是非空二维数值矩阵。', viewIdx);
        end
        if any(~isfinite(currentGraph(:)))
            error('Z{%d} 含有 NaN 或 Inf。', viewIdx);
        end
        if any(currentGraph(:) < -1e-10)
            error('Z{%d} 含有明显负值，无法作为锚图权重。', viewIdx);
        end
        if isempty(numSample)
            numSample = size(currentGraph,2);
        elseif size(currentGraph,2) ~= numSample
            error('所有视图的样本数必须一致：Z{%d} 的样本数为 %d，期望 %d。', ...
                viewIdx, size(currentGraph,2), numSample);
        end
    end
end

function options = localDefaultOtOptions(eta)
%LOCALDEFAULTOTOPTIONS 设置 Sparse Rectangular OT 的默认参数。

    options = struct();
    % topK 控制每个源锚点最多映射到多少个目标锚点。
    % topK 越小，对齐后锚图越稀疏、越接近硬匹配；topK 越大，能保留
    % 更多软对应关系，但 Z_v * Q_v 更容易变稠密，后续 SVD 成本上升。
    options.topK = 3;

    % maxIter 是 Sinkhorn 行/列缩放的最大迭代次数。
    % 增大该值会让传输计划的边缘分布更接近 anchor mass，但运行时间
    % 按 m_source * m_target 线性增加；文档推荐 20 到 50，当前取 30。
    options.maxIter = 30;

    % tol 是 Sinkhorn 缩放向量的收敛阈值。
    % 阈值越小，边缘匹配越严格，但可能多迭代；过大则可能传输质量不足。
    options.tol = 1e-7;

    % eps0 是分母保护项，用于避免除零和 NaN/Inf。
    % 该参数不是模型超参数，不建议调参。
    options.eps0 = 1e-12;

    % minEpsilon 是实际熵正则 epsilon 的下界。
    % 当 median(C) 很小或 eta 很小时，它避免 exp(-C/epsilon) 数值下溢。
    % 该参数主要服务数值稳定性，不建议作为实验超参数。
    options.minEpsilon = 1e-4;

    % eta 是用户直接控制的 OT 熵正则比例，不做任何 lambda 映射。
    % 实际正则强度为 epsilon = eta * median(C)。
    options.eta = eta;
end

function graphValue = localNormalizeAnchorGraph(graphValue)
%LOCALNORMALIZEANCHORGRAPH 保证锚图非负且每个样本列和为 1。

    graphValue = max(full(graphValue),0);
    columnSum = sum(graphValue,1);
    badColumn = columnSum <= eps;
    if any(badColumn)
        graphValue(:,badColumn) = 1 / size(graphValue,1);
        columnSum = sum(graphValue,1);
    end
    graphValue = bsxfun(@rdivide, graphValue, max(columnSum,eps));
end

function massValue = localAnchorMass(graphValue)
%LOCALANCHORMASS 根据样本连接权重估计每个锚点的质量。
%   mass 越大，表示该锚点被样本使用得越多，在 OT 中会被分配更多传输
%   质量。改变输入锚图 Z 会改变 mass，从而改变跨视图锚点匹配比例。

    massValue = sum(graphValue,2);
    if sum(massValue) <= eps
        massValue = ones(size(graphValue,1),1) / size(graphValue,1);
    else
        massValue = max(massValue,0);
        massValue = massValue / max(sum(massValue),eps);
    end
    massValue = max(massValue,realmin);
    massValue = massValue / sum(massValue);
end

function normalizedGraph = localNormalizeAnchorRows(graphValue)
%LOCALNORMALIZEANCHORROWS 对锚点关系向量做 L2 归一化。

    rowNorm = sqrt(sum(graphValue.^2,2));
    normalizedGraph = bsxfun(@rdivide, graphValue, max(rowNorm,eps));
end

function costMatrix = localCosineCost(sourceGraph, targetNorm)
%LOCALCOSINECOST 构造源锚点到目标锚点的余弦距离矩阵。
%   cost 越小表示两个锚点在全体样本上的关系表示越相似，Sinkhorn 会
%   倾向于给该锚点对分配更多传输质量。

    sourceNorm = localNormalizeAnchorRows(sourceGraph);
    costMatrix = 1 - sourceNorm * targetNorm';
    costMatrix = max(costMatrix,0);
    costMatrix(~isfinite(costMatrix)) = 1;
end

function transportPlan = localSinkhornTransport(costMatrix, sourceMass, targetMass, options)
%LOCALSINKHORNTRANSPORT 求解带熵正则的矩形 OT 传输计划。

    costScale = median(costMatrix(:));
    if ~isfinite(costScale) || costScale <= eps
        positiveCost = costMatrix(costMatrix > eps & isfinite(costMatrix));
        if isempty(positiveCost)
            costScale = 1;
        else
            costScale = median(positiveCost);
        end
    end
    % eta 直接缩放代价矩阵的典型尺度。减小 eta 会放大 cost 差异，
    % 使匹配更尖锐；增大 eta 会削弱 cost 差异，使匹配更平滑。
    epsilonValue = max(options.eta * costScale, options.minEpsilon);

    shiftedCost = costMatrix - min(costMatrix(:));
    kernel = exp(-shiftedCost / epsilonValue);
    kernel = max(kernel, realmin);

    u = ones(size(sourceMass)) / numel(sourceMass);
    v = ones(size(targetMass)) / numel(targetMass);
    for iterIdx = 1:options.maxIter
        oldU = u;
        u = sourceMass ./ max(kernel * v, options.eps0);
        v = targetMass ./ max(kernel' * u, options.eps0);
        if max(abs(u - oldU)) <= options.tol
            break;
        end
    end

    transportPlan = bsxfun(@times, kernel, u);
    transportPlan = bsxfun(@times, transportPlan, v');
    transportPlan = max(transportPlan,0);
end

function sourceToTarget = localConditionAndSparsify(transportPlan, costMatrix, topK)
%LOCALCONDITIONANDSPARSIFY 将传输计划转为稀疏行随机映射。
%   transportPlan 的行和是源 anchor mass，不是 1。条件化后每一行和为 1，
%   才能保证 Z_v * Q_v 仍是合法锚图。topK 截断会删除小概率软对应，
%   保留主要匹配关系并降低后续融合图密度。

    rowMass = sum(transportPlan,2);
    sourceToTarget = bsxfun(@rdivide, transportPlan, max(rowMass,eps));
    sourceToTarget(~isfinite(sourceToTarget)) = 0;

    numSourceAnchor = size(sourceToTarget,1);
    numTargetAnchor = size(sourceToTarget,2);
    keepCount = min(topK, numTargetAnchor);
    sparseMap = zeros(numSourceAnchor, numTargetAnchor);

    for rowIdx = 1:numSourceAnchor
        [~, sortIndex] = sort(sourceToTarget(rowIdx,:), 'descend');
        keepIndex = sortIndex(1:keepCount);
        keepValue = sourceToTarget(rowIdx,keepIndex);
        keepSum = sum(keepValue);
        if keepSum <= eps
            [~, bestIndex] = min(costMatrix(rowIdx,:));
            keepIndex = bestIndex;
            keepValue = 1;
            keepSum = 1;
        end
        sparseMap(rowIdx,keepIndex) = keepValue / keepSum;
    end

    sourceToTarget = sparseMap;
end
