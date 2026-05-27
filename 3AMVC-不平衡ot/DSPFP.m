function [P,info] = DSPFP(A1,A2,K,c)
%DSPFP 使用投影固定点算法求解跨视图锚点硬匹配。
%   P = DSPFP(A1,A2,K,c) 根据两个锚点结构图 A1、A2 和跨视图关系矩阵
%   K 求解 m_1 x m_2 的匹配矩阵 P。硬化后每个非基准锚点列只选择一个
%   基准锚点行，因此天然支持多个非基准锚点汇聚到同一基准锚点。
%
%   [P,info] = DSPFP(...) 额外返回连续匹配矩阵 relaxedP、迭代次数和
%   收敛残差，便于 aligned.m 或实验脚本分析硬化前的结构匹配信息。
%
%   输入参数：
%       A1 - m_1 x m_1 基准视图锚点结构图。
%       A2 - m_2 x m_2 非基准视图锚点结构图。
%       K  - m_1 x m_2 跨视图锚图关系矩阵。
%       c  - 跨视图关系项权重，必须为有限非负标量。
%
%   输出参数：
%       P    - m_1 x m_2 二值硬匹配矩阵。
%       info - 可选结构体，包含 relaxedP、numIter、residual 和 hardP。
%
%   维度说明：
%       P(p,q)=1 表示第 q 个非基准锚点被映射到第 p 个基准锚点。
%
%   注意事项：
%       该函数保留原始 3AMVC 的列硬化策略；一对多覆盖修复和相似度加权
%       在 aligned.m 中完成。
%
%   See also ALIGNED, GM_DSN

    localValidateDSPFPInputs(A1, A2, K, c);

    n1 = size(A1,1);
    n2 = size(A2,1);
    X = ones(n1,n2)/(n1*n2);

    residual = 100;
    iter = 1;
    maxN = max(n1,n2);
    Y = zeros(maxN,maxN);
    stepSize = 0.5;
    maxIter = 50;

    while residual >= 1e-6 && iter <= maxIter
        previousX = X;
        Y(1:n1,1:n2) = A1*X*A2 + c*K;
        Y = gm_dsn(Y);
        X = (1-stepSize)*X + stepSize*Y(1:n1,1:n2);
        maxValue = max(X(:));
        if maxValue > eps
            X = X / maxValue;
        end
        residual = max(abs(previousX(:)-X(:)));
        iter = iter + 1;
    end

    relaxedP = X;
    P = zeros(size(relaxedP));
    for colIdx = 1:size(relaxedP,2)
        [~, rowIdx] = max(relaxedP(:,colIdx));
        P(rowIdx,colIdx) = 1;
    end

    if nargout >= 2
        info = struct();
        info.relaxedP = relaxedP;
        info.hardP = P;
        info.numIter = iter - 1;
        info.residual = residual;
    end
end

function localValidateDSPFPInputs(A1, A2, K, c)
% LOCALVALIDATEDSPFPINPUTS 检查 DSPFP 的矩阵尺寸和数值合法性。

    if nargin < 4
        error('DSPFP 需要输入 A1、A2、K 和 c。');
    end
    if isempty(A1) || ~isnumeric(A1) || ~ismatrix(A1) || size(A1,1) ~= size(A1,2)
        error('A1 必须为非空方阵。');
    end
    if isempty(A2) || ~isnumeric(A2) || ~ismatrix(A2) || size(A2,1) ~= size(A2,2)
        error('A2 必须为非空方阵。');
    end
    if isempty(K) || ~isnumeric(K) || ~ismatrix(K) || ...
            size(K,1) ~= size(A1,1) || size(K,2) ~= size(A2,1)
        error('K 的尺寸必须为 size(A1,1) x size(A2,1)。');
    end
    if ~isnumeric(c) || ~isscalar(c) || ~isfinite(c) || c < 0
        error('c 必须为有限非负标量。');
    end
    if any(~isfinite(A1(:))) || any(~isfinite(A2(:))) || any(~isfinite(K(:)))
        error('A1、A2 和 K 不能包含 NaN 或 Inf。');
    end
end
