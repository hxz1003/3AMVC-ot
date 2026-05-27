function M = gm_dsn(X)
%GM_DSN 对非负匹配矩阵执行双随机近似归一化。
%   M = GM_DSN(X) 对输入方阵 X 进行迭代投影，使其行列尺度更接近
%   双随机形式，并截断负值。该函数用于 DSPFP 的投影固定点迭代。
%
%   输入参数：
%       X - n x n 数值方阵。
%
%   输出参数：
%       M - n x n 非负归一化矩阵。
%
%   维度说明：
%       X 与 M 的尺寸相同，均为 n x n。
%
%   注意事项：
%       本函数沿用原始 3AMVC 代码中的迭代形式，仅补充输入检查和函数名
%       与文件名一致性，避免 MATLAB 解析时产生歧义。
%
%   See also DSPFP

    if nargin < 1 || isempty(X) || ~isnumeric(X) || ~ismatrix(X) || size(X,1) ~= size(X,2)
        error('gm_dsn 的输入必须为非空数值方阵。');
    end
    if any(~isfinite(X(:)))
        error('gm_dsn 的输入不能包含 NaN 或 Inf。');
    end

    n = size(X, 1);
    for iter = 1:30
        rowMean = sum(X, 2)' / n;
        colMean = sum(X, 1) / n;

        X = X + 1/n + sum(rowMean)/n;
        for idx = 1:n
            X(idx,:) = X(idx,:) - colMean;
            X(:,idx) = X(:,idx) - rowMean';
        end

        X = (X + abs(X)) / 2;
    end
    M = X;
end
