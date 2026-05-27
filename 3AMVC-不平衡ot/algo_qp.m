function [UU,A,Z,iter,obj,alignmentInfo] = algo_qp(X,~,theta,beta,lambda,target_view,alignmentOptions)
%ALGO_QP 交替学习各视图锚图并进行跨视图锚点对齐融合。
%   [UU,A,Z,iter,obj] = ALGO_QP(X,Y,theta,beta,lambda,target_view) 使用
%   当前仓库的 3AMVC 主优化流程。X 为多视图特征 cell，theta 为 Neighbor
%   得到的每视图 anchors，beta 控制锚图 Z 的 Frobenius 正则强度。
%
%   [UU,A,Z,iter,obj,alignmentInfo] = ALGO_QP(...,alignmentOptions) 将
%   alignmentOptions 透传给 aligned.m。默认 method='uot'，此时 lambda 表示
%   UOT 的边缘松弛倍率 rho/epsilon；推荐取 5、10 或 20。若设置
%   alignmentOptions.method='dspfp'，lambda 保留为旧版 DSPFP 关系项权重。
%
%   输入参数：
%       X                - 1 x V 或 V x 1 cell，第 v 个元素为 n x d_v 特征矩阵。
%       theta            - V 个锚点矩阵，第 v 个元素为 m_v x d_v。
%       beta             - 锚图稀疏/幅值正则权重，必须为有限正数。
%       lambda           - UOT 模式下的 rho/epsilon；越大越接近平衡 OT。
%       target_view      - 基准视图编号，由 Neighbor 质量分数选择。
%       alignmentOptions - 可选对齐参数结构体，字段说明见 aligned.m。
%
%   输出参数：
%       UU            - 对融合锚图做 SVD 后得到的样本嵌入。
%       A             - 每视图投影/锚点基矩阵。
%       Z             - m_b x n 的融合锚图。
%       iter          - 主优化迭代次数。
%       obj           - 每轮重构目标函数值。
%       alignmentInfo - UOT 或 DSPFP 的对齐诊断信息。
%
%   维度说明：
%       内部将 X{v} 转为 d_v x n，Zi{v} 为 m_v x n；aligned.m 输出的
%       Z 为 m_b x n，其中 m_b 是基准视图锚点数。
%
%   注意事项：
%       本函数不主动创建并行池，只复用已有并行池，避免大数据集上复制
%       多视图特征导致额外内存峰值。
%
%   See also ALIGNED, NEIGHBOR

%% initialize
if nargin < 7 || ~isstruct(alignmentOptions)
    alignmentOptions = struct();
end

localValidateAlgoInputs(X, theta, beta, lambda, target_view);

maxIter = 50 ; % the number of iterations
numview = length(X);
M = cell(numview,1);
A = cell(numview,1);
Zi = cell(numview,1);
obj = zeros(maxIter,1);
useExistingParallelPool = localUseExistingParallelPool();

for i = 1:numview
   A{i} = theta{i}';
   X{i} = mapstd(X{i}',0,1); % turn into d*n
 
   M{i} = (A{i}'*X{i});
   Zi{i} = localProjectSimplexColumns(M{i});
end

flag = 1;
iter = 0;
%%
while flag
    iter = iter + 1;
    
    %% optimize A_i
    if useExistingParallelPool
        parfor ia = 1:numview
            if size(A{ia},1)<size(A{ia},2)
                A{ia} = X{ia}*Zi{ia}'*pinv(Zi{ia}*Zi{ia}');
            else
                C = X{ia}*Zi{ia}';
                [U,~,V] = svd(C,'econ');
                A{ia} = U*V';
            end
        end
    else
        for ia = 1:numview
            if size(A{ia},1)<size(A{ia},2)
                A{ia} = X{ia}*Zi{ia}'*pinv(Zi{ia}*Zi{ia}');
            else
                C = X{ia}*Zi{ia}';
                [U,~,V] = svd(C,'econ');
                A{ia} = U*V';
            end
        end
    end
    
   %% optimize Z-i            

    for a=1:numview
        M{a} = (A{a}'*X{a})/(1+beta); 
        Zi{a} = localProjectSimplexColumns(M{a});
    end

    %%
    term1 = 0;
    term2 = 0;
    for iv = 1:numview
        term1 = term1 + norm(X{iv} - A{iv} * Zi{iv},'fro')^2;
        term2 = term2 + norm(Zi{iv},'fro')^2;
    end
    
    obj(iter) = term1+beta*term2;
    
    if (iter>9) && (abs((obj(iter-1)-obj(iter))/(obj(iter-1)))<1e-6 || iter>maxIter || obj(iter) < 1e-10)
        if nargout >= 6
            [Z,~,alignmentInfo] = aligned(Zi,lambda,target_view,alignmentOptions);
        else
            [Z,~] = aligned(Zi,lambda,target_view,alignmentOptions);
            alignmentInfo = [];
        end
        [UU,~,~]=svd(Z','econ');
        flag = 0;
    end
end
obj = obj(1:iter);
end

function localValidateAlgoInputs(X, theta, beta, lambda, target_view)
% LOCALVALIDATEALGOINPUTS 检查主优化入口参数，尽早暴露配置错误。

if ~iscell(X) || isempty(X)
    error('X 必须为非空 cell，每个元素为 n x d_v 特征矩阵。');
end
if ~iscell(theta) || numel(theta) ~= numel(X)
    error('theta 必须为与 X 视图数一致的非空 cell。');
end
if ~isnumeric(beta) || ~isscalar(beta) || ~isfinite(beta) || beta <= 0
    error('beta 必须为有限正数。');
end
if ~isnumeric(lambda) || ~isscalar(lambda) || ~isfinite(lambda) || lambda <= 0
    error('lambda 在 UOT 模式下表示 rho/epsilon，必须为有限正数。');
end
if ~isnumeric(target_view) || ~isscalar(target_view) || ...
        target_view < 1 || target_view > numel(X) || floor(target_view) ~= target_view
    error('target_view 必须为 1 到视图数之间的整数。');
end
sampleCount = [];
for viewIdx = 1:numel(X)
    if isempty(X{viewIdx}) || ~isnumeric(X{viewIdx}) || ~ismatrix(X{viewIdx})
        error('X{%d} 必须为非空二维数值矩阵。', viewIdx);
    end
    if any(~isfinite(X{viewIdx}(:)))
        error('X{%d} 含有 NaN 或 Inf，请先检查数据预处理。', viewIdx);
    end
    if isempty(theta{viewIdx}) || ~isnumeric(theta{viewIdx}) || ~ismatrix(theta{viewIdx})
        error('theta{%d} 必须为非空二维数值矩阵。', viewIdx);
    end
    if any(~isfinite(theta{viewIdx}(:)))
        error('theta{%d} 含有 NaN 或 Inf，请先检查 Neighbor 输出。', viewIdx);
    end
    if size(X{viewIdx}, 2) ~= size(theta{viewIdx}, 2)
        error('X{%d} 的特征维度为 %d，但 theta{%d} 的特征维度为 %d。', ...
            viewIdx, size(X{viewIdx}, 2), viewIdx, size(theta{viewIdx}, 2));
    end
    if isempty(sampleCount)
        sampleCount = size(X{viewIdx}, 1);
    elseif size(X{viewIdx}, 1) ~= sampleCount
        error('X{%d} 的样本数与其他视图不一致。', viewIdx);
    end
end
end

function Z = localProjectSimplexColumns(M)
[numAnchor, numSample] = size(M);
sortedM = sort(M, 1, 'descend');
cssv = cumsum(sortedM, 1) - 1;
indexValue = (1:numAnchor)';
conditionMask = sortedM - bsxfun(@rdivide, cssv, indexValue) > 0;
rho = sum(conditionMask, 1);
rho = max(rho, 1);
theta = cssv(sub2ind([numAnchor, numSample], rho, 1:numSample)) ./ rho;
Z = max(bsxfun(@minus, M, theta), 0);
end

function useParallel = localUseExistingParallelPool()
% LOCALUSEEXISTINGPARALLELPOOL 仅复用已有并行池，避免大数据集测试时自动建池。

try
    useParallel = ~isempty(gcp('nocreate'));
catch
    useParallel = false;
end
end
