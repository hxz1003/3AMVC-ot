function [UU,A,Z,iter,obj] = algo_qp(X,~,theta,beta,lambda,target_view,alignmentOptions)
%ALGO_QP 交替学习多视图锚图并执行跨视图对齐融合。
%   [UU,A,Z,iter,obj] = ALGO_QP(X,Y,theta,beta,lambda,target_view)
%   使用自动锚点 theta 初始化各视图锚图，交替更新投影矩阵 A 和锚图 Z，
%   收敛后调用 aligned.m 将不同视图的锚图对齐到 target_view。
%
%   输入参数：
%       X                - V x 1 cell，第 v 个元素为 n x d_v 特征矩阵。
%       Y                - 保留兼容参数，本函数内部不直接使用标签。
%       theta            - V x 1 cell，第 v 个元素为 m_v x d_v 锚点矩阵。
%       beta             - 锚图 Frobenius 正则权重，越大越抑制过强连接。
%       lambda           - 对 dspfp 对齐为关系项权重 c；对 otgw/qtgw 对齐为
%                          GW 结构代价权重 lambda_s。
%       target_view      - 基准视图编号。
%       alignmentOptions - 可选结构体，传入 aligned.m 控制对齐后端和参数。
%
%   输出参数：
%       UU   - 对齐融合锚图转置后的左奇异向量，用于后续 k-means。
%       A    - V x 1 cell，各视图学习到的投影矩阵。
%       Z    - m_b x n 的融合锚图。
%       iter - 交替优化迭代次数。
%       obj  - 每轮目标函数值。
%
%   维度说明：
%       若第 v 个视图自动得到 m_v 个锚点，则内部 Zi{v} 为 m_v x n。
%
%   注意事项：
%       本函数保持原始接口兼容；未传 alignmentOptions 时默认使用 DSPFP。
%
%   See also ALIGNED, ALIGNED_OTGW

if nargin < 7 || ~isstruct(alignmentOptions)
    alignmentOptions = struct();
end

%% initialize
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
        [Z,~] = aligned(Zi,lambda,target_view,alignmentOptions);
        [UU,~,~]=svd(Z','econ');
        flag = 0;
    end
end
obj = obj(1:iter);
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
