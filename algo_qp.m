function [UU,A,Z,iter,obj] = algo_qp(X,~,theta,beta,eta,target_view)
%ALGO_QP 交替学习各视图锚图，并使用 OT 对齐融合。
%   [UU,A,Z,iter,obj] = ALGO_QP(X,~,theta,beta,eta,target_view)
%   在给定每个视图锚点 theta 的情况下，交替更新投影矩阵 A 和锚图 Zi，
%   收敛后调用 aligned(Zi,eta,target_view) 做 Sparse Rectangular OT
%   Alignment，并对融合锚图做 SVD 得到谱嵌入 UU。
%
%   输入参数：
%       X           - 1 x V 或 V x 1 cell，第 v 个元素为 n x d_v 特征矩阵。
%       theta       - V x 1 cell，第 v 个元素为 m_v x d_v 锚点矩阵。
%       beta        - 非负正则参数，控制单视图锚图 Zi 的平滑程度。
%                     当前更新为 M=(A'X)/(1+beta)，beta 越大，输入单纯形
%                     投影的响应越弱，Zi 通常越平滑；beta 越小，Zi 更
%                     依赖 A'X 的相似度峰值，样本到锚点的分配可能更尖锐。
%       eta         - OT 熵正则比例，直接传给 aligned，不做 lambda 映射。
%                     推荐搜索 {0.03,0.05,0.1}。eta 越小跨视图锚点匹配
%                     越尖锐，eta 越大匹配越平滑。
%       target_view - 基准视图编号。最终融合锚图列空间等于该视图的锚点
%                     空间；更换它会改变公共锚点数和对齐参考。
%
%   输出参数：
%       UU          - n x r 谱嵌入，供后续 k-means 评价使用。
%       A           - V x 1 cell，各视图投影/锚点基矩阵。
%       Z           - m_target x n 融合锚图。
%       iter        - 实际迭代次数。
%       obj         - 每次迭代的目标函数值。
%
%   维度说明：
%       学习过程中 Zi{v} 为 m_v x n；对齐后 Z 为 m_target x n。
%
%   注意事项：
%       1. eta 是 Sparse Rectangular OT 的真实参数，不再是旧 DSPFP
%          结构匹配权重 lambda。
%       2. 若把旧网格中的 1e4、1e5 传入 eta，aligned 会报错，避免
%          熵正则过大导致传输矩阵近似均匀。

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
        [Z,~] = aligned(Zi,eta,target_view);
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
