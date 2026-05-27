

clear all;
warning off;
scriptFullPath = mfilename('fullpath');
if isempty(scriptFullPath)
    error('请从脚本文件所在目录运行 demo.m，避免路径解析失败。');
end
scriptDir = fileparts(scriptFullPath);
addpath(genpath(scriptDir));

%% dataset
ds={'MFeat_2Views'};
dsPath = fullfile(scriptDir, 'dataset');
resultdir = '.\res\';
metric = {'ACC','nmi','Purity','Fscore','Precision','Recall','AR','Entropy'};



for dsi =1:length(ds)
    dataName = ds{dsi}; disp(dataName);
    datasetInfo = load_mvc_dataset(fullfile(dsPath, [dataName, '.mat']));
    X = datasetInfo.X;
    Y = datasetInfo.Y;
    k = datasetInfo.numClass;
    n = size(Y,1);
    v = length(X);
    % beta：锚图 Z 的 Frobenius 正则权重，越大越抑制单个样本的锚点响应幅值。
    beta = 100;
    % lambda：UOT 边缘松弛倍率 rho/epsilon。5 更宽松，20 更接近平衡 OT；
    % 默认 10 与分析文档中的 rho=10*epsilon 保持一致。
    lambda = 10;
    % alignmentOptions.method='uot' 启用非平衡 OT 软对齐，用于处理多余或低质量 anchors。
    % entropyScale：epsilon=entropyScale*median(C)，控制传输计划平滑度，默认 0.05。
    % topK：每个源 anchor 最多映射到 topK 个基准 anchors，默认 3 保持稀疏。
    % maxIter/tol：UOT Sinkhorn 迭代上限与收敛阈值。
    alignmentOptions = struct( ...
        'method', 'uot', ...
        'entropyScale', 0.05, ...
        'rhoRatio', [], ...
        'topK', 3, ...
        'maxIter', 30, ...
        'tol', 1e-6, ...
        'minEpsilon', 1e-3, ...
        'maxColumnMass', 1);

    %%
    for id =  1:length(beta)
        for ic = 1:length(lambda)
            thetaall = cell(v, 1);
            object_sum = zeros(v, 1);
            result = zeros(1, 8);
            times = zeros(1, 1);
            for it = 1 : 1
                for iv = 1:v
                    tic
                    [res_neighbor,time_neighbor,label_neighbor,object,theta,k_neighbor] = Neighbor(X{iv},Y);
                    thetaall{iv,:} = theta;
                    object_sum(iv,:) = sum(object);
                end
                [~,target_view] = min(object_sum);
                [U,A,Z,iter,obj] = algo_qp(X,Y,thetaall,beta(id),lambda(ic),target_view,alignmentOptions); % X,Y,theta,beta,UOT参数
                [result(it,:),~] = myNMIACCwithmean(U,Y,k); % [ACC nmi Purity Fscore Precision Recall AR Entropy]
                times(it)  = toc;
            end
            max_id = find(result(:,1)==max(result(:,1)));
            resmax = result(max_id,:);
            timem = mean(times);
            fprintf('Beta:%d\t UOT-rhoRatio:%d\t Res:%12.6f %12.6f %12.6f %12.6f \tTime:%12.6f \n',[beta(id) lambda(ic) resmax(1) resmax(2) resmax(3) resmax(4) timem]);
        end
    end

end
