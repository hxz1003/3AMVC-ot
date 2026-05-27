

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
    % beta 控制单视图锚图学习阶段的平滑强度。
    % beta 越大，Zi 更新时的响应越弱，样本到锚点的分配通常越平滑；
    % beta 越小，Zi 更依赖 A'X 的相似度峰值，分配可能更尖锐。
    beta = 100;

    % eta 是 Sparse Rectangular OT Alignment 的熵正则比例。
    % 实际 Sinkhorn 正则为 epsilon = eta * median(cost)。
    % eta 越小，对齐越尖锐，越接近硬匹配；eta 越大，对齐越平滑。
    % 推荐默认值为 0.05，可尝试 0.03、0.05、0.1。
    eta = 0.05;

    %%
    for id =  1:length(beta)
        for ic = 1:length(eta)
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
                [U,A,Z,iter,obj] = algo_qp(X,Y,thetaall,beta(id),eta(ic),target_view);
                [result(it,:),~] = myNMIACCwithmean(U,Y,k); % [ACC nmi Purity Fscore Precision Recall AR Entropy]
                times(it)  = toc;
            end
            max_id = find(result(:,1)==max(result(:,1)));
            resmax = result(max_id,:);
            timem = mean(times);
            fprintf('Beta:%g\t Eta:%g\t Res:%12.6f %12.6f %12.6f %12.6f \tTime:%12.6f \n',[beta(id) eta(ic) resmax(1) resmax(2) resmax(3) resmax(4) timem]);
        end
    end

end
