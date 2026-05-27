function [resmax, resstd] = myNMIACCwithmean(U,Y,numclass,evalOptions)
if nargin < 4 || ~isstruct(evalOptions)
    evalOptions = struct();
end

evalOptions = localMergeEvalOptions(evalOptions);
localValidateEvalOptions(evalOptions);

rowNorm = sqrt(sum(U.^2, 2));
rowNorm = max(rowNorm, eps);
U_normalized = bsxfun(@rdivide, U, rowNorm);

numRuns = evalOptions.numRuns;
kmeansReplicates = evalOptions.kmeansReplicates;
kmeansMaxIter = evalOptions.kmeansMaxIter;
baseSeed = evalOptions.baseSeed;
useParallel = logical(evalOptions.useParallel) && ~isempty(gcp('nocreate'));
result = zeros(numRuns, 8);

if useParallel
    parfor iter = 1:numRuns
        currentSeed = baseSeed + iter - 1;
        rng(currentSeed, 'twister');
        indx = litekmeans(U_normalized, numclass, ...
            'MaxIter', kmeansMaxIter, ...
            'Replicates', kmeansReplicates);
        result(iter, :) = Clustering8Measure(Y, indx(:));
    end
else
    for iter = 1:numRuns
        currentSeed = baseSeed + iter - 1;
        rng(currentSeed, 'twister');
        indx = litekmeans(U_normalized, numclass, ...
            'MaxIter', kmeansMaxIter, ...
            'Replicates', kmeansReplicates);
        result(iter, :) = Clustering8Measure(Y, indx(:));
    end
end

resmax = mean(result, 1);
if numRuns <= 1
    resstd = zeros(1, size(result, 2));
else
    resstd = std(result, 0, 1);
end
end

function evalOptions = localMergeEvalOptions(userOptions)
defaultOptions = struct();
defaultOptions.numRuns = 50;
defaultOptions.kmeansReplicates = 3;
defaultOptions.kmeansMaxIter = 100;
defaultOptions.useParallel = true;
defaultOptions.baseSeed = 1;

evalOptions = defaultOptions;
userFields = fieldnames(userOptions);
for fieldIdx = 1:numel(userFields)
    evalOptions.(userFields{fieldIdx}) = userOptions.(userFields{fieldIdx});
end
end

function localValidateEvalOptions(evalOptions)
if ~isscalar(evalOptions.numRuns) || evalOptions.numRuns < 1 || floor(evalOptions.numRuns) ~= evalOptions.numRuns
    error('evaluationOptions.numRuns 必须为正整数。');
end
if ~isscalar(evalOptions.kmeansReplicates) || evalOptions.kmeansReplicates < 1 || floor(evalOptions.kmeansReplicates) ~= evalOptions.kmeansReplicates
    error('evaluationOptions.kmeansReplicates 必须为正整数。');
end
if ~isscalar(evalOptions.kmeansMaxIter) || evalOptions.kmeansMaxIter < 1 || floor(evalOptions.kmeansMaxIter) ~= evalOptions.kmeansMaxIter
    error('evaluationOptions.kmeansMaxIter 必须为正整数。');
end
if ~isscalar(evalOptions.baseSeed) || floor(evalOptions.baseSeed) ~= evalOptions.baseSeed
    error('evaluationOptions.baseSeed 必须为整数。');
end
if ~islogical(evalOptions.useParallel) && ~(isnumeric(evalOptions.useParallel) && isscalar(evalOptions.useParallel))
    error('evaluationOptions.useParallel 必须为标量逻辑值。');
end
end
