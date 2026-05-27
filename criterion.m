function label = criterion(distance)

distanceNonZero = distance(distance~=0);
n = numel(distanceNonZero);
label = false(size(distance));

if n == 0
    return;
end

S = sort(distanceNonZero);
if n == 1
    label = distance <= S(1);
    return;
end

prefixSum = cumsum(S);
prefixIndex = (1:n)';
Cri = inf(n,1);

validIndex = 1:(n-1);
leftMean = prefixSum(validIndex) ./ prefixIndex(validIndex);
rightCount = n - prefixIndex(validIndex);
rightMean = (prefixSum(end) - prefixSum(validIndex)) ./ rightCount;
denominator = (prefixIndex(validIndex) .* rightCount) / (n * n);
denominator = denominator .* (leftMean - rightMean).^2;
denominator = max(denominator, eps);
Cri(validIndex) = leftMean ./ denominator;

[~, location] = min(Cri);
label = distance <= S(location);
