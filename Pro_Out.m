function [label,theta,num_class,class] = Pro_Out(X0,label_pre)
flag = 1;
label = label_pre;
class = max(unique(label));


% Process Outliers
while flag
    class = max(unique(label));
    num_class = zeros(class, 1);
    theta = zeros(class, size(X0, 2), 'like', X0);
    for i=1:class
        num_class(i,:) = sum(label==i);
    end
    for i=1:class
        theta(i,:) = mean(X0(label==i,:),1);
    end
    [number_min,class_min_number] = min(num_class);
    theta_distance = sqrt(sum((theta - theta(class_min_number,:)).^2, 2));
    if class > 1
        nonSelfDistance = theta_distance;
        nonSelfDistance(class_min_number) = Inf;
        validDistance = nonSelfDistance(isfinite(nonSelfDistance));
        if isempty(validDistance)
            flag = 0;
        elseif number_min >= 2 && min(validDistance)/mean(validDistance)>=0.8
            flag = 0;
        else
            [~, class_ori] = min(nonSelfDistance);
            if class_ori < class_min_number
                label(label==class_min_number) = class_ori;
                for i = class_min_number+1 : class
                    label(label==i) = i-1;
                end
            else
                label(label==class_ori) = class_min_number;
                for i = class_ori+1 : class
                    label(label==i) = i-1;
                end
            end
        end
    else
        flag = 0;
    end
    
end
