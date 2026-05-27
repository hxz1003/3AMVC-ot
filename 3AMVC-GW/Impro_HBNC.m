function [label,object,theta,num_class,class] = Impro_HBNC(X0,label_pre,object_pre)
flag = 1;
n = size(X0,1);
iter = 1;
% Process Outliers
[label,theta,num_class,class] = Pro_Out(X0,label_pre);


while flag

    % Update variables
    for i=1:class
        Xclass = X0(label==i,:);
        object(i,:) = sum(sum((Xclass - theta(i,:)).^2, 2));
    end
    
   % find target range 
   [object_max,class_max] = max(object);
    target_range_label = label == class_max;

    % Randomly select a target sample in the target range
    next_target_selection = find(target_range_label==1);
    target = next_target_selection(randi([1 size(next_target_selection,1)]));
    
    % Calculate the distance between other samples and the target sample in this range.
    target_range = X0(target_range_label,:);
    target_distance = sum((target_range - X0(target,:)).^2, 2);
    
    % Confirm the non-outliers of the target sample
    target_theta_distance = sum((theta - X0(target,:)).^2, 2);
    targetDistanceNonZero = target_distance(target_distance~=0);
    if ~isempty(targetDistanceNonZero) && min(target_theta_distance)<min(targetDistanceNonZero)
        far_class = find(target_theta_distance==min(target_theta_distance));
        next_target_distance = sum((X0(next_target_selection,:) - theta(far_class(1),:)).^2, 2);
        [~, Loc] = max(next_target_distance);
        target = next_target_selection(Loc);
        target_distance = sum((target_range - X0(target,:)).^2, 2);
    end
    % Find good neighbor of target
    target_class_label = criterion(target_distance);
    
     % Distinguish samples within the target range
    target_label = target_range_label;
    target_label_loc = find(target_range_label==1);
    target_label(target_label_loc(target_class_label==0)) = 0;
    target_label_other = target_range_label & ~target_label;
    
    if sum(target_class_label) < sum(target_range_label)
        % Update label
        class = class + 1;
        label(target_label) = class;
        theta(class,:) = mean(X0(target_label,:),1);
        nc = sum(target_label);
        num_class(class,:) = nc;
        Xclass = X0(target_label,:);
        object(class,:) = sum(sum((Xclass - theta(class,:)).^2, 2));
        
        % Calculate the center and distance of the remaining samples of the original category
        class_ori = class_max;
        Xorigin = X0(label==class_ori,:);
        theta_origin = mean(Xorigin,1);
        no = sum(label==class_ori);
        num_class(class_ori,:) = no;
        origin = sum(sum((Xorigin - theta_origin).^2, 2));
        object(class_ori,:) = origin;
        theta(class_ori,:) = theta_origin;
    else
        flag = 0;
    end
    
    
    % Convergence conditions
    [object_max,class_max] = max(object);
    object_others = object(object~=object_max);
    if isempty(object_others)
        object_othersMean = max(object_max, eps);
    else
        object_othersMean = mean(object_others);
    end
    Obj(iter,:) = (object_max-object_othersMean)/max(object_othersMean, eps);
    iter = iter + 1 ;
    if sum(label==class_max)<n/50
        flag = 0;
    end
    if sum(num_class==1)>=1
        flag = 0;
    end
    if (object_max-object_othersMean)/max(object_othersMean, eps) <= 0.5
        flag = 0;
    end 
    
end
