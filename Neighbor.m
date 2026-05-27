function [res_neighbor,time_neighbor,label_neighbor,object,theta,class] = Neighbor(X0,Y,options)
if nargin < 3 || ~isstruct(options)
    options = struct();
end
if ~isfield(options, 'computeClusterMetric')
    options.computeClusterMetric = true;
end

tic;
[label_pre,object_pre,theta_pre,num_class_pre,class_pre] = Pre_HBNC(X0); %#ok<ASGLU>
[label,object,theta,num_class,class] = Impro_HBNC(X0,label_pre,object_pre); %#ok<ASGLU>

label_neighbor = label;
if options.computeClusterMetric
    res_neighbor = Clustering8Measure(label_neighbor, Y);
else
    res_neighbor = [];
end
time_neighbor = toc;
end
