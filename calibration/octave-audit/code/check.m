id=getenv('CASEID'); load(['inputs/' id '.mat']);
addpath(fullfile(fileparts(fileparts(pwd)),'reference'));
% Run literal upstream M-files at the published fitted vector and a high-ratio stress point.
for j=1:2
 p=bounded;
 if j==2; p(1)=.1*p(1); p(2)=1e8*p(1); end
 [v,ch]=GA_EKFOT(p,ytr,120,120);
 dlmwrite(sprintf('results/literal_%s_%d.csv',id,j),ch,'precision','%.17g');
end
