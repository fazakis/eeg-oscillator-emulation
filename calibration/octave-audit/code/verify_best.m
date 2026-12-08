id=getenv('CASEID'); load(['inputs/' id '.mat']);addpath(fullfile(fileparts(fileparts(pwd)),'reference'));
a=[];
for k=1:15
 path=sprintf('results/fit_%s_%d.csv',id,k);
 assert(exist(path,'file')==2);
 a(end+1,:)=dlmread(path,',');
end
[~,k]=min(a(:,13)); p=a(k,7:11);
[v,ch]=GA_EKFOT(p,ytr,120,120);
dlmwrite(['results/best_literal_' id '.csv'],[k,p,p(2)/p(1),a(k,13),v,sum(!isfinite(ch))],'precision','%.17g');
