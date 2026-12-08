id=getenv('TARGET');addpath(fullfile(fileparts(fileparts(pwd)),'reference'));load(['inputs/' id '.mat']);load(['checks/' id '.mat']);
[v,ch]=GA_EKFOT(p,ytr,120,120);assert(all(isfinite(ch)) && abs(v-J)<1e-9);
y=run_EKFOT(test,p,120,120);literal=y([2 1],:);err=max(abs(literal-expected),[],2);
assert(all(err<1e-8*(1+max(abs(literal),[],2))));
dlmwrite(['checks/ok_' id '.csv'],[v,J,err'],'precision','%.17g')
