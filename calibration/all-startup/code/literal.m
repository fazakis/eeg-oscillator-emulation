id=getenv('TARGET');addpath(fullfile(fileparts(fileparts(pwd)),'reference'));load(['inputs/' id '.mat']);load(['checks/' id '.mat']);
[v,ch]=GA_EKFOT(p,ytr,120,120);
assert(all(isfinite(ch)) && abs(v-J)<1e-9);
dlmwrite(['checks/ok_' id '.csv'],[v,J,max(ch),min(ch)],'precision','%.17g')
