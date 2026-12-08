id=getenv('CASEID');load(['inputs/' id '.mat']);addpath(fullfile(fileparts(fileparts(pwd)),'reference'));
a=[]; for k=1:15; a(end+1,:)=dlmread(sprintf('fits/fit_%s_%d.csv',id,k));end
valid=find(isfinite(a(:,13)));assert(!isempty(valid));[~,j]=min(a(valid,13));k=valid(j);p=a(k,7:11);
[v,ch]=GA_EKFOT(p,ytr,120,120);assert(all(isfinite(ch)) && abs(v-a(k,13))<1e-9);
addpath(fullfile(pwd,'../octave-audit/code'));clear EKFOT;assert(endsWith(which('EKFOT'),'/code/EKFOT.mex'));
[vc,chc]=GA_EKFOT(p,ytr,120,120);assert(all(isfinite(chc)) && max(abs(chc(:)-ch(:)))<1e-9);
dlmwrite(['checks/ch_' id '.csv'],[ch(:),chc(:)],'precision','%.17g');
dlmwrite(['checks/' id '.csv'],[k,p,v,a(k,13)],'precision','%.17g')
