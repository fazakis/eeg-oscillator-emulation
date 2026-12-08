id=getenv('CASEID'); kind=getenv('KIND');
addpath(fullfile(fileparts(fileparts(pwd)),'reference')); assert(endsWith(which('SIM_EKFOT'),'reference/SIM_EKFOT.m'));
load(['checks/' kind '_' id '.mat']);
rows=[];
for j=1:size(params,1)
  y=run_EKFOT(x,params(j,:),120,120);
  literal=y([2 1],:);
  err=max(abs(literal-squeeze(expected(j,:,:))),[],2);
  denom=max(abs(literal),[],2)+1;
  assert(all(err<=1e-8*denom));
  rows(end+1,:)=[keys(j),err',denom'];
end
dlmwrite(['checks/parity_' kind '_' id '.csv'],rows,'precision','%.17g')
if strcmp(kind,'half')
  load(['../octave-audit/inputs/' id '.mat']);
  costs=[];
  for h=1:2
    [v,ch]=GA_EKFOT(params(h,:),ytr(:,(1:3600)+3600*(h-1)),120,120);
    a=[];
    for j=1:15
      a(end+1,:)=dlmread(sprintf('results/fit_%s_%d_%d.csv',id,h,j),',');
    end
    [best,j]=min(a(:,13));
    assert(all(isfinite(ch)) && abs(v-best)<1e-9);
    costs(end+1,:)=[h,j,v,best,abs(v-best)];
  end
  dlmwrite(['checks/halfcost_' id '.csv'],costs,'precision','%.17g');
end
