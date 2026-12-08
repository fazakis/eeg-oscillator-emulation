id=getenv('CASEID'); load(['inputs/' id '.mat']);
addpath(fullfile(fileparts(fileparts(pwd)),'reference')); addpath(fullfile(pwd,'code'));
assert(endsWith(which('GA_EKFOT'),'reference/GA_EKFOT.m'));
assert(endsWith(which('EKFOT'),'/code/EKFOT.mex'));
startID=str2double(getenv('STARTID'));
if startID==0
 rows=[];
 for factor=[.1,.3,1,3,10]
  for power=0:.25:8
   p=bounded; p(1)*=factor; p(2)=p(1)*10^power;
   [v,ch]=GA_EKFOT(p,ytr,120,120);
   rows(end+1,:)=[factor,power,v,sum(!isfinite(ch))];
   if (factor==1 && power==3) || (factor==.1 && power==8)
    j=1+(factor==.1);
    dlmwrite(sprintf('results/compiled_%s_%d.csv',id,j),ch,'precision','%.17g');
   endif
  endfor
 endfor
 dlmwrite(['results/grid_' id '.csv'],rows,'precision','%.17g');
else
 global evals bad hist;
 evals=0;bad=0;hist=[];
 function J=objective(z,y)
  global evals bad hist;
  p=exp(z); [J,ch]=GA_EKFOT(p,y,120,120);
  evals+=1;bad+=any(!isfinite(ch));hist(end+1,:)=[evals,J,z(:)',sum(!isfinite(ch))];
 endfunction
 z0=log(starts(startID,:)'); lb=log([1e-7;1e-8;1e-7;1e-7;1e-5]);
 fun=@(z)objective(z,ytr);
 out=['results/fit_' id '_' num2str(startID)];
 try
 [z,v,info,it,nf]=sqp(z0,fun,[],[],lb,[],100,1e-7);
 catch err
  fprintf(2,'%s\n',err.message);z=NaN(5,1);v=NaN;info=-1;it=NaN;nf=NaN;
 end_try_catch
 p=exp(z);
 dlmwrite([out '.csv'],[startID,starts(startID,:),p',p(2)/p(1),v,info,it,nf,evals,bad],'precision','%.17g');
 dlmwrite([out '.history'],hist,'precision','%.17g');
endif
