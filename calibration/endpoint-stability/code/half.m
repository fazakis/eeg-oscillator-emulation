id=getenv('CASEID'); startID=str2double(getenv('STARTID')); half=str2double(getenv('HALF'));
load(['../octave-audit/inputs/' id '.mat']);
ytr=ytr(:,(1:3600)+3600*(half-1));
addpath(fullfile(fileparts(fileparts(pwd)),'reference')); addpath(fullfile(pwd,'../octave-audit/code'));
assert(endsWith(which('GA_EKFOT'),'reference/GA_EKFOT.m'));
assert(endsWith(which('EKFOT'),'/code/EKFOT.mex'));
 global evals bad hist;
 evals=0;bad=0;hist=[];
 function J=objective(z,y)
  global evals bad hist;
  p=exp(z); [J,ch]=GA_EKFOT(p,y,120,120);
  evals+=1;bad+=any(!isfinite(ch));hist(end+1,:)=[evals,J,z(:)',sum(!isfinite(ch))];
 endfunction
 z0=log(starts(startID,:)'); lb=log([1e-7;1e-8;1e-7;1e-7;1e-5]);
 fun=@(z)objective(z,ytr);
 out=sprintf('results/fit_%s_%d_%d',id,half,startID);
 try
 [z,v,info,it,nf]=sqp(z0,fun,[],[],lb,[],100,1e-7);
 catch err
  fprintf(2,'%s\n',err.message);z=NaN(5,1);v=NaN;info=-1;it=NaN;nf=NaN;
 end_try_catch
 p=exp(z);
 dlmwrite([out '.csv'],[startID,starts(startID,:),p',p(2)/p(1),v,info,it,nf,evals,bad],'precision','%.17g');
 dlmwrite([out '.history'],hist,'precision','%.17g');
