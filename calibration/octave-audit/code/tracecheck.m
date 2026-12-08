load('validation/tracecheck.mat');addpath(fullfile(fileparts(fileparts(pwd)),'reference'));
a=[];
for j=1:4
 p(2)=p(1)*10^(j+2); y=run_EKFOT(x,p,120,120);
 a(j,:)=[10^(j+2),max(abs(y(2,:)-squeeze(ref(j,1,:))')),max(abs(y(1,:)-squeeze(ref(j,2,:))'))/gain];
end
dlmwrite('results/tracecheck.csv',a,'precision','%.17g')
