% Compare the synthetic S3b recording and held-out Schalk S001 run 04.
root=fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'reference'));
base=fullfile(root,'generated','simulation');
load(fullfile(base,'rep-octave-input.mat'));
for ch=1:size(y,1)
  out=run_EKFOT(y(ch,:),params,120,120);
  save('-mat7-binary',fullfile(base,sprintf('octave-%02d.mat',ch)),'out');
end
load(fullfile(root,'generated','schalk-parity.mat'));
out=run_EKFOT(double(x),pars,120,120);
freq_error=max(abs(out(2,:)-double(target(1,:))));
amp_error=max(abs(out(1,:)-double(target(2,:))));
fprintf('Schalk max absolute error: %.9g Hz, %.9g amplitude units\n',freq_error,amp_error);
assert(freq_error<1e-6);
