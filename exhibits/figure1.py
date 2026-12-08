from plot_style import read, np, plt, save
prof=read('octave-audit/grid.csv');fits=read('all-startup/results/uncapped-winners.csv')
fig,axs=plt.subplots(1,3,figsize=(8.4,2.95),layout='constrained')
for ax,real in zip(axs[:2],[True,False]):
 ids=sorted({r['Case'] for r in prof if r['Case'].startswith('S')==real})
 for j,id in enumerate(ids):
  rs=[r for r in prof if r['Case']==id and float(r['R multiplier'])==1]
  x=np.array([float(r['log10 ratio']) for r in rs]);y=np.array([float(r['objective']) for r in rs]);ax.plot(x,y,label=id,lw=1,color=plt.cm.tab10(j));ax.scatter(x[y.argmin()],y.min(),s=8,color=plt.cm.tab10(j))
 ax.axvline(3,color='.4',ls=':',lw=.8);ax.set(xlabel='log₁₀(Q/R)',title='Schalk' if real else 'Simulations');ax.legend(fontsize=5.8,ncol=2,frameon=False)
axs[0].set_ylabel('Calibration objective')
for m,color in [('first','#007a81'),('second','#be591c')]:
 axs[2].hist([np.log10(float(r['ratio'])) for r in fits if r['period']==m],bins=np.arange(5,29),histtype='step',lw=1.6,label=m+' minute',color=color)
axs[2].set(title='Uncapped fits',xlabel='log₁₀(Q/R)',ylabel='Participant count');axs[2].legend(fontsize=7,frameon=False);save(fig,'landscape')
