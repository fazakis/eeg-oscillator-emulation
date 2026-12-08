from plot_style import read, np, plt, save
fig,axs=plt.subplots(1,3,figsize=(8.4,2.65),sharey=True,layout='constrained')
for ax,m in zip(axs,['Fixed','Capped retest','Uncapped retest']):
 rows=[r for r in read('new-analysis/curves.csv') if r['method']==m]
 for col,label,c in [('median','Median','#166088'),('p90','90th percentile','#c44c15')]:
  ax.stairs([float(r[col]) for r in rows],np.arange(61),baseline=None,label=label,color=c,lw=1.6)
 ax.axhline(2,color='black',ls=':',label='Threshold (2)');ax.set(xlim=(0,60),yscale='log',title={'Fixed':'Bounded reuse','Capped retest':'Bounded retest'}.get(m,m),xlabel='Seconds from restart');ax.grid(axis='y',alpha=.15)
axs[0].set_ylabel('Bin MSE / run late median');axs[-1].legend(frameon=False,fontsize=7);save(fig,'settling')
