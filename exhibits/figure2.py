from plot_style import read, np, plt, save
pairs=read('all-startup/results/common-precision-pairs.csv')
methods=['Fixed','Ridge','Forest','GP','TCN','LSTM','CNN','Proxy']
fig,axs=plt.subplots(1,2,figsize=(8,3.15),layout='constrained')
for ax,o in zip(axs,['frequency','amplitude']):
 arr=[[float(r['matched_NMSE']) for r in pairs if r['group']=='Schalk' and r['output']==o and r['model']==m] for m in methods]
 ref=[float(r['matched_retest_NMSE']) for r in pairs if r['group']=='Schalk' and r['output']==o and r['model']=='Fixed']
 l,mid,h=np.quantile(ref,[.25,.5,.75]);ax.axhspan(l,h,color='#82c7bc',alpha=.6,label='Retest IQR');ax.axhline(mid,color='#21776e',lw=1,label='Retest median');ax.boxplot(arr,showfliers=False,widths=.55);ax.set_xticks(range(1,9),methods[:-1]+['Lag' if o=='frequency' else 'Norm'],rotation=40);ax.set(yscale='log',ylabel='Post-5-s NMSE',title=o.capitalize());ax.legend(fontsize=7,frameon=False)
save(fig,'estimators')
