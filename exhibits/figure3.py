from plot_style import read, np, plt, save
data=read('new-analysis/figure4-trace.csv')
T,eeg,amplitude,norm=np.array([[float(v) for v in row.values()] for row in data]).T
fig,axs=plt.subplots(2,1,figsize=(6.8,2.9),sharex=True,layout='constrained');axs[0].plot(T,eeg,color='#166088',lw=1.1);axs[0].set_ylabel('EEG (µV)');axs[1].plot(T,amplitude,label='Uncapped EKF',color='#b34116',lw=2.8);axs[1].plot(T,norm,ls='--',color='black',lw=1,label='Two-sample norm');axs[1].legend(fontsize=7,frameon=False,ncol=2);axs[1].set(xlabel='Seconds after R04 restart',ylabel='Magnitude (µV)');save(fig,'waveform')
