from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
names = ['Ridge','Forest','TCN','LSTM','GP','CNN']
models = names
labels = ['Ridge','Random forest','TCN','LSTM','Approx. GP','CNN']
targets = ['Frequency','Amplitude']
colors = ['#326f87','#956022','#704394','#237a4e','#bc4051','#3153ae']

def rows(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))

def distributions():
    synthetic = np.full((6,100,2),np.nan)
    real = np.full((6,109,2),np.nan)
    for row in rows('synthetic.csv'):
        synthetic[labels.index(row['model']),int(row['test_seed'])-21000,targets.index(row['target'])]=float(row['nmse'])
    for row in rows('schalk.csv'):
        real[names.index(row['model']),int(row['subject'])-1,targets.index(row['output'])]=float(row['nmse'])
    assert np.isfinite(real).all() and np.isfinite(synthetic).all()
    return synthetic,real

def save(fig, name, synthetic=False):
    kw = dict(facecolor='white') if synthetic else {}
    fig.savefig(OUT / (name+'.png'), dpi=155, bbox_inches='tight', **kw)
    plt.close(fig)

CHANNELS='F5 F3 F1 Fz F2 F4 F6 FC5 FC3 FC1 FCz FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6 P5 P3 P1 Pz P2 P4 P6 O1 Oz O2'.split()

def synthetic_style():
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.facecolor':'white','axes.edgecolor':'#9caeb2','text.color':'#173338',
                         'axes.labelcolor':'#173338','xtick.color':'#476268','ytick.color':'#476268'})

def positions():
    lines=(ROOT/'simulation/standard_1005.elc').read_text().splitlines()
    split=lines.index('Labels')
    xyz=np.array([l.split() for l in lines[lines.index('Positions')+1:split]],float)
    labels=lines[split+1:]; coords=dict(zip(labels,xyz))
    points=xyz[3:]  # The first three entries are fiducials, not scalp sites.
    origin=np.linalg.lstsq(np.c_[2*points,np.ones(len(points))],(points**2).sum(axis=1),rcond=None)[0][:3]
    # Azimuthal-equidistant projection, nasion at the top and vertex central.
    offsets=np.array([coords[c]-origin for c in CHANNELS])
    angle=np.arctan2(offsets[:,1],offsets[:,0])
    radius=np.arctan2(np.hypot(offsets[:,0],offsets[:,1]),offsets[:,2])/(np.pi/2)
    return np.c_[np.cos(angle)*radius,np.sin(angle)*radius]

def boxplots():
    synthetic_style()
    scores=distributions()[0][:,:,:,None]
    fig,axes=plt.subplots(1,2,figsize=(12,4.1),layout='constrained')
    for k,ax in enumerate(axes):
        dist=scores[:,:,k,0].T
        bp=ax.boxplot(dist,patch_artist=True,widths=.48,showfliers=False,medianprops={'color':'#162f36','linewidth':2})
        for m,box in enumerate(bp['boxes']):
            box.set(facecolor=colors[m],alpha=.25)
            jitter=np.random.default_rng(607).uniform(-.19,.19,100)
            ax.scatter(m+1+jitter,dist[:,m],s=9,c=colors[m],alpha=.58,zorder=3)
        ax.set_yscale('log'); ax.set_xticks(range(1,len(names)+1),['Ridge','Forest','TCN','LSTM','GP','CNN'],fontsize=10);ax.set_title(targets[k],loc='left',fontweight='bold')
        ax.set_ylabel('Held-out NMSE · log scale');ax.grid(axis='y',alpha=.23,which='both')
    save(fig,'synthetic-nmse',True)


def ridge_example():
    synthetic_style()
    ekf=np.load(RESULTS/'synthetic-example.npz')['ekf']
    ridge=np.load(RESULTS/'synthetic-example.npz')['ridge']
    assert ekf.shape==ridge.shape==(2,240)
    t=60+np.arange(240)/120
    fig,axes=plt.subplots(4,1,figsize=(9,7.4),sharex=True,layout='constrained',
                          height_ratios=[2,1,2,1])
    for k,(target,unit) in enumerate(zip(targets,['Hz','a.u.'])):
        ax,res=axes[2*k:2*k+2]
        ax.set_title(target,loc='left',fontweight='bold')
        ax.plot(t,ekf[k],color='#203943',lw=2.5,label='EKF')
        ax.plot(t,ridge[k],color='#c15119',lw=1.5,ls='--',label='Ridge prediction')
        ax.set_ylabel(unit)
        ax.legend(loc='upper right',ncol=2,frameon=True,fontsize=9)
        res.axhline(0,color='#798385',lw=.8)
        res.plot(t,ridge[k]-ekf[k],color='#9e4217',lw=1.2)
        res.set_ylabel(f'Error ({unit})')
        res.ticklabel_format(style='plain',axis='y',useOffset=False)
    axes[-1].set_xlabel('Recording time (s)')
    axes[-1].set_xlim(t[0],t[-1])
    save(fig,'ridge-example',True)


def maps():
    synthetic_style()
    slopes=np.empty((6,1,2,38));ref=np.empty((2,2,38))
    for row in rows('synthetic-channels.csv'):
        if row['test_seed']!='21000':continue
        m=labels.index(row['model']); k=targets.index(row['target']); c=CHANNELS.index(row['channel'])
        slopes[m,0,k,c]=float(row['ml_slope_per_hour'])
        ref[:,k,c]=[float(row['true_slope_per_hour']),float(row['ekf_slope_per_hour'])]
    xy=positions()
    values=np.concatenate([ref[:2],slopes[:,0]],axis=0)
    fig,axes=plt.subplots(2,len(names)+2,figsize=(14.5,4.9),layout='constrained')
    for k in range(2):
        lim=np.max(abs(values[:,k]))
        for j,title in enumerate(['Ground truth','EKF',*labels]):
            ax=axes[k,j]
            sc=ax.scatter(*xy.T,c=values[j,k],cmap='RdBu_r',norm=TwoSlopeNorm(0,-lim,lim),s=87,edgecolors='white',linewidths=.5)
            ax.add_patch(Circle((0,0),1,fill=False,color='#666'))
            ax.plot([-.12,0,.12],[.995,1.09,.995],color='#666',lw=1)
            ax.set(xlim=(-1.08,1.08),ylim=(-1.09,1.13),aspect='equal')
            ax.axis('off')
            if k==0: ax.set_title(title)
        fig.colorbar(sc,ax=axes[k,:].tolist(),shrink=.8,label=['Hz/hour','a.u./hour'][k])
    save(fig,'slope-maps',True)


def boxes():
    synth,real=distributions()
    fig,axes=plt.subplots(2,1,figsize=(10.5,7.7),layout='constrained')
    rng=np.random.default_rng(24)
    for k,ax in enumerate(axes):
        for j,(arr,color,shift) in enumerate([(synth,'#7b8f9c',-.18),(real,'#b44a20',.18)]):
            positions=np.arange(6)+shift
            bp=ax.boxplot(arr[:,:,k].T,positions=positions,widths=.27,patch_artist=True,showfliers=False,
                          manage_ticks=False,medianprops=dict(color='black',lw=1.4))
            for box in bp['boxes']:box.set(facecolor=color,alpha=.28)
            for h,pos in enumerate(positions):
                ax.scatter(pos+rng.uniform(-.065,.065,arr.shape[1]),arr[h,:,k],s=6,color=color,alpha=.48)
        ax.set_yscale('log');ax.axhline(1,color='#484848',ls=':',lw=1)
        ax.set_xticks(range(6),labels);ax.set_ylabel('NMSE (log scale)');ax.grid(axis='y',alpha=.19)
        ax.set_title(targets[k],loc='left',weight='bold')
    axes[0].legend(handles=[Line2D([],[],marker='o',ls='',color='#7b8f9c',label='Synthetic · 100 held-out recordings'),Line2D([],[],marker='o',ls='',color='#b44a20',label='Real · 109 unseen participants')],loc='lower left',bbox_to_anchor=(0,1.10),ncol=2,frameon=False)
    save(fig,'schalk-nmse')

def example():
    traces=np.load(RESULTS/'schalk-example.npz')
    gain=float(rows('schalk-ica.csv')[0]['gain'])
    fig,axes=plt.subplots(2,1,figsize=(10.5,5),sharex=True,layout='constrained')
    t=10+np.arange(480)/120
    for k,ax in enumerate(axes):
        unit=1 if k==0 else gain
        ax.plot(t,traces['EKF'][k]/unit,color='#102831',lw=2.4,label='EKF')
        for name,label in zip(models,labels):
            ax.plot(t,traces[name][k]/unit,lw=1,alpha=.85,label=label)
        ax.set_ylabel(['Frequency (Hz)','Amplitude (µV)'][k]);ax.set_xlim(t[0],t[-1])
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,1),ncol=7,fontsize=8,frameon=False)
    axes[1].set_xlabel('Seconds from start of run 04');save(fig,'schalk-traces')
