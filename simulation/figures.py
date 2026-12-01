import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle, Arc
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree, Delaunay
from simulation import *

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.facecolor':'white','axes.edgecolor':'#9caeb2','text.color':'#173338',
                     'axes.labelcolor':'#173338','xtick.color':'#476268','ytick.color':'#476268'})
def save(fig,name):
    fig.savefig(OUT/name,dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def s1():
    fig,axes=plt.subplots(3,4,figsize=(12,6.8),layout='constrained')
    for d in range(3):
        data=np.load(CACHE/f'eeg-{d}.npy',mmap_mode='r')
        for col,piece in enumerate([data[:,:5000],data[:,-5000:]]):
            ax=axes[d,2*col]; ax.plot(np.arange(5000)/500,piece.T,lw=.25,alpha=.24,color='#147875',rasterized=True)
            ax.set(xlim=(0,10),ylim=(-9,9))
            spec=axes[d,2*col+1]
            f,p=signal.welch(piece,500,window='hann',nperseg=250,noverlap=212)
            spec.plot(f,10*np.log10(np.maximum(p.T,1e-15)),lw=.4,color='#687aa9',alpha=.4)
            spec.plot(f,10*np.log10(p.mean(axis=0)),lw=1.3,color='#222f58')
            spec.set(xlim=(0,50),ylim=(-52,5))
        axes[d,0].set_ylabel(f'Seed {21000+d}\nEEG (a.u.)')
        axes[d,1].set_ylabel('PSD (dB/Hz)')
    for ax,label in zip(axes[0],['First 10 s','Early spectrum','Last 10 s','Late spectrum']): ax.set_title(label)
    for ax,label in zip(axes[-1],['Time (s)','Frequency (Hz)','Time (s)','Frequency (Hz)']): ax.set_xlabel(label)
    save(fig,'s1.png')

def s2():
    data=np.load(CACHE/'components.npy')
    fig,axes=plt.subplots(3,2,figsize=(10,7),layout='constrained')
    for c,name in enumerate(('Fz','Cz','Oz')):
        for j in range(2):
            ax=axes[c,j]
            for k,(label,color) in enumerate(zip(['Mixture','Pink noise','Theta','Alpha/mu','Beta'],['#132e32','#c17c23','#7160a8','#0b918a','#be5265'])):
                ax.plot(np.arange(500)/500,data[c,k,j*500:(j+1)*500],lw=1 if k==0 else .8,label=label,color=color,alpha=.95 if not k else .78)
            ax.set(xlim=(0,1),ylim=(-6.5,6.5))
            if j==0: ax.set_ylabel(name+' (a.u.)')
    axes[0,0].set_title('First second'); axes[0,1].set_title('Last second')
    for ax in axes[-1]: ax.set_xlabel('Time (s)')
    axes[0,0].legend(ncol=3,fontsize=7,loc='upper right',frameon=False)
    save(fig,'s2.png')
def positions():
    lines=(Path(__file__).parent/'standard_1005.elc').read_text().splitlines()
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
def s3b():
    r=np.load(CACHE/'rep-0.npz'); vals=r['slopes']; pv=r['p']; xy=positions()
    fig,axes=plt.subplots(2,3,figsize=(10.7,6.3),layout='constrained')
    grid=np.linspace(-1,1,150); X,Y=np.meshgrid(grid,grid); pts=np.c_[X.ravel(),Y.ravel()]
    for j,label in enumerate(['Frequency slope (Hz/hour)','Magnitude slope (a.u./hour)']):
        lim=np.ceil(np.max(abs(vals[:,j]))*2)/2
        for m,title in enumerate(['Ground truth','Extended Kalman filter','Hilbert transform']):
            ax=axes[j,m]; v=vals[m,j]; q=stats.false_discovery_control(pv[m,j])
            angles=np.arange(48)*2*np.pi/48
            edge=np.c_[np.cos(angles),np.sin(angles)]
            near=cKDTree(xy).query(edge)[1]
            field=RBFInterpolator(np.vstack([xy,edge]),np.r_[v,v[near]],kernel='thin_plate_spline',smoothing=.0001)(pts).reshape(X.shape)
            field[X*X+Y*Y>1]=np.nan
            im=ax.imshow(field,extent=(-1,1,-1,1),origin='lower',cmap='RdBu_r',norm=TwoSlopeNorm(0,-lim,lim),
                         alpha=np.where(Delaunay(xy).find_simplex(pts).reshape(X.shape)>=0,1.,.54))
            ax.add_patch(Circle((0,0),1,fill=False,lw=1.4,color='#34434c'))
            ax.plot([-.13,0,.13],[.995,1.11,.995],c='#34434c',lw=1.4)
            for side in [-1,1]: ax.add_patch(Arc((side*.99,0),.2,.47,theta1=90 if side==-1 else -90,theta2=270 if side==-1 else 90,color='#34434c'))
            ax.scatter(*xy.T,s=11,facecolors=np.where(q<.05,'#183335','white'),edgecolors='#34434c',linewidths=.5)
            for c,(x,y) in enumerate(xy): ax.text(x,y+.035,CHANNELS[c],ha='center',fontsize=4.8,color='#263b40')
            ax.set(xlim=(-1.15,1.15),ylim=(-1.04,1.13),aspect='equal'); ax.axis('off')
            if j==0: ax.set_title(title,fontsize=12)
            if m: ax.text(0,-1.04,f'r = {r["corr"][m-1,j]:.3f}',ha='center',va='top',fontsize=10)
        fig.colorbar(im,ax=axes[j].tolist(),shrink=.73,label=label)
    save(fig,'s3b.png')

if __name__=='__main__': s3b(); s1(); s2()
