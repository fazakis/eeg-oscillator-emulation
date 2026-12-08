from common import ROOT, OUT, read, np
import sys
sys.path.insert(0,str(ROOT/'scripts'))
from plots import CHANNELS,positions,synthetic_style,plt,TwoSlopeNorm,Circle
from matplotlib.patches import Arc
from scipy import stats
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree,Delaunay
synthetic_style()
def save(fig,name):
    fig.savefig(OUT/name,dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def s3b():
    data=read('simulation/s3b-channel-slopes.csv')
    corr=read('simulation/s3b-all-seeds.csv')[0]
    r={'corr':np.array([[float(corr[m+'_'+o+'_r']) for o in ['freq','mag']] for m in ['EKF','HT']])}
    vals,pv=[np.array([[[float(row[k]) for row in data if row['method']==m and row['feature']==o] for o in ['frequency','magnitude']] for m in ['Ground truth','EKF','Hilbert']]) for k in ['slope_per_hour','nominal_p']]
    xy=positions()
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


s3b()
