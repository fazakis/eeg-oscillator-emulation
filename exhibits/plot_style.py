from common import OUT, read, np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9})
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)
