from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, transforms
root=Path(__file__).resolve().parent
font=next(f for f in ['Liberation Sans','Arial','Helvetica','DejaVu Sans'] if f in {t.name for t in font_manager.fontManager.ttflist})
blue='#0968A0'
orange='#B94415'
gray='#506271'
grid='#CBD6DD'
mpl.rcParams.update({'font.family':font,'font.size':8.8,'mathtext.fontset':'dejavusans','axes.labelsize':9.1,'axes.titlesize':9.7,'axes.titlepad':6.8,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.size':2.7,'ytick.major.size':2.7,'legend.frameon':False,'pdf.fonttype':42,'lines.linewidth':1.4,'grid.linestyle':(0,(3,3)),'grid.color':grid})
def load(name):
 return np.loadtxt(root/(name+'.csv'),delimiter=',',skiprows=1)
def save(fig,name):
 fig.savefig(root/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
 fig.savefig(root/(name+'.png'),dpi=157)
b,ex,l,u,trial=load('frozen')
e,s,A,lp,lm,xp,xm,R,R0,err,y,leading=load('spectra').T
r=R0[0]
pref=1.5*abs(r)/np.sqrt(b)
np.testing.assert_allclose(leading,pref/np.sqrt(s))
np.testing.assert_allclose(R,20*(xp-xm)/(12*A))
f=plt.figure(figsize=(510/72,158/72))
a=f.add_axes([.093,.237,.222,.605])
m=f.add_axes([.416,.237,.222,.605])
c=f.add_axes([.748,.237,.222,.605])
for ax in (a,m,c):
 ax.grid(axis='y',lw=.55)
 ax.set(xlim=(.01,.097),xticks=[.02,.04,.06,.08],xlabel=r'Spectral offset $\epsilon_s$')
 ax.tick_params(labelsize=8.1)
a.set_title('(a)  Within-pair stiffness')
a.axhline(0,lw=.7,color=gray)
a.plot(s,xp,'o',color=blue,mfc='white',mew=1.35,ms=5)
a.plot(s,xm,'s',color=orange,ms=4.8)
a.set(ylim=(-.095,.086),yticks=[-.08,-.04,0,.04,.08],yticklabels=['−0.08','−0.04','0','0.04','0.08'],ylabel=r'$\xi_{\perp,\pm}$')
a.text(.017,.061,r'$+$ pair',fontsize=8.5,color=blue)
a.text(.017,-.078,r'$-$ pair',fontsize=8.5,color=orange)
m.set_title('(b)  Cubic coefficient')
angle=load('angular')
np.testing.assert_allclose(angle[:,:2],np.stack((e,A),axis=1))
m.grid(False)
m.axhline(r,ls='--',color=gray,lw=1.2)
m.text(.013,r+.016,'Token sum',ha='left',va='bottom',fontsize=8.1,color=gray)
for dx,v,mk,col,fc,label in [(-3.6,R,'o',blue,'white','Spectra'),(3.6,angle[:,4],'^',orange,orange,'Rotations')]:
 tr=m.transData+transforms.ScaledTranslation(dx/72,0,f.dpi_scale_trans)
 m.plot(s,v,ls='none',marker=mk,ms=5,markerfacecolor=fc,markeredgecolor=col,markeredgewidth=1.1,transform=tr,label=label)
m.set(ylim=(8.60,8.99),yticks=[8.65,8.75,8.85,8.95],ylabel=r'$R_3$')
m.legend(loc='lower left',fontsize=8.0,handlelength=1.0,handletextpad=.45,borderaxespad=.12,labelspacing=.33)
c.set_title('(c)  Rate separation')
t=np.linspace(.014,.097,300)
c.plot(t,pref/np.sqrt(t),'--',color=gray,lw=1.2,label='Leading order')
c.plot(s,y,'o',color=blue,ms=5)
c.legend(loc='upper right',fontsize=8.1,handlelength=1.6,handletextpad=.4,borderaxespad=.15,labelcolor=gray)
c.set(ylim=(3.4,11.2),yticks=[4,6,8,10],ylabel=r'$\gamma_\perp/|\gamma_\parallel|$')
save(f,'split_rates')
f=plt.figure(figsize=(510/72,156/72))
a=f.add_axes([.084,.235,.412,.616])
c=f.add_axes([.62,.235,.35,.616])
g,k,p,n=load('controls').T
x=np.arange(len(k))
a.set_title('(a)  Expert perturbations')
a.grid(axis='y')
for dx,v,m,col,lab in [(-.19,k,'o','black',r'Total $\kappa$'),(0,p,'s',blue,'Pullback'),(.19,n,'^',orange,'Network')]:
 a.plot(x+dx,v,marker=m,ms=4.5,color=col,ls='none',label=lab)
a.set(xlim=(-.62,5.6),ylim=(0,.93),yticks=[0,.2,.4,.6,.8],xticks=x,xticklabels=['Radial','1','2','3','4','5'],ylabel='Operator norm')
a.axvline(.52,lw=.7,color=gray)
a.text(3,-.226,'Perpendicular controls',ha='center',transform=a.get_xaxis_transform())
a.legend(loc='upper right',fontsize=8.1,handletextpad=.1,labelspacing=.3)
c.set_title(r'(b)  Step limits at $\eta_X=2.5$')
c.set(xlim=(2.01,2.159),ylim=(-.45,1.72),yticks=[0,1],yticklabels=['Scalar','Full'],xticks=[2.02,2.06,2.10,2.14],xlabel=r'Router learning rate $\eta_U$')
c.axvspan(l,u,color='#E2EDF2')
c.axvline(trial,color='black',ls=':',lw=1.1)
c.text(trial,1.46,'Trial',ha='center',va='center',bbox=dict(facecolor='white',lw=0,pad=1))
for j,v in enumerate((u,l)):
 c.plot([2.01,v],[j,j],color=blue,lw=2)
 c.plot([v,2.159],[j,j],'--',color=orange,lw=1.6)
 c.plot([v],[j],'o',mfc='white',mec='black',ms=4)
 c.text(v-.003,j+.13,'%.3f'%v,ha='right',fontsize=8.1)
c.text(2.031,.51,'Stable',ha='center',color=blue)
c.text(2.141,.51,'Unstable',ha='center',color=orange)
save(f,'radial_steps')

batch,dist_m,dist_p,rest_m,rest_p=load('transfer').T[:5]
sizes,counts,minima,maxima=load('pool_summary').T
assert (counts[1:].sum()==247 and minima[0]>1 and maxima[1:].max()<1)
fig=plt.figure(figsize=(510/72,169/72))
a,b,c=[fig.add_axes([left,.277,width,.582]) for left,width in ((.071,.247),(.359,.254),(.73,.251))]
for i,(ax,title) in enumerate(zip([a,b],['(a)  Source perturbation','(b)  New expert direction'])):
    ax.set_title(title,pad=7)
    ax.set(ylim=(8.54,.46),yticks=batch)
    ax.tick_params(labelsize=8.1)
    if i:ax.tick_params(axis='y',labelleft=False,length=0)
    ax.grid(axis='y',lw=.55)
a.set(ylabel='Target batch',xlim=(80.35,82.85),xticks=[80.5,81,81.5,82,82.5],xlabel='Separation after one step (%)')
b.set(xlim=(.934,1.082),xticks=[.94,.97,1.,1.03,1.06],xlabel='Restricted coupling')
b.axvspan(1,1.09,color='#fceadd',zorder=-3)
b.axvline(1,ls='--',lw=.9,color='#243749')
groups=[]
for ax,l,r in [(a,dist_m,dist_p),(b,rest_m,rest_p)]:
    ax.hlines(batch,l,r,color='#93a7b8',lw=.85)
    for vals,m,col,label in [(l,'s',blue,r'$\epsilon=-0.08$'),(r,'o',orange,r'$\epsilon=+0.08$')]:
        h,=ax.plot(vals,batch,marker=m,ms=4.4,ls='none',mec=col,mfc=col,mew=1,zorder=4)
        if ax is a:groups.append((h,label))
fig.legend(*zip(*groups),loc='lower center',bbox_to_anchor=(.336,.001),ncol=2,handlelength=1,handletextpad=.38,columnspacing=1.4,fontsize=8.4)
c.set_title('(c)  Averaging losses',pad=7)
c.set(xlim=(.5,8.5),xticks=sizes,ylim=(.59,1.122),yticks=[.6,.7,.8,.9,1.,1.1],xlabel='Number of batches',ylabel=r'Coupling $\kappa$')
c.tick_params(labelsize=8.1)
c.grid(axis='y',lw=.55)
c.axhspan(1,1.13,color='#fceadd',zorder=-3)
c.axhline(1,ls='--',lw=.9,color='#243749')
c.vlines(1,minima[0],maxima[0],color=orange,lw=1.8)
c.hlines([minima[0],maxima[0]],.81,1.19,color=orange,lw=1.2)
c.text(1.5,1.058,'Single-batch range',va='center',fontsize=8.1,color='#88320E')
c.plot(sizes[1:],maxima[1:],ls='none',marker='v',mec=blue,mfc='white',ms=5.2,mew=1.2)
c.text(4.65,.905,'Upper bounds',color=blue,fontsize=8.4,ha='center')
fig.text(.856,.069,r'$\epsilon=+0.08$',fontsize=8.4,ha='center',va='center')
save(fig,'transfer')
