import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, csv, hashlib
from collections import defaultdict
import sys, os
if not __debug__: raise RuntimeError('Enable assertions')
os.environ.setdefault('SOURCE_DATE_EPOCH', '1798416000')
mpl.use('Agg')
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib import ticker as tk
p=Path('projected.csv')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='f8bf9e8b117dfee8803e21180a39e4db07bf0514c59ddaf89d67360b127be715'
with p.open() as inp:
 c=defaultdict(list)
 for row in csv.DictReader(inp):
  e,r,s,n,y,a=(float(row[k]) for k in ['epsilon','r_eta','sign','update','A1','full_amplitude_ratio'])
  c[e,r,s].append((n,y,a))
def last(e,r):
 arms=[np.array(sorted(c[e,r,j])) for j in [-1,1]]
 assert np.array_equal(arms[0][:,0],arms[1][:,0])
 good=np.maximum(arms[0][:,2],arms[1][:,2])<=1.4
 return np.logical_and.accumulate(good).sum()-1
def fit(e,r,s):
 n,y,a=np.array(sorted(c[e,r,s])).T
 end=last(e,r)+1
 n,y=n[:end],y[:end]
 assert len(n)>=2 and max(a[:end])<=1.4
 assert (n==np.arange(len(n))).all()
 return np.polyfit(n,np.log(y),1)[0]
def theory(e,r):
 z=.2*r*(1-e)
 return np.log1p(.5*(np.hypot(z-.2,.4*np.sqrt(r))-.2-z))
def offset(e):
 return e/(1-e)
def delay(r):
 return 5+5/r
def rate(e,r):
 return .5*(fit(e,r,-1)+fit(e,r,1))
def deficit(e,r,f):
 return 100*(1-delay(r)*(f(e,r)-f(-e,r))/(offset(e)-offset(-e)))
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,'mathtext.fontset':'dejavusans','axes.linewidth':.75,'svg.fonttype':'path','text.color':'#132d40','axes.labelcolor':'#132d40','axes.edgecolor':'#344a5b','xtick.color':'#344a5b','ytick.color':'#344a5b','xtick.major.width':.7,'ytick.major.width':.7,'xtick.major.size':3,'ytick.major.size':3,'ytick.direction':'out','xtick.direction':'out'})
fig,ax=plt.subplots(1,2,figsize=(7.1,2.48))
fig.subplots_adjust(left=.084,right=.978,wspace=.31,bottom=.211,top=.744)
a,b=ax
for it,t in enumerate(ax):
 t.spines[['right','top']].set_visible(False)
 t.grid(axis='y',color='#dee6eb',lw=.55,zorder=-1)
 t.set_axisbelow(True)
 t.tick_params(labelsize=8,pad=3)
 t.set_title(['(a)  Growth and decay','(b)  Secant slopes near onset'][it],loc='left',fontsize=10,fontweight='normal',pad=6)
t=np.linspace(-.205,.331,350)
g=np.geomspace(.21,4.75,350)
ee=np.array([-.24,-.08,.08,.24])
mg=np.array([.08,.24])
a.axhline(0,color='#637988',lw=.7)
a.axvline(0,color='#637988',lw=.7)
b.axhline(0,color='#637988',lw=.7)
labels=[];hist=[]
for r,col,m in [(4,'#096c9f','o'),(1,'#bf4b0c','s'),(.25,'#177664','^')]:
 measured=np.array([rate(e,r) for e in ee])
 hist.extend(zip(measured,theory(ee,r),offset(ee)/delay(r)))
 a.plot(t,100*theory(t/(1+t),r),lw=1.2,color=col)
 a.plot(offset(ee),measured*100,ls='none',marker=m,ms=5,mec=col,mew=1.25,mfc='white',zorder=4)
 if r==4:
  for e in mg:b.plot(g,deficit(e,g,theory),lw=1.2,color="#38576c")
 b.plot([r,r],[deficit(e,r,rate) for e in mg],color=col,ls='none',marker=m,ms=5,mec=col,mew=1.2,mfc='white',zorder=4)
 labels.append(Line2D([0],[0],ls='none',color=col,marker=m,ms=5,mec=col,mew=1.2,mfc='white',label=r'$r_\eta = '+str(r)+'$'))
 print('r = %g, shortfalls (percent) %.6f %.6f'%(r,*[deficit(e,r,rate) for e in mg]))
a.set_xlabel(r'Spectral offset  $\epsilon_s$');a.set_ylabel(r'Logarithmic rate  $10^2\,\gamma_s$')
a.set_xlim(-.224,.344);a.set_ylim(-3.9,5.05);a.set_xticks([-.2,-.1,0,.1,.2,.3]);a.set_yticks([-3,-2,-1,0,1,2,3,4])
a.xaxis.set_major_formatter(tk.FuncFormatter(lambda x,pos: ('%.1f'%x).replace('-','−') if abs(x)>.001 else '0'))
b.set_xscale('log',base=2);b.set_xlim(.2,5);b.set_ylim(-.17,6.5);b.set_xticks([.25,.5,1,2,4],['0.25','0.5','1','2','4']);b.set_yticks([0,1,2,3,4,5,6])
b.set_xlabel(r'Learning-rate ratio  $r_\eta$')
b.set_ylabel(r'Shortfall from $1/T_*$  (%)')
b.text(.265,4.58,r'$|\epsilon|=0.24$',fontsize=9,color='#374d61')
b.text(.265,1.42,r'$|\epsilon|=0.08$',fontsize=9,color='#374d61')
labels.append(Line2D([0],[0],ls='-',color='#32495b',lw=1.2,label='Discrete linearization'))
fig.legend(handles=labels[::-1],ncol=4,loc='upper center',borderaxespad=0.4,frameon=False,fontsize=8.6,handlelength=1.8,handletextpad=.4,columnspacing=1.9)
mm,dd,ff=np.array(hist).T
print('norm errors',100*np.linalg.norm(mm-dd)/np.linalg.norm(mm),100*np.linalg.norm(mm-ff)/np.linalg.norm(mm))
dest=Path('rates.pdf')
fig.savefig(dest,facecolor='white',metadata={'Title':'Growth and decay in a replicated SmolLM2 layer','CreationDate':None,'ModDate':None})
