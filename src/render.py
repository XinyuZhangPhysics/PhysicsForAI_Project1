from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D

from argparse import ArgumentParser
parser=ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--transfer',type=Path,required=True)
args=parser.parse_args()
out=args.output
out.mkdir(parents=True,exist_ok=True)
font=next(f for f in ['Liberation Sans','Arial','Helvetica','DejaVu Sans'] if f in {t.name for t in font_manager.fontManager.ttflist})
blue='#0968A0'
orange='#B94415'
gray='#506271'
grid='#CBD6DD'
mpl.rcParams.update({'font.family':font,'font.size':8.8,'mathtext.fontset':'dejavusans','axes.labelsize':9.1,'axes.titlesize':9.7,'axes.titlepad':6.8,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.size':2.7,'ytick.major.size':2.7,'xtick.major.width':.65,'ytick.major.width':.65,'legend.frameon':False,'pdf.fonttype':42,'lines.linewidth':1.4,'grid.linestyle':(0,(3,3)),'grid.linewidth':.46,'grid.color':grid})

def sheet(height,layout,base=33,head=19):
 f=plt.figure(figsize=(510/72,height/72))
 return f,*[f.add_axes([x/510,base/height,w/510,(height-base-head)/height]) for x,w in layout]

def save(f,name):
 f.canvas.draw()
 for txt in f.findobj(mpl.text.Text):
  if txt.get_visible() and txt.get_text():
   l,b,r,t=txt.get_window_extent().extents
   if min(l,b,f.bbox.width-r,f.bbox.height-t)<-.5:print(name,txt.get_text(),l,b,r,t)
 f.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
 plt.close(f)

def tag(a,x,y,s,color='black',**kw):
 a.text(x,y,s,ha='center',va='center',color=color,**kw)

def arrow(a,x,y,u,v,color='black',gap=0):
 a.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='->',lw=.95,color=color,shrinkA=gap,shrinkB=0,mutation_scale=8))

def triple(titles):
 f,*axs=sheet(147,[(34,121),(207,121),(376,126)],35,19)
 for a,t in zip(axs,titles):a.set_title(t)
 return f,*axs

f,a,b,c=triple(['(a)  Drive at zero margin','(b)  Two instabilities','(c)  Growth of the output'])
x=np.linspace(-1.5,1.5,401)
a.axhline(0,lw=.6,color=gray)
a.axvline(0,lw=.6,color=gray)
for sign,col,ls in [(1,blue,'-'),(-1,orange,'--')]:
 a.contour(x,x,np.outer(np.tanh(x),x),levels=sorted(sign*np.array([.16,.48,.95])),colors=col,linestyles=ls,linewidths=.95)
 tag(a,sign*.86,1.23,'$q'+('>' if sign>0 else '<')+'0$',col,bbox=dict(facecolor='white',edgecolor='none',pad=.45))
 for u in sign*np.array([.30,.63,1.]):arrow(a,0,u,.8*np.tanh(u),u)
a.set(xlabel='Expert contrast $x$',ylabel='Router contrast $u$',xticks=[-1,0,1],yticks=[-1,0,1])
b.set(xlim=(0,2),ylim=(0,1.5),xlabel=r'Sector stiffness $\eta\mu$',ylabel=r'Mixed stiffness $\eta/2$',yticks=[0,.5,1,1.5],xticks=[0,.5,1,1.5,2])
b.fill([0,0,.5,1],[0,1.5,1.5,1],color='#E3F1FA',lw=0)
b.fill([2,2,1.5,1],[0,1.5,1.5,1],color='#FDECE1',lw=0)
b.fill([.5,1,1.5],[1.5,1,1.5],color='#E4E0F1',lw=0)
b.plot([0,1.5],[0,1.5],c=blue)
b.plot([.5,2],[1.5,0],'--',c=orange)
b.axhline(.75,color=gray,ls=':',lw=.8)
for xx,col,name in [(.55,blue,'A'),(1.45,orange,'B'),(.9,'black','C')]:
 b.plot(xx,.75,'o',ms=4.1,c=col)
 tag(b,xx,.94 if name!='C' else .57,name,col)
 if name!='C':arrow(b,xx,.75,.44*xx,.33,col,1.4)
tag(b,.27,1.28,'Soft',blue)
tag(b,1.73,1.28,'Hard',orange)
tag(b,1,1.36,'Both')
tag(b,1,.14,'Stable')
c.set(yscale='log',xlim=(-.05,5.06),ylim=(.01,10),xticks=range(6),xlabel='Update $n$',ylabel=r'Output ratio $|q_n/q_0|$')
c.set_yticks([.01,.1,1,10],['0.01','0.1','1','10'])
c.yaxis.set_minor_locator(NullLocator())
c.grid(axis='y')
n=np.arange(6)
ms=lambda z:1-z+.75
mh=lambda z:1-z-.75
np.testing.assert_allclose([ms(.55),mh(1.45),ms(.9),mh(.9)],[1.2,-1.2,.85,-.65])
for r,col,ls in [(ms(.55),'black','-'),(ms(.9),blue,'-'),(mh(.9),orange,'--')]:
 c.plot(n,r**(2*n),ls+'o',c=col,ms=3.25,clip_on=False)
tag(c,1.62,5.3,'A (+1.2), B (−1.2)')
tag(c,3.85,.61,'C soft',blue)
tag(c,4.1,.080,'C hard',orange)
save(f,'prototype_geometry')

f,a,b,c=triple(['(a)  Reflected probes','(b)  Separate prediction','(c)  Coupled relaxation'])
a.set(xlabel='Expert amplitude',ylabel='Router amplitude',xlim=(-2.1,2.1),ylim=(-2.1,2.1),xticks=[-1,0,1],yticks=[-1,0,1],aspect='equal')
a.axhline(0,color=grid,lw=.6)
a.axvline(0,color=grid,lw=.6)
k=.5
x=np.linspace(-2.1,2.1,401)
X,Y=np.meshgrid(x,x)
a.contour(x,x,X**2+Y**2+2*k*X*Y,levels=[2*(1-k),2*(1+k)],colors='#8095A3',linewidths=.65)
a.plot([-1,1,1,-1,-1],[-1,-1,1,1,-1],':',color=gray,lw=.85)
for s,col,ls,mk in [(-1,blue,'-','o'),(1,orange,'--','s')]:
 a.plot([-1,1],[-s,s],ls+mk,c=col,ms=5,mec='white')
 for sign in [-1,1]:
  tag(a,sign*1.52,sign*s*1.28,'$'+('-' if sign<0 else '')+r'\mathbf{v}_{'+('+' if s>0 else '-')+'}$',col)
scale=np.unique(np.r_[np.linspace(0,1.5,601),1/(1+k),1])
for ax,ytitle in [(b,'Relative error'),(c,'Multiplier magnitude')]:
 branches=np.array([np.abs(1-scale*((1-k*k)/(1+s*k) if ax==b else (1+s*k))) for s in (-1,1)])
 worst=branches.max(axis=0)
 assert np.isclose(min(worst),k) and scale[worst.argmin()]==1
 if ax==b:pred=branches
 else:np.testing.assert_allclose(pred[::-1],branches)
 ax.fill_between(scale,worst,1.36,color='#E9F1F6')
 for curve,col,style in zip(branches,[blue,orange],['-','--']):
  ax.plot(scale,np.where((curve<worst)|(scale==1)|(scale==0),curve,np.nan),style,c=col,lw=.95)
  ax.plot(scale,np.where(curve>=worst,curve,np.nan),style,c=col,lw=1.8)
 ax.plot([0,1,1],[k,k,0],':',color=gray,lw=.9)
 ax.plot(1,k,'o',ms=4.5,c='black')
 ax.set(xlim=(0,1.5),ylim=(0,1.36),xlabel=r'Scale $c$',ylabel=ytitle,yticks=[0,.5,1],xticks=[0,.5,1,1.5])
 tag(ax,.27,1.065,'Hard' if ax==b else 'Soft',orange if ax==b else blue)
 tag(ax,1.315,.49,'Soft' if ax==b else 'Hard',blue if ax==b else orange)
 tag(ax,.91,.81,r'$\kappa=0.5$',fontsize=8.4)
save(f,'reflection')

with args.transfer.open() as src:
 rows={(int(row['sample']),float(row['epsilon'])):row for row in csv.DictReader(src)}
assert len(rows)==16
f,a,b=sheet(190,[(34,211),(292,211)],57,21)
for ax,key,title,xlab in [(a,'odd_retention_reconstructed','(a)  The source perturbation contracts','Separation after one step (% of initial)'),(b,'router_fixed','(b)  A different direction can grow',r'Restricted coupling $h_1 b_{\mathcal{T}}/\sqrt{\mu\lambda}$')]:
 ax.set_title(title)
 ax.set(yticks=range(1,9),ylim=(8.55,.45),xlabel=xlab)
 ax.grid(axis='y')
 ax.axhline(6.5,color=gray,lw=.6,ls=':')
 for i in range(1,9):
  z=[rows[i,e] for e in [-.08,.08]]
  assert all(r['cohort']==('primary' if i<=6 else 'replication') for r in z)
  v=[float(r[key])*(100 if ax==a else 1) for r in z]
  assert (max(v)<100 if ax==a else v[0]<1<v[1])
  ax.plot(v,[i,i],c='#859AA8',lw=.9)
  for h,m,col in zip(v,['s','o'],[blue,orange]):ax.plot(h,i,m,ms=4.55,mec=col,mfc=col if i<=6 else 'white')
a.xaxis.set_label_coords(.5,-.17)
b.xaxis.set_label_coords(.5,-.17)
a.set(ylabel='Target batch',xlim=(80.4,83),xticks=np.arange(80.5,83.1,.5))
b.set(xlim=(.915,1.085),xticks=[.92,.96,1,1.04,1.08])
b.axvspan(1,1.085,color='#FDECE1',zorder=-1)
b.axvline(1,color='black',ls='--',lw=.95)
f.legend(handles=[Line2D([],[],marker=m,ls='',color=co,mfc=fc,label=l,ms=4.8) for m,co,fc,l in [('s',blue,blue,r'$\epsilon=-0.08$'),('o',orange,orange,r'$\epsilon=+0.08$'),('o','black','black','Primary (filled)'),('o','black','white','Replication (open)')]],loc='lower center',ncol=4,handlelength=1,columnspacing=2.3,borderaxespad=.05)
save(f,'transfer')

f,a,b=sheet(141,[(33,209),(295,211)],35,20)
a.set_title('(a)  Perturbations of a balanced split')
b.set_title('(b)  Same balanced history, different stability')
a.set(xlim=(-.5,2.5),ylim=(-1.91,1.91),yticks=[-1,0,1],xticks=[0,1,2],xticklabels=['Separation',r'$+a$ pair',r'$-a$ pair'],ylabel=r'Router displacement $u_i/a$')
a.tick_params(axis='x',length=0,pad=6)
a.axhline(0,color=gray,lw=.6)
for cut in (.5,1.5):a.axvline(cut,color=grid,lw=.6,ls='--')
for j in range(3):
 for s,mk,col in [(1,'o',orange),(-1,'s',blue)]:
  for t in (-1,1):
   xx=j+t*.18
   dv=s if j==0 else (t if (j==1 and s==1) or (j==2 and s==-1) else 0)
   if dv:arrow(a,xx,s,xx,s+.74*dv,'black',3)
   a.plot(xx,s,mk,ms=5.15,mec=col,mfc=col)
a.set_xlabel('Perturbation direction',labelpad=4.2)
a0=.05
t=np.tanh(a0)
b0=t/(1+t*t)
d=1-b0*t
r=np.linspace(0,.85,601)
baseval=d*d*(t*(1-t*t)/a0-1)/a0**2
b.set(xlim=(0,.85),ylim=(-4.35,1.65),xticks=[0,.2,.4,.6,.8],yticks=[-4,-2,0,1],xlabel=r'Target shift $\delta/a$',ylabel=r'$N^2\det H_\sigma/a^2$')
b.axhspan(0,1.65,color='#E3F1FA')
b.axhline(0,color='black',lw=.75)
b.axhline(baseval,ls=':',color='black',lw=1.3)
for s,col,ls in [(-1,blue,'-'),(1,orange,'--')]:
 z=baseval-s*r*d*t*(3-t*t)/a0-r*r*t*t
 H=np.zeros((len(r),2,2))
 H[:,0,0]=.25
 H[:,1,1]=(d*b0*(1-t*t)/a0-s*r*a0*b0*(1-t*t))/4
 H[:,0,1]=H[:,1,0]=-(d+s*r*a0*t)/4
 np.testing.assert_allclose(z,16*np.linalg.det(H)/a0**2,atol=1e-11)
 b.plot(r,z,ls,color=col,lw=1.55)
 if s==-1:
  root0=min(np.roots([-t*t,d*t*(3-t*t)/a0,baseval]))
  assert abs(root0-.443298922)<1.e-8
  b.plot([root0,root0],[0,-4.35],color=gray,ls=':',lw=.85,zorder=0)
  b.plot(root0,0,'o',color=blue,ms=4)
  print('Fig. 4, first crossing',root0)
tag(b,.183,.88,r'B, $-a$ pair',blue)
tag(b,.675,-.72,'A, both pairs')
tag(b,.18,-3.26,r'B, $+a$ pair',orange)
tag(b,root0-.079,-3.85,f'{root0:.3f}')
b.grid(axis='y')
save(f,'split')
