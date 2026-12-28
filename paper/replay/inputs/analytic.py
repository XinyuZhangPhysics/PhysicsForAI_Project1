from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D

out=Path('.')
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
  print('Fig. 3, first crossing',root0)
tag(b,.183,.88,r'B, $-a$ pair',blue)
tag(b,.675,-.72,'A, both pairs')
tag(b,.18,-3.26,r'B, $+a$ pair',orange)
tag(b,root0-.079,-3.85,f'{root0:.3f}')
b.grid(axis='y')
save(f,'split')
