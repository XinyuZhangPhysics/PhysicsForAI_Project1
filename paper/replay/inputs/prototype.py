from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
font=next(f for f in ['Liberation Sans','Arial','Helvetica','DejaVu Sans'] if f in {t.name for t in font_manager.fontManager.ttflist})
mpl.rcParams.update({'font.family':font,'font.size':8.2,'mathtext.fontset':'dejavusans','axes.labelsize':8.8,'axes.titlesize':9.2,'axes.titlepad':5.5,'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,'pdf.fonttype':42,'lines.linewidth':1.2,'grid.linestyle':(0,(3,3))})
a,mu=.5,.55
eta=1/mu
n=np.arange(6)
def trace(x,u):
    rows=[]
    for j in n:
        assert x*u==0 and x*x+u*u>0
        t=np.tanh(u)
        rows.append([x,u,(x/a)**2])
        gx=mu*x-t/(1+np.exp(x*t))
        gu=mu*u-x*(1-t*t)/(1+np.exp(x*t))
        nx,nu=eta*t/2,eta*x/2
        np.testing.assert_allclose([x-eta*gx,u-eta*gu],[nx,nu],rtol=1e-14,atol=1e-15)
        x,u=nx,nu
    return np.array(rows).T
x1,u1,v1=trace(a,0)
x2,u2,v2=trace(0,a)
np.testing.assert_array_equal(v1==0,n%2==1)
np.testing.assert_array_equal(v2==0,n%2==0)
np.savetxt(root/'axis_exchange.csv',np.stack((n,x1,u1,v1,x2,u2,v2),axis=1),header='step,x_A,u_A,variance_A_over_a2,x_B,u_B,variance_B_over_a2',delimiter=',',fmt='%.16g',comments='')
blue='#0968A0'
orange='#B94415'
ink='#192a35'
fig=plt.figure(figsize=(246/72,142/72))
left=fig.add_axes([.122,.33,.319,.519])
right=fig.add_axes([.607,.33,.369,.519])
left.set_title('(a)  Output geometry')
g=np.linspace(-1,1,251)
X,Y=np.meshgrid(g,g)
Z=X*np.tanh(Y)
left.contourf(X,Y,Z,levels=[-1,0,1],colors=['#fdf0e9','#eaf4fa'])
left.contour(X,Y,Z,levels=[-.56,-.30,-.11],colors=orange,linestyles='dashed',linewidths=.72)
left.contour(X,Y,Z,levels=[.11,.30,.56],colors=blue,linewidths=.72)
left.axhline(0,color=ink,lw=.75)
left.axvline(0,color=ink,lw=.75)
for sign in [1,-1]:
    for pos in [.42,.79]:
        u=sign*pos
        left.annotate('',xy=(.8*np.tanh(u),u),xytext=(0,u),arrowprops=dict(arrowstyle='->',lw=1.1,mutation_scale=7,color=ink,shrinkA=0,shrinkB=0))
left.set(xlim=(-1,1),ylim=(-1,1),xticks=[-1,0,1],yticks=[-1,0,1],xlabel=r'Expert $x$',ylabel=r'Router $u$')
right.set_title('(b)  Expert variance')
right.set(xlim=(-.3,5.3),ylim=(-.055,1.055),xticks=n,yticks=[0,.5,1],yticklabels=['0','0.5','1'],xlabel=r'Update $n$',ylabel=r'$\mathcal{V}_n/a^2$')
right.grid(axis='y',color='#cbd6dd',lw=.65)
for v,col,m,ls,face in [(v1,blue,'o','-',blue),(v2,orange,'s','--','white')]:
    right.plot(n,v,marker=m,ms=4.2,color=col,mec=col,mfc=face,mew=1,ls=ls)
legend=[Line2D([],[],lw=.8,color=blue),Line2D([],[],lw=.8,color=orange,ls='--'),*right.lines]
fig.legend(legend,[r'$h\mathcal{F}>0$',r'$h\mathcal{F}<0$',r'$(a,0)$',r'$(0,a)$'],loc='lower center',ncol=4,bbox_to_anchor=(.516,-.002),handlelength=1.42,handletextpad=.34,columnspacing=.92,fontsize=8.2)
fig.savefig(root/'prototype_geometry.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(root/'prototype_geometry.png',dpi=300)
