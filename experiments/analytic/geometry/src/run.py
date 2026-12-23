import sympy as s

def zero(expr):
    assert s.simplify(expr)==0,expr

def trunc(expr,v,n):
    return s.series(expr,v,0,n+1).removeO().expand()

k,a,d,u,v=s.symbols('k a delta u v',positive=True)
r=s.symbols('r', real=True)
A=s.Matrix([[1,k],[k,1]])
I=s.eye(2)
J=I-A
for sign in [1,-1]:
    w=s.Matrix([1,sign])
    assert (A*w-(1+sign*k)*w).expand()==s.zeros(2,1)
    zero((1-k*k)/(1+sign*k)-(1-sign*k))
e=s.symbols('e',real=True)
zero((1-e)*(1+k)-(1+e)*(1-k)-2*(k-e))
zero(1-k**2-(1-e)*(1+k)-(e-k)*(1+k))
g1,g2,h1,h2=s.symbols('g1 g2 h1 h2')
zero((g1+h1)+(g2+h2)-(g1+h2)-(g2+h1))
assert (J*J-k**2*I).expand()==s.zeros(2)
assert ((1-k*k)*I-A-A*J).expand()==s.zeros(2)
M=s.diag(1,2)
p=s.Matrix([1,1])
assert s.det(p.row_join((I-M*A)*p)).subs(k,s.Rational(1,4))!=0
print('IV | normalized pair, minimax contact, exchange, signed error and nonoptimal mobility checked')
eps=s.symbols('epsilon_s')
B=s.Matrix([[1/u,s.sqrt(1+eps)/s.sqrt(u*v)],[s.sqrt(1+eps)/s.sqrt(u*v),1/v]])
zero(B.det()+eps/(u*v))
small=(B.trace()-s.sqrt(B.trace()**2-4*B.det()))/2
zero(s.diff(s.log(1-small),eps).subs(eps,0)-1/(u+v))
print('V | isolated two-sector critical slope checked for arbitrary positive directional times')
N=s.symbols('N',integer=True,positive=True)
mu2,mu3,mu4=s.symbols('mu2 mu3 mu4')
q=s.symbols('q')
Z=1+mu2*q**2/2+mu3*q**3/6+mu4*q**4/24
zero(trunc(s.diff(Z,q)/Z,q,3)-(mu2*q+mu3*q**2/2+(mu4-3*mu2**2)*q**3/6))
for sign in [1,-1]:
    for m in [3,4]:
        S=N*(1+(-1)**m)/2/N**s.Rational(m,2)
        curvature=m*(m-1)*(sign/s.sqrt(N))**(m-2)-m*S
        zero(curvature-(6*sign/s.sqrt(N) if m==3 else 8/N))
print('VI | centered softmax expansion, cubic and quartic angular factors checked for even N')
X,U=s.symbols('X U',positive=True)
for task in ('A','B'):
    labels=[d,-d] if task=='A' else [d,d]
    sums=[sum(-(h+delta)*X*(U*h)**m/4 for h in (-1,1) for delta in labels) for m in [1,2]]
    zero((sums[0]/N).subs(X,N/U)+1)
    zero(sums[1]/(2*N)-(0 if task=='A' else -d*X*U**2/(2*N)))
    F=s.symbols('F')
    mean=sum((h*F-h-delta)**2/8 for h in (-1,1) for delta in labels)
    zero(mean-((F-1)**2+d*d)/2)
print('VI | balanced histories, threshold contraction and distinct cubic moments checked')
t=trunc(s.tanh(a),a,7)
res=trunc(1/(1+t**2),a,6)
shift=4*a/9+r*a**3
det=res**2*(t*(1-t**2)/a-1)+shift*res*t*(3-t**2)-shift**2*t*t
zero(trunc(det,a,5)-(3*r+s.Rational(559,405))*a**4)
zero(trunc(a/(res**2*t*(1-t**2))-1,a,3)-10*a**2/3)
print('C | simultaneous limit, 559/405 and 10/3 verified')

x0,y0=s.symbols('x0 y0',real=True)
pair=s.Matrix([[1,k],[k,1]])
out=pair*s.Matrix([x0,y0])
q0=1-k**2
zero((1-k)**2*out.dot(out)-q0**2*(x0**2+y0**2)+2*k*(1-k)**2*(x0-y0)**2)
zero((1+k)*(1-k)/u-(1-k)*(1+k)/u)
zero((1+k)*(1-e)-(1-k)*(1+e)-2*(k-e))
dt=(u-v)/(u+v)
zero(1/u+1/v-4/((u+v)*(1-dt**2)))
zero(B.subs(eps,0).trace()-1/u-1/v)
zero(B.subs(eps,0).det())
print('Geometry | reflected interval, one-sided norm bound and threshold trace verified')
