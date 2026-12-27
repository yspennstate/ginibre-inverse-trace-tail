"""Exact arithmetic checks for LRMT018. Run in out/ with Python 3.9+."""
from fractions import Fraction as F
from math import factorial as fact

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
print("command (in out/): python3 -I -S -B CHECK.py > CHECK.log")
print("sizes n=1,2,3,8,10000; seed=none (exhaustive rational grids and symbolic identities)")
print("All comparisons are exact. No matrix simulations.")

# Integrate x^k against the unit exponential density for k >= 0.
def ex(p):
    return sum(c * fact(k) for k, c in p.items())

def product(p, q):
    r = {}
    for k,c in p.items():
        for j,d in q.items():
            r[k+j] = r.get(k+j, F(0)) + c*d
    return r

# n=1 has no gaps. For n=2 the ordered density is
# exp(-2m-d) d^2, with m the minimum and d the gap.
assert F(1,2) * fact(2) == 1
gap1, gap2 = (F(fact(2-j),fact(2)) for j in (1,2))
assert (gap1/2, gap2/4) == (F(1,4), F(1,8))
print("n=1: B=0, V=1/X; n=2: integral=1, E B=1/4, E B^2=1/8")
f = {1:F(8,11), 2:-F(1,11)}
sq = product(f, f)
shift = {k-1:v for k,v in sq.items()}
assert (ex(f), ex(shift), ex(sq)) == (F(6,11), F(38,121), F(56,121))
assert 2*ex(f) - ex(shift) - ex(sq)/2 == F(6,11) > F(1,2)
print("E f=6/11, E(f^2/X)=38/121, E(f^2)=56/121; bound=6/11")
for n in (1,2,3,8,10000):
    mean = F(n-1,n)*gap1
    assert 2*ex(f) - ex(shift) - mean*ex(sq) == F(6,11) + F(28,121*n)
    assert mean - F(1,2) == -F(1,2*n)
    assert F(n-1,n)**2 * gap2 <= F(1,2)
    for k in sorted({1, n-1, n}):
        if k > 0:
            assert F(n-k,n*k) <= F(1,k)
print("finite n: lower bound=6/11+28/(121n); t^-2 coefficient for V_n=-1/(2n)")

# Rational substitutions in both deterministic comparison functions.
total = 0
for u in range(17):
    for v in range(17):
        a,b = F(u,4), F(v,4)
        for x in (F(1,10000), F(1,4), F(1), F(3), F(10000)):
            w = 1/x + a/(1+x*a) + b/(1+x*b)
            z = a+b
            low = 1/x + z/(1+x*z)
            assert low <= w <= 1/x+z
            assert x - 1/w >= x*x*z/(1+2*x*z) >= x*x*z - 2*x**3*z*z
            if b == 0:
                assert low == w
            total += 1
print("variance sandwich and reciprocal lower bound checked on",total,"triples")

# Dimensionless endpoints y=tX, a=B/t.
for j in range(1001):
    a = F(j,2000)
    lo,hi = 1+a-a*a, 1/(1-a)
    assert 1 <= lo <= 1+a <= hi <= 2
    assert hi - (1+a) <= 2*a*a
    assert 1-lo+a*lo*(2-lo) == a*a-a**3*(1-a)**2 >= 0
    assert 1/lo + a/(1+a*lo) >= 1 and 1/hi + a == 1
    assert abs(hi*hi-1) <= 6*a
print("both event thresholds checked for a=j/2000, 0<=j<=1000")

# Expand (1+t)^(-1)+t(1+t)^(-3)-6t(1+t)^(-4)-1/t
# after multiplication by t(1+t)^4.
q = {0:1,1:1}
cube = product(product(q,q),q)
poly = {}
for p,sgn in ((product({1:1},cube),1),(product({2:1},q),1),
              ({2:6},-1),(product(q,cube),-1)):
    for k,v in p.items():
        poly[k] = poly.get(k,0)+sgn*v
assert {k:v for k,v in poly.items() if v} == {0:-1,1:-3,2:-8}
print("independent lower tail check: numerator of difference = -1-3t-8t^2")

# Stress test the need for independence. B=X/2 has the same allowed
# first and second moments, but E[X B] is twice the factored value.
assert ex({1:F(1,2)}) == ex({2:F(1,4)}) == F(1,2)
assert ex({2:F(1,2)}) == 1
print("dependence test B=X/2: E B=E B^2=1/2, E[X B]=1")
print("Round 1 checks passed")

# Round 2. Integrate the symmetric functions of gaps exactly. Expand
# both Vandermonde determinants and use permutation symmetry to fix
# the first permutation to the identity. The common m! cancels.
from itertools import permutations
from math import prod

print("Round 2: n=1..7, exact factorial integrals, seed=none")
print("n  E B  E B^2  E C  [t^-3]P(V_n>t)  [t^-3]P(Y V_n>t)")
for n in range(1,8):
    m = n-1
    normalizer = first = second = diagonal = 0
    for perm in permutations(range(m)):
        sign = (-1)**sum(x>y for i,x in enumerate(perm) for y in perm[i+1:])
        degrees = [2+i+x for i,x in enumerate(perm)]
        weight = sign * prod(fact(j) for j in degrees)
        normalizer += weight
        for i,d in enumerate(degrees):
            first += weight//d
            diagonal += weight//(d*(d-1))
            for k,e in enumerate(degrees):
                second += weight//(d*(e-(k==i)))
    assert normalizer > 0
    b1 = F(first,normalizer*n)
    b2 = F(second,normalizer*n*n)
    c1 = F(diagonal,normalizer*n*n)
    assert (b1,b2,c1) == (F(m,2*n),F(m*(2*m+1),6*n*n),F(m*(m+2),6*n*n))
    third = b2-c1-b1+F(1,6)
    direct = 1-6*b1-6*(b2+c1)+12*b2
    assert third == F(2-n*n,6*n*n)
    assert direct == 6*third == F(2,n*n)-1
    print(n,b1,b2,c1,third,direct)

# Exact rational roots: theta_i = y u_i/(1+y u_i) gives y=1+sum(theta_i).
# Also test the kernel z/(1+z) at the cutoff and inside.
count = 0
for j in range(17):
    for k in range(17):
        theta = (F(j,32), F(k,32))
        y = 1+sum(theta)
        u = [v/((1-v)*y) for v in theta]
        q,p = sum(u),sum(v*v for v in u)
        assert 1/y+sum(v/(1+y*v) for v in u) == 1
        if q <= F(1,2):
            assert 1 <= y <= 2 and y-1 <= 2*q
            assert abs(y-1-q) <= 4*q*q
            assert abs(y-1-q-q*q+p) <= 18*q**3
            assert abs(y*y-1-2*q) <= 12*q*q and y**3-1 <= 14*q
            count += 1
        for a in (F(0),F(1,1000),F(1,4),F(1,2),F(1)):
            x = a/q if q else F(1)
            z = sum(x*v/(1+x*v) for v in u)
            w = z/(1+z)
            assert 0 <= w <= F(1,2)
            assert 0 <= w-x*q+x*x*(q*q+p) <= 4*(x*q)**3
            assert abs(w*w-(x*q)**2) <= 4*(x*q)**3
assert F(2**3,3*fact(4))*2 == F(2,9)
print("theta_i=0,1/32,...,1/2 in two coordinates;",count,"roots with q<=1/2")
print("exponential kernel: 289 pairs x 5 arguments including zero and the cutoff")
print("reciprocal shape-four gamma positive-part bound: 2/(9u^4)")

# Round 3. Use pairs of Python integers as Gaussian integers.
# No square roots are needed for the squared directional derivatives.
from itertools import product as cartesian
def addc(z,w):
    return (z[0]+w[0], z[1]+w[1])

def mulc(z,w):
    return (z[0]*w[0]-z[1]*w[1], z[0]*w[1]+z[1]*w[0])

def conjc(z):
    return (z[0],-z[1])

def norm2(z):
    return z[0]**2+z[1]**2

def sumc(xs):
    total=(0,0)
    for z in xs:
        total=addc(total,z)
    return total

zero=(0,0)
roots=[(1,0),(0,1),(-1,0),(0,-1)]
def check_derivatives(D):
    n=len(D)
    I=range(n)
    w=sumc(D[i][i] for i in I)
    q=sumc(mulc(D[i][j],D[j][i]) for i in I for j in I)
    r=norm2(w)
    # The more general contraction uses L=Tr(DD*) in place of n.
    L=sum(norm2(z) for row in D for z in row)
    rhs=(2*(L-n*r), 2*(r*L-mulc(conjc(mulc(w,w)),q)[0]))
    def derivatives(b,c):   # b=Tr(DT), c=Tr(DT^2)
        return 2*(norm2(b)-mulc(conjc(w),c)[0]), 4*mulc(conjc(w),b)[1]**2
    axis=[derivatives(D[i][i],D[i][i]) for i in I]
    a=[sum(e[k] for e in axis) for k in (0,1)]
    # The basis calculation counts both off-diagonal directions at weight 1/2.
    full=a[:]
    for i in I:
        for j in range(i):
            c=addc(D[i][i],D[j][j])
            for phase in roots[:2]:
                b=addc(mulc(D[i][j],phase),mulc(D[j][i],conjc(phase)))
                h=derivatives(b,c)
                for k in (0,1):
                    full[k]+=F(h[k],2)
    assert tuple(full)==rhs
    # The sphere's first two projector moments are reproduced by axes
    # of total mass 1/(n+1) and flat fourth-root phases of mass n/(n+1).
    # T=uu* for flat u with squared norm n, so T^2=nT.
    flat=[0,0]
    for u in cartesian(roots,repeat=n):
        b=sumc(mulc(mulc(conjc(u[i]),D[i][j]),u[j]) for i in I for j in I)
        h=derivatives(b,(n*b[0],n*b[1]))
        for k in (0,1):
            flat[k]+=h[k]
    # Multiply the averaged derivatives by n(n+1), cancelling the n^2
    # from the normalization of each unscaled flat projector.
    assert tuple(a[k]+F(flat[k],4**n) for k in (0,1))==rhs

print("Round 3: exact projector moments, n=1..5; seed=none")
for n in range(1,6):
    I=range(n)
    for entry in (
        lambda i,j: (int(i==j),0),
        lambda i,j: (1,1) if i==0 else zero,
        lambda i,j: (0,i-j) if i!=j else zero,
        lambda i,j: ((i+3*j+1)%5-2,(i*i+2*j+2)%7-3),
    ):
        check_derivatives([[entry(i,j) for j in I] for i in I])
    print("n=%d: 4 matrices, %d basis directions, %d axes and %d flat phases"
          %(n,n*n,n,4**n))
    if n>1:
        cross=(F(1,n)-F(1,n*(n+1)))/(n-1)
        assert cross==F(1,n*n-1)
        for s4 in (n,n*n):
            moment=F(2*s4,n*(n+1))+2*(n*n-s4)*cross
            assert moment==2*(n*n-F(s4,n))/(n*n-1)
            assert moment==(2 if s4==n else F(2*n,n+1))
print("both derivative contractions and rank-one/equal-singular-value moments pass")

# Rank-one K has R=n|M_11|^2 and Q=w^2. The k-th moment comes
# from the Beta(1,n-1) density for n>=2, and R=1 for n=1.
for n in (1,2,3,4,5,10,100):
    def moment(k):
        return F(n**k*fact(k)*fact(n-1),fact(n-1+k))
    for k in range(21):
        assert (k+1)*moment(k)-moment(k+1)==F(k,n)*moment(k+1)
print("rank-one Stein identity f(r)=r^k for k=0..20, n=1,2,3,4,5,10,100")

# Polynomial exponential moments and the log remainder in the scale test.
P={0:2,1:-4,2:1}
assert ex(P)==0 and ex(product(P,P))==4
for j in range(1,1001):
    # With x=1/(2j+1), log(1+1/j) = 2*atanh(x).
    # Its first two positive terms give a rational upper bound
    # on the successive comparison, independent of the integral proof.
    x=F(1,2*j+1)
    low=2*(x+x**3/3)
    high=low+2*x**5/(5*(1-x*x))
    assert 0 < F(1,j)-high <= F(1,j)-low
    assert j*(j+1)*(F(1,j)-low)<=F(1,2)+F(1,6*j)
    if j>=2:
        assert F(1,2)+F(1,6*j) <= F(7,12)
for n in (2,3,10,100):
    assert sum(F(1,j*(j+1)) for j in range(n,1001))==F(1,n)-F(1,1001)
assert (2-F(7,12))**2==F(289,144)>2
print("E P(Y)=0, E P(Y)^2=4 for P(y)=y^2-4y+2")
print("compression j=1..1000; telescoping to N=1001 from n=2,3,10,100")
print("(2-7/12)^2=289/144>2, so sqrt(2)+7/12<2")
print("PASS")
