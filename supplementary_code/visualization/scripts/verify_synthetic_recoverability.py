"""Independent exact-rational checks of the existing synthetic constructions.

Does not import the figure generator. Fraction Gauss--Jordan elimination and
explicit projectors replace its SVD/pseudoinverse/Helmert computations.
Only CPU arithmetic and existing synthetic exports are used; no model code.
"""
from pathlib import Path
from fractions import Fraction as F
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'

def zero(n,m):return [[F(0) for _ in range(m)] for _ in range(n)]
def eye(n):return [[F(i==j) for j in range(n)] for i in range(n)]
def tr(a):return [list(row) for row in zip(*a)]
def mul(a,b):return [[sum((x*y for x,y in zip(row,col)),F(0)) for col in zip(*b)] for row in a]
def sub(a,b):return [[x-y for x,y in zip(u,v)] for u,v in zip(a,b)]
def scale(a,c):return [[c*x for x in row] for row in a]
def norm2(a):return sum((x*x for row in a for x in row),F(0))
def diag(values):return [[x if i==j else F(0) for j in range(len(values))] for i,x in enumerate(values)]
def inv(a):
    n=len(a);b=[row[:]+erow for row,erow in zip(a,eye(n))]
    for j in range(n):
        p=next(i for i in range(j,n) if b[i][j]);b[j],b[p]=b[p],b[j]
        c=b[j][j];b[j]=[x/c for x in b[j]]
        for i in range(n):
            if i!=j:
                c=b[i][j];b[i]=[x-c*y for x,y in zip(b[i],b[j])]
    assert [row[:n] for row in b]==eye(n)
    return [row[n:] for row in b]
def rank(a):
    b=[row[:] for row in a];i=0
    for j in range(len(b[0])):
        p=next((k for k in range(i,len(b)) if b[k][j]),None)
        if p is None:continue
        b[i],b[p]=b[p],b[i];c=b[i][j];b[i]=[x/c for x in b[i]]
        for k in range(i+1,len(b)):
            c=b[k][j];b[k]=[x-c*y for x,y in zip(b[k],b[i])]
        i+=1
        if i==len(b):break
    return i
def rot(n,i,j,c,s):
    g=eye(n);g[i][i]=g[j][j]=c;g[i][j]=-s;g[j][i]=s;return g
def floats(a):return np.array([[float(x) for x in row] for row in a])

def exact_joint(m,saved):
    n=2*m;y=eye(n)
    basis=[row[:2] for row in eye(n)]
    pc=[[F(i==j)-F((i%2)==(j%2),m) for j in range(n)] for i in range(n)]
    # I_m - 11^T/m, tensored with I_2; Pc is an orthogonal projector.
    assert mul(pc,pc)==pc and tr(pc)==pc
    a0=zero(n,m)
    for i in range(m):a0[2*i+i%2][i]=F(1)
    gram=mul(mul(tr(a0),pc),a0);g_inv=inv(gram)
    z=mul(mul(mul(a0,g_inv),tr(a0)),pc)
    f=zero(2,n)
    for i in range(m):
        block=sub(y[2*i:2*i+2],z[2*i:2*i+2])
        for j in range(2):
            for k in range(n):f[j][k]+=block[j][k]/m
    residual=[];block_ranks=[]
    for i in range(m):
        residual.extend(sub(sub(y[2*i:2*i+2],f),z[2*i:2*i+2]))
        block_ranks.append(rank(z[2*i:2*i+2]))
    loss=norm2(residual);assert loss==m-2 and max(block_ranks)<=1
    # The complementary target has d unit singular values, independently
    # certified by Pc^2=Pc and rank(Pc)=d, without computing an SVD.
    d=rank(pc);assert d==2*(m-1);bound=d-m;assert loss==bound
    assert np.allclose(saved[f'a_m{m}_Z'],floats(z),atol=1e-10,rtol=0)
    assert np.allclose(saved[f'a_m{m}_bank_code'],floats(f),atol=1e-10,rtol=0)
    pairs=[]
    for i in range(m):
        for j in range(i+1,m):
            yi,yj=y[2*i:2*i+2],y[2*j:2*j+2]
            c=sub(yi,yj);zi=[c[0][:],[F(0)]*n];zj=[[F(0)]*n,[-x for x in c[1]]]
            fp=sub(yi,zi);error=norm2(sub(sub(yi,fp),zi))+norm2(sub(sub(yj,fp),zj))
            assert error==0 and rank(zi)<=1 and rank(zj)<=1
            # Check full ambient feasibility, rather than just a zero pair bound.
            bank=mul(basis,fp);ai=mul(basis,zi);aj=mul(basis,zj)
            assert norm2(sub(sub(mul(basis,yi),bank),ai))==0
            assert norm2(sub(sub(mul(basis,yj),bank),aj))==0
            assert rank(ai)<=1 and rank(aj)<=1
            assert np.array_equal(saved[f'a_m{m}_pair_{i}_{j}_bank_code'],floats(fp))
            pairs.append(dict(layers=[i,j],exact_feasible_error=str(error),exact_ranks=[rank(zi),rank(zj)]))
    return dict(m=m,r=2,rho=1,exact_joint_bound=bound,exact_attained_optimum=str(loss),
                exact_block_ranks=block_ranks,independently_checked_pairs=pairs,
                interpretation='Independent pair-specific fits, versus one common-bank group fit; free-output relaxation only.')

def exact_conditional(saved):
    u=mul(rot(3,0,1,F(3,5),F(4,5)),rot(3,1,2,F(5,13),F(12,13)))
    v=mul(mul(rot(6,0,4,F(3,5),F(4,5)),rot(6,1,5,F(5,13),F(12,13))),rot(6,2,3,F(3,5),F(4,5)))
    b=[row[:3] for row in rot(4,0,3,F(3,5),F(4,5))]
    w=mul(diag([F(1),F(1,2),F(1,3)]),tr(b));wd=mul(b,diag([F(1),F(2),F(3)]))
    selector=[row[:6] for row in eye(6)[:4]]
    x=mul(mul(diag([F(1),F(2),F(3),F(4)]),selector),tr(v))
    xd=mul(mul(v,tr(selector)),diag([F(1),F(1,2),F(1,3),F(1,4)]))
    p=mul(xd,x);assert p==tr(p) and mul(p,p)==p
    assert mul(w,wd)==eye(3) and mul(x,xd)==eye(4)
    core=zero(3,6)
    for i,value in enumerate([4,2,1]):core[i][i]=F(value)
    core[2][4],core[1][5]=F(2),F(1)
    y=mul(mul(u,core),tr(v));yp=mul(y,p)
    access=norm2(mul(y,sub(eye(6),p)));assert access==5
    assert mul(yp,tr(yp))==mul(mul(u,diag([F(16),F(4),F(1)])),tr(u))
    assert mul(tr(u),u)==eye(3) # independently establishes singular values 4,2,1
    rows=[]
    for rho in range(5):
        trunc=zero(3,6)
        for i,value in enumerate([4,2,1][:rho]):trunc[i][i]=F(value)
        z=mul(mul(u,trunc),tr(v));a=mul(mul(wd,z),xd)
        assert mul(mul(w,a),x)==z and rank(a)<=rho
        loss=norm2(sub(y,z));tail=sum(F(t*t) for t in [4,2,1][rho:])
        assert loss==access+tail
        assert np.allclose(saved[f'c_A_rho{rho}'],floats(a),atol=1e-10,rtol=0)
        rows.append(dict(rho=rho,exact_accessibility=str(access),exact_tail=str(tail),
                         exact_formula=str(access+tail),exact_attained=str(loss),exact_adapter_rank=rank(a)))
    assert [row['exact_attained'] for row in rows]==['26','10','6','5','5']
    for name,array in [('X',x),('B',b),('W',w),('Y',y),('P',p)]:
        assert np.allclose(saved['c_'+name],floats(array),atol=1e-10,rtol=0)
    return rows

def main():
    saved=np.load(DATA/'synthetic_recoverability_matrices.npz',allow_pickle=False)
    record=json.loads((DATA/'synthetic_recoverability.json').read_text(encoding='utf8'))
    joint=[exact_joint(m,saved) for m in [3,8]]
    for row,exact in zip(record['panel_a'],joint):
        assert abs(row['bound']-exact['exact_joint_bound'])<1e-10
        assert abs(row['attained']-float(exact['exact_attained_optimum']))<1e-10
        assert len(row['pairs'])==len(exact['independently_checked_pairs'])
    conditional=exact_conditional(saved)
    for row in record['panel_b']:
        expected=max(0,256*(row['m']-1)-row['m']*row['rho'])
        assert row['deficit']==expected
    highlights=[dict(m=m,r=256,rho=128,potential_deficit=256*(m-1)-128*m,
                     first_integer_rank_with_zero_dimensional_deficit=(256*(m-1)+m-1)//m)
                for m in [3,8]]
    assert [x['potential_deficit'] for x in highlights]==[128,768]
    for row,exact in zip(record['panel_c']['rows'],conditional):
        assert abs(row['attained']-float(exact['exact_attained']))<1e-10
        assert abs(row['spectral_tail']-float(exact['exact_tail']))<1e-10
    result=dict(origin='Exact-rational independent verification; synthetic matrices only.',
                arithmetic='fractions.Fraction; Gauss-Jordan and explicit projectors; generator not imported',
                panel_a=joint,panel_b_highlights=highlights,panel_c=conditional,
                all_checks_passed=True,no_model_libraries_or_experiments=True)
    (DATA/'synthetic_recoverability_exact_checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Exact rational checks passed: all 31 pair fits; joint optima 1 and 6; potential deficits 128 and 768; conditional optima 26,10,6,5,5.')

if __name__=='__main__':main()
