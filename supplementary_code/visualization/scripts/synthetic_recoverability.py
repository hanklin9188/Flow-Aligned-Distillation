"""One deterministic synthetic illustration of existing recoverability results.

CPU NumPy linear algebra only: no model library, dataset, checkpoint, training,
inference, calibration, or benchmark is imported, read, or executed.
Run from any directory; outputs are relative to this manuscript source tree.
"""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
BLUE = "#0077BB"
TEAL = "#44AABB"
GRAY = "#7A808A"
INK = "#202A35"
GRID = "#E1E7ED"
TOL = 1e-10


def givens(n, i, j, c, s):
    g = np.eye(n)
    g[i, i] = g[j, j] = c
    g[i, j], g[j, i] = -s, s
    return g


def helmert(m):
    h = np.zeros((m, m - 1))
    for j in range(m - 1):
        denom = np.sqrt((j + 1) * (j + 2))
        h[:j + 1, j] = 1 / denom
        h[j + 1, j] = -(j + 1) / denom
    return h


def sharp_family(m, matrices):
    # Appendix J.3, at r=2, rho=1, unit precision, X=I, s_i=1.
    r, rho, n = 2, 1, 2 * m
    y = np.eye(n)
    x = np.eye(n)
    b = np.eye(n, r)
    o = np.kron(helmert(m), np.eye(r))
    shared_map = np.kron(np.ones((m, 1)), np.eye(r))
    q = o.T @ y
    a0 = np.zeros((n, m))
    for i in range(m):
        a0[2 * i + i % 2, i] = 1
    k = o.T @ a0
    z = a0 @ np.linalg.pinv(k) @ q
    f = (shared_map.T @ (y - z)) / m
    e = y - shared_map @ f - z
    sing = np.linalg.svd(q, compute_uv=False)
    bound = float(np.sum(sing[m * rho:] ** 2))
    attained = float(np.sum(e ** 2))
    block_ranks = [int(np.linalg.matrix_rank(z[2*i:2*i+2])) for i in range(m)]
    assert np.linalg.matrix_rank(k) == m and max(block_ranks) <= rho
    assert abs(bound - (m - 2)) < TOL and abs(attained - bound) < TOL
    pairs = []
    p = np.diag([1., 0.])
    for i in range(m):
        for j in range(i + 1, m):
            yi, yj = y[2*i:2*i+2], y[2*j:2*j+2]
            contrast = yi - yj
            zi, zj = p @ contrast, -(np.eye(2) - p) @ contrast
            fp = yi - zi
            error = float(np.sum((yi - fp - zi)**2) + np.sum((yj - fp - zj)**2))
            assert error < TOL
            assert np.linalg.matrix_rank(zi) <= rho and np.linalg.matrix_rank(zj) <= rho
            # Verify feasibility after lifting from codes to the full matrices.
            ai, aj, bank = b @ zi, b @ zj, b @ fp
            assert np.allclose(b @ yi, bank + ai @ x, atol=TOL)
            assert np.allclose(b @ yj, bank + aj @ x, atol=TOL)
            pairs.append(dict(layers=[i, j],feasible_error=error,adapter_ranks=[1, 1]))
            matrices[f"a_m{m}_pair_{i}_{j}_bank_code"] = fp
    for name, value in dict(X=x,B=b,Y=y,O=o,A0=a0,K=k,Z=z,bank_code=f,error=e).items():
        matrices[f"a_m{m}_{name}"] = value
    return dict(m=m,r=r,rho=rho,N=n,D=n,unit_precision=True,scalars=[1]*m,
                d=2*(m-1),q=m,bound=bound,attained=attained,
                exact_expected_optimum=m-2,block_adapter_ranks=block_ranks,pairs=pairs,
                pair_bank_scope="Each pair uses its own free-output bank; not one globally shared fit.",
                optimum_scope="Attainment of the existing Appendix J.3 bound in its free-output relaxation; not an FFN-checkpoint optimum.")


def conditional_example(matrices):
    # Rational rotations keep the example exact-checkable without using SVD
    # in the independent Fraction-based verifier.
    u = givens(3, 0, 1, 3/5, 4/5) @ givens(3, 1, 2, 5/13, 12/13)
    v = (givens(6, 0, 4, 3/5, 4/5) @ givens(6, 1, 5, 5/13, 12/13)
         @ givens(6, 2, 3, 3/5, 4/5))
    b = givens(4, 0, 3, 3/5, 4/5)[:, :3]
    sigma = np.diag([1., 4., 9.])
    w = np.diag([1., .5, 1/3]) @ b.T
    x = np.diag([1., 2., 3., 4.]) @ np.eye(4, 6) @ v.T
    core = np.zeros((3, 6))
    core[:3, :3] = np.diag([4., 2., 1.])
    core[2, 4], core[1, 5] = 2., 1.
    y = u @ core @ v.T
    t = np.linalg.pinv(w) @ y
    fg = np.zeros_like(t)
    p = np.linalg.pinv(x) @ x
    yp = y @ p
    inaccessible = float(np.sum((y @ (np.eye(6)-p))**2))
    left, s, right = np.linalg.svd(yp, full_matrices=False)
    assert np.allclose(s, [4, 2, 1], atol=TOL)
    assert abs(inaccessible-5) < TOL and np.allclose(w @ (t-fg), y, atol=TOL)
    rows = []
    for rho in range(5):
        z = (left[:, :rho] * s[:rho]) @ right[:rho]
        a = np.linalg.pinv(w) @ z @ np.linalg.pinv(x)
        achieved = float(np.sum((y - w @ a @ x)**2))
        tail = float(np.sum(s[rho:]**2))
        assert abs(achieved - inaccessible-tail) < TOL
        rank_a = int(np.linalg.matrix_rank(a, tol=TOL))
        assert rank_a <= rho
        rows.append(dict(rho=rho,accessibility=inaccessible,spectral_tail=tail,
                         formula=inaccessible+tail,attained=achieved,adapter_rank=rank_a))
        matrices[f"c_A_rho{rho}"] = a
    for name,value in dict(X=x,B=b,Sigma=sigma,W=w,Y=y,T=t,Fg=fg,P=p,U=u,V=v,core=core).items():
        matrices["c_"+name] = value
    return dict(D=4,r=3,N=6,input_rank=4,accessible_singular_values=s.tolist(),
                exact_accessibility=5,exact_spectral_tails=[21,5,1,0,0],
                exact_optima=[26,10,6,5,5],rows=rows,
                scope="Fixed synthetic inputs and zero bank output; nonidentity SPD teacher-coordinate scales; unnormalized squared distortion.")


def render(record):
    plt.rcParams.update({"text.usetex":True,"font.family":"serif","font.serif":["Times"],
        "font.size":8.5,"axes.labelsize":8.5,"xtick.labelsize":8,"ytick.labelsize":8,
        "axes.linewidth":.65,"axes.edgecolor":"#737E89","axes.labelcolor":INK,
        "text.color":INK,"xtick.color":INK,"ytick.color":INK,
        "axes.spines.top":False,"axes.spines.right":False})
    fig = plt.figure(figsize=(6.55, 2.65))
    axes = [fig.add_axes(box) for box in [[.075,.25,.225,.56],[.405,.25,.235,.56],[.745,.25,.235,.56]]]
    titles=["Pairwise versus joint","Potential dimensional deficit","Fixed-input error decomposition"]
    for j,(ax,title) in enumerate(zip(axes,titles)):
        fig.text([.035,.37,.705][j],.98,r"\textbf{("+chr(97+j)+")} "+title,va="top",fontsize=9.0)
        ax.grid(axis="x" if j==0 else "y",color=GRID,lw=.65,zorder=0)
        ax.set_axisbelow(True)
    ax=axes[0]
    for y,row in zip([1,0],record['panel_a']):
        value=row['exact_expected_optimum']
        ax.plot([0,value],[y,y],color=GRID,lw=1.1,zorder=1)
        ax.plot(0,y,marker='o',mfc='white',mec=GRAY,ms=5,mew=1,zorder=3)
        ax.plot(value,y,marker='D',color=BLUE,ms=4.7,zorder=3)
        ax.annotate(str(value),(value,y),xytext=(5,5),textcoords='offset points',color=BLUE,fontsize=8.5)
    ax.set_xlim(-.35,7);ax.set_xticks([0,2,4,6]);ax.set_ylim(-.65,1.55)
    ax.set_yticks([1,0],[r'$m=3$'+'\n3 pairs',r'$m=8$'+'\n28 pairs']);ax.tick_params(axis='y',length=0)
    ax.set_xlabel('Squared code error',labelpad=3)
    ax.legend(handles=[Line2D([],[],marker='o',mfc='white',mec=GRAY,color='none',ms=4.5,label='Pair fits: exact 0'),
                       Line2D([],[],marker='D',color=BLUE,lw=0,ms=4,label='Joint fit = bound')],
              loc='upper left',bbox_to_anchor=(-.08,1.22),fontsize=7.5,frameon=False,handletextpad=.25,borderaxespad=0)
    fig.text(.075,.065,r'$r=2,\ \rho=1$; pair-specific banks',fontsize=8)
    ax=axes[1];rhos=np.arange(257)
    for m,color,style in [(2,GRAY,':'),(3,TEAL,'-'),(8,BLUE,'-')]:
        deficit=np.maximum(0,(m-1)*256-m*rhos)
        ax.plot(rhos,deficit,color=color,lw=1.25 if m!=2 else .95,ls=style)
        if m in [3,8]:
            value=(m-1)*256-m*128
            ax.plot(128,value,'o',color=color,ms=4)
            ax.annotate(str(value),(128,value),xytext=(5,6),textcoords='offset points',color=color,fontsize=8.5)
    ax.axvline(128,color=GRAY,lw=.65,ls=(0,(2,3)),zorder=0)
    ax.text(12,1550,r'$m=8$',color=BLUE,fontsize=8.5)
    ax.text(10,555,r'$m=3$',color=TEAL,fontsize=8.5)
    ax.text(49,180,r'$m=2$',color=GRAY,fontsize=8)
    ax.set_xlim(0,256);ax.set_xticks([0,128,256]);ax.set_ylim(-45,1850);ax.set_yticks([0,768,1536])
    ax.set_xlabel(r'Adapter rank $\rho$; $r=256$',labelpad=3)
    fig.text(.39,.065,'Zero deficit does not certify recovery',fontsize=7.8)
    ax=axes[2];x=np.arange(5);base=np.full(5,5);tail=np.array([21,5,1,0,0])
    ax.bar(x,base,color='#CBD3DB',width=.58,zorder=2)
    ax.bar(x,tail,bottom=base,color=BLUE,width=.58,zorder=2)
    ax.plot(x,base+tail,ls='none',marker='D',color=INK,ms=3.4,zorder=3)
    for xx,yy in zip(x,base+tail):ax.text(xx,yy+.9,str(yy),ha='center',va='bottom',fontsize=8)
    ax.axhline(5,color=GRAY,lw=.7,ls=(0,(3,2)),zorder=1)
    ax.set_ylim(0,29);ax.set_yticks([0,5,15,25]);ax.set_xticks(x)
    ax.set_ylabel(r'$D_\rho^\star$',labelpad=1)
    ax.set_xlabel(r'Adapter rank $\rho$',labelpad=3)
    ax.legend(handles=[Patch(facecolor=BLUE,label='Spectral tail'),Patch(facecolor='#CBD3DB',label='Accessibility')],
              loc='upper right',bbox_to_anchor=(1.02,1.22),fontsize=7.5,frameon=False,handlelength=.9,handletextpad=.4,borderaxespad=0)
    fig.text(.745,.065,'Diamonds: attained fit; fixed floor 5',fontsize=7.8)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();overflow=[]
    for artist in fig.findobj(match=matplotlib.text.Text):
        if not artist.get_visible() or not artist.get_text():continue
        box=artist.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1:
            overflow.append(artist.get_text())
    assert not overflow,overflow
    fig.savefig(FIG/'synthetic_recoverability.pdf',metadata={'Title':'Synthetic recoverability illustration','Author':''})
    fig.savefig(FIG/'synthetic_recoverability.png',dpi=200)
    fig.savefig(FIG/'synthetic_recoverability-print.png',dpi=96)
    plt.close(fig)


def main():
    matrices={}
    a=[sharp_family(m,matrices) for m in [3,8]]
    b=[dict(m=m,r=256,rho=rho,deficit=max(0,(m-1)*256-m*rho)) for m in range(2,9) for rho in range(257)]
    c=conditional_example(matrices)
    record=dict(origin='Deterministic synthetic matrices only; not empirical LLM data.',
                existing_results='Appendix J.3, Theorem 4.1 and Theorem 4.2; no new theorem.',
                CPU_only=True,tolerance=TOL,panel_a=a,panel_b=b,panel_c=c,
                measured_checkpoint_bound_claim=False,historical_experiment_data_used=False)
    DATA.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    np.savez_compressed(DATA/'synthetic_recoverability_matrices.npz',**matrices)
    (DATA/'synthetic_recoverability.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    render(record)
    print('Synthetic illustration: exact pair fits; attained joint optima 1 and 6; potential dimensional deficits 128 and 768; conditional optima 26,10,6,5,5.')


if __name__=='__main__':
    main()
