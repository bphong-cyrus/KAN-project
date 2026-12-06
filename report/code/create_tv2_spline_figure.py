"""Minh họa B-spline TV2; số liệu minh họa, không phải model được học."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
OUT = Path(__file__).resolve().parents[1] / 'figures' / 'tv2'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':13,
                     'pdf.fonttype':42, 'axes.spines.top':False,
                     'axes.spines.right':False})
blue, teal = '#2255A4', '#087F8C'
G,k=5,3
step=2/G
knots=-1+np.arange(-k,G+k+1)*step
coef=np.array([.4,-.5,1.2,.2,-.6,.8,.1,.5])
assert len(knots)==G+1+2*k
assert len(coef)==len(knots)-k-1==G+k
x=np.linspace(-1,1,1001)
basis=np.stack([BSpline(knots,np.eye(G+k)[r],k,extrapolate=False)(x)
                for r in range(G+k)])
assert np.allclose(basis.sum(axis=0),1)
spline=coef@basis
index,delta=3,.9
changed=spline+delta*basis[index]
assert np.isfinite(spline).all()
assert np.allclose(spline, BSpline(knots,coef,k,extrapolate=False)(x), atol=1e-14, rtol=0)
updated_coef=coef.copy(); updated_coef[index]+=delta
assert np.allclose(changed, BSpline(knots,updated_coef,k,extrapolate=False)(x), atol=1e-14, rtol=0)
assert np.isclose(np.exp(np.sin(np.pi/2)+1),np.exp(2))
fig=plt.figure(figsize=(9,6.2),layout='constrained')
layout=fig.add_gridspec(2,2)
axes=[fig.add_subplot(layout[0,:]),fig.add_subplot(layout[1,0]),fig.add_subplot(layout[1,1])]
for r,curve in enumerate(basis):
    axes[0].plot(x,curve,lw=1.5,label=f'$B_{{{r},3}}$')
axes[0].set_title('(a) Các cơ sở B-spline',fontweight='bold',fontsize=15)
axes[0].set_ylabel('Giá trị cơ sở', fontsize=15)
axes[0].legend(ncol=4,fontsize=12,loc='upper center',frameon=False)
axes[0].set_ylim(-.03,1.02)
axes[1].plot(x,spline,color=blue,lw=2.3,label=r'$s(x)=\sum_r c_r B_{r,3}(x)$')
axes[1].set_title('(b) Tổng có trọng số',fontweight='bold',fontsize=15)
axes[1].set_ylabel('Giá trị spline', fontsize=15)
axes[1].legend(fontsize=12,loc='upper right',frameon=True,facecolor='white',framealpha=.9)
axes[2].plot(x,spline,color=blue,lw=2,label='Spline ban đầu')
axes[2].plot(x,changed,color=teal,lw=2,linestyle='--',label=r'Tăng $c_3$ thêm $0.9$')
axes[2].fill_between(x,spline,changed,color=teal,alpha=.18)
axes[2].set_title('(c) Thay đổi một hệ số',fontweight='bold',fontsize=15)
axes[2].set_ylabel('Giá trị spline', fontsize=15)
axes[2].legend(fontsize=12,loc='upper right',frameon=True,facecolor='white',framealpha=.9)
for ax in axes:
    for knot in np.linspace(-1,1,G+1):
        ax.axvline(knot,color='#CDD5DF',lw=.7,zorder=0)
    ax.set_xlabel('$x$', fontsize=15); ax.tick_params(labelsize=13); ax.set_xticks([-1,-.5,0,.5,1]); ax.set_xlim(-1,1); ax.grid(axis='y',alpha=.15)
for ext in ['pdf','png']:
    fig.savefig(OUT/f'spline_basis.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
