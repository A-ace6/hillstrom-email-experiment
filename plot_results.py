"""Show absolute treatment effects and uncertainty on separate outcome scales."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(effects,out):
    fig,axes=plt.subplots(1,2,figsize=(10,3.3),layout="constrained")
    fig.suptitle("Incremental outcomes per 1,000 customers assigned to email",fontweight="bold")
    for ax,metric,label in zip(axes,["conversion","spend"],["Additional buyers","Additional sales (USD)"]):
        selected=effects[(effects.reference=="No E-Mail") & (effects.outcome==metric)]
        for y,(_,r) in zip([1,0],selected.iterrows()):
            mark,color=("o","#125F70") if y==1 else ("s","#A95219")
            ax.errorbar(r.per_1000,y,xerr=[[r.per_1000-r.low],[r.high-r.per_1000]],
                        fmt=mark,color=color,markersize=8,capsize=5,lw=2)
        ax.axvline(0,ls="--",color="#555",lw=1)
        ax.set(yticks=[0,1],yticklabels=["Women's email","Men's email"],ylim=(-.65,1.65),xlabel=label)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",alpha=.15)
        ax.set_title("Simultaneous 95% intervals" if metric=="conversion" else "Pointwise 95% bootstrap intervals",fontsize=10)
    fig.savefig(out/"campaign_effects.png",dpi=150)
    plt.close(fig)
