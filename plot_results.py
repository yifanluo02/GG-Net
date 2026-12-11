"""Generate comparisons from matching cell and drainage arrays."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


def plot_comparisons(event_path, prediction_path, output_dir):
    out = Path(output_dir)
    with np.load(event_path) as event, np.load(prediction_path) as prediction:
        required = {"vertices", "triangles", "target_2d", "target_1d", "mesh_xy", "manhole_to_mesh"}
        if not required.issubset(event.files) or not {"depth_1d", "depth_2d"}.issubset(prediction.files):
            return []
    with np.load(event_path) as data:
        xy=data['mesh_xy'].copy()
        mapping=data['manhole_to_mesh'].copy()
        surface_ref=data['target_2d'].copy()
        drainage_ref=data['target_1d'].copy()
    with np.load(prediction_path) as data:
        surface_pred=data['depth_2d'].copy()
        drainage_pred=data['depth_1d'].copy()
    assert surface_ref.shape == surface_pred.shape
    assert drainage_ref.shape == drainage_pred.shape
    with np.load(event_path) as geometry:
        vertices=geometry['vertices'].copy()
        triangles=geometry['triangles'].copy()
    np.testing.assert_allclose(xy,vertices[triangles].mean(axis=1))
    tri=mtri.Triangulation(vertices[:,0],vertices[:,1],triangles)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'svg.fonttype':'none'})
    steps=[0, max(0, len(surface_ref)//2-1), len(surface_ref)-1]
    norm=Normalize(0, 1)
    fig,axes=plt.subplots(2,3,figsize=(13,9),layout='constrained',sharex=True,sharey=True)
    for row,(label,values) in enumerate([('Prediction',surface_pred),('Reference',surface_ref)]):
        for col,step in enumerate(steps):
            ax=axes[row,col]
            colors=values[step]
            artist=ax.tripcolor(tri,facecolors=colors,cmap='viridis',norm=norm,edgecolors='#334155',linewidth=.35)
            ax.set(xlim=(0,1000),ylim=(0,1000),aspect='equal',xticks=[0,500,1000],yticks=[0,500,1000])
            for cell in np.unique(mapping[mapping >= 0]):
                node_ids = np.flatnonzero(mapping == cell)
                px, py = xy[cell]
                ax.scatter([px], [py], marker='o', s=44, facecolors='white', edgecolors='#D55E00', linewidths=1.5, zorder=5)
                node_label = '/'.join(str(int(i)) for i in node_ids)
                ax.annotate(node_label, (px, py), xytext=(-7 if px > 900 else 5, -13 if py > 900 else 5),
                            ha='right' if px > 900 else 'left', textcoords='offset points', fontsize=9,
                            color='#9A3412', zorder=6, bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=.5))
            if row==0:ax.set_title(f'Step {step+1}',fontsize=16)
            if col==0:ax.set_ylabel(f'{label}\nSynthetic y (meters)',fontsize=14)
            if row==1:ax.set_xlabel('Synthetic x (meters)')
    colorbar = fig.colorbar(artist, ax=axes.ravel().tolist(), shrink=.8, label='Value (synthetic data units)', ticks=np.linspace(0, 1, 6))
    manhole_marker = Line2D([], [], linestyle='none', marker='o', markersize=7,
                            markerfacecolor='white', markeredgecolor='#D55E00', markeredgewidth=1.5)
    colorbar.ax.legend([manhole_marker], ['Manhole'], loc='upper center',
                       bbox_to_anchor=(.5, -.045), frameon=False, fontsize=11,
                       handlelength=1, handletextpad=.4)
    fig.suptitle('Surface: prediction and reference',fontsize=20,fontweight='bold')
    fig.savefig(out/'surface_comparison.png',dpi=200, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax, reference, prediction, title, color in zip(
            axes, [drainage_ref, surface_ref], [drainage_pred, surface_pred],
            ["1D drainage", "2D surface"], ["#0072B2", "#D55E00"]):
        x = reference.ravel()
        y = prediction.ravel()
        mae = float(np.mean(np.abs(y - x)))
        rmse = float(np.sqrt(np.mean((y - x) ** 2)))
        lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
        pad = max(.06 * (hi - lo), .01)
        if title == "2D surface":
            from scipy.stats import gaussian_kde
            positions = np.vstack([x, y])
            point_density = gaussian_kde(positions)(positions)
            point_density = point_density / point_density.max()
            order = np.argsort(point_density)
            density = ax.scatter(x[order], y[order], c=point_density[order],
                                 s=16, cmap="viridis", vmin=0, vmax=1,
                                 marker="o", edgecolors="none")
            fig.colorbar(density, ax=ax, shrink=.8, label="Relative density", ticks=np.linspace(0, 1, 6))
        else:
            ax.scatter(x, y, s=20, color=color, alpha=.5, edgecolors="none", label=f"{len(x)} pairs")
        ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], color="#444444", linestyle="--", linewidth=1.3)
        ax.set(xlabel="Reference (synthetic data units)", ylabel="Prediction (synthetic data units)",
               xlim=(0, 1), ylim=(0, 1), aspect="equal",
               xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
        ax.set_title(title, fontsize=17, fontweight="bold", pad=14)
        ax.text(.04, .96, f"MAE = {mae:.4f}\nRMSE = {rmse:.4f}", transform=ax.transAxes, va="top", fontsize=12)
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
        if title == "1D drainage":
            ax.legend(loc="lower right", fontsize=10)
    fig.savefig(out / "scatter_comparison.png", dpi=200, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)
    return ["surface_comparison.png", "scatter_comparison.png"]
