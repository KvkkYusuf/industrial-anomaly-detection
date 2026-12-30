"""Gerçek deney verilerinden grafikler üretir."""
from settings import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"MSE":"#2463a6", "MAE":"#188577", "Huber":"#b75c24"}

def draw_plots(history, results, val_scores, test_scores, labels, matrices):
    folder = ROOT / "graphs"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                         "figure.facecolor":"white", "axes.grid":True, "grid.alpha":0.22})
    def save(fig, filename):
        fig.savefig(folder / filename, dpi=160, bbox_inches="tight")
        plt.close(fig)
    for key, title, file in [("loss","Eğitim kaybı","training_loss.png"),
                              ("val_loss","Doğrulama kaybı","validation_loss.png")]:
        fig, axes = plt.subplots(1,3,figsize=(12,3.8))
        for ax, (name, part) in zip(axes, history.groupby("model", sort=False)):
            ax.plot(part.epoch, part[key], color=COLORS[name], linewidth=2)
            ax.set(title=name, xlabel="Epoch", ylabel="Kendi kayıp fonksiyonu")
            ax.set_xticks([1,5,10,15,20])
        fig.suptitle(title + " — kayıp ölçekleri farklıdır")
        fig.tight_layout()
        save(fig,file)
    for name, matrix in matrices.items():
        fig, ax = plt.subplots(figsize=(4.6,4.1))
        ax.grid(False)
        img=ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(300,int(matrix.max())))
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["Normal","Anomali"],
               yticklabels=["Normal","Anomali"], xlabel="Tahmin", ylabel="Gerçek",
               title=f"{name} | Confusion Matrix (n=450)")
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(matrix[i,j]), ha="center", va="center",
                        color="white" if matrix[i,j]>150 else "#102331", fontsize=16, weight="bold")
        fig.colorbar(img,ax=ax,shrink=.8)
        save(fig, f"confusion_{name.lower()}.png")
    fig, axes = plt.subplots(1,3,figsize=(13.2,4.1))
    for ax, (_, row) in zip(axes, results.iterrows()):
        name = row["model"]
        # Log-scale x axis keeps the small normal-error region legible.
        all_scores=np.concatenate([val_scores[name],test_scores[name]])
        lo=max(1e-8, float(all_scores.min())*.8)
        hi=max(lo*10,float(all_scores.max())*1.1)
        bins=np.geomspace(lo,hi,32)
        ax.hist(val_scores[name], bins=bins, alpha=.45, color="#568ab9", label="Doğrulama normal")
        ax.hist(test_scores[name][labels==0], bins=bins, alpha=.5, color="#1b8877", label="Test normal")
        ax.hist(test_scores[name][labels==1], bins=bins, alpha=.55, color="#d6653a", label="Test anomali")
        ax.axvline(row["threshold"], color="#222222", linestyle="--", label=f"Eşik={row['threshold']:.3f}")
        ax.set(xscale="log", title=name, xlabel="Ortak MSE skoru (log)", ylabel="Kayıt sayısı")
        ax.legend(fontsize=8)
    fig.suptitle("Yeniden oluşturma hata dağılımları ve doğrulama eşikleri")
    fig.tight_layout()
    save(fig,"anomaly_thresholds.png")
    fig, ax = plt.subplots(figsize=(8,4.5))
    metrics=["accuracy","precision","recall","f1"]
    x=np.arange(len(metrics))
    for i, (_, row) in enumerate(results.iterrows()):
        vals=[row[m] for m in metrics]
        bars=ax.bar(x+(i-1)*.24,vals,width=.23,color=COLORS[row["model"]],label=row["model"])
        ax.bar_label(bars,fmt="%.2f",padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=["Accuracy","Precision","Recall","F1"],ylim=(0,1.14),
           ylabel="Skor",title="Test kümesi — anomali tespit performansı")
    ax.legend(ncol=3,loc="upper center")
    fig.tight_layout()
    save(fig,"model_comparison.png")
