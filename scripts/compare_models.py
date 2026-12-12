"""Overlay the rotation-study curves of several models (same render, same angles).

  python compare_models.py fig_model_comparison.png Argus-v3=out_argus Reader-v3=out_reader
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    dst = sys.argv[1]
    M = {k: json.load(open(f"{v}/metrics.json")) for k, v in (s.split("=", 1) for s in sys.argv[2:])}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for name, rows in M.items():
        ref = {r["angle"]: r for r in rows}
        rows = sorted([r for r in rows if r["angle"] <= 45], key=lambda r: r["angle"])
        a = [r["angle"] for r in rows]
        l, = ax[0].plot(a, [r["pearson"] for r in rows], "o-", label=name)
        ax[0].axhline(ref[90]["pearson"], c=l.get_color(), ls=":", lw=1)
        ax[1].plot(a, [r["dice"] for r in rows], "o-", c=l.get_color(), label=name)
        ax[1].axhline(ref[90]["dice"], c=l.get_color(), ls=":", lw=1)
        m0 = ref[0]["mean"]
        ax[2].plot(a, [100 * (r["mean"] / m0 - 1) for r in rows], "o-", c=l.get_color(), label=name)
    for i, t in enumerate(["Pearson r vs 0 deg", "Dice (p >= 0.5) vs 0 deg", "mean ink probability, % change vs 0 deg"]):
        ax[i].set_title(t); ax[i].set_xlabel("rotation of the surface (deg)"); ax[i].grid(alpha=.3)
        ax[i].axvline(-22, c="green", ls="--", lw=1); ax[i].axvline(24, c="red", ls="--", lw=1)
    ax[0].legend(title="dotted: exact 90 deg rotation", fontsize=8)
    ax[2].axhline(0, c="k", lw=.8)
    fig.suptitle("In-plane rotation, forward. green: fibres on the pixel axes (-22 deg); red: fibres at 45 deg (+24 deg)")
    fig.tight_layout(); fig.savefig(dst, dpi=100)
    print(dst)


if __name__ == "__main__":
    main()
