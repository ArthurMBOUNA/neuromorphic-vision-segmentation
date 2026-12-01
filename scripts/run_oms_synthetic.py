from pathlib import Path

import matplotlib
import numpy as np
import torch
from src.neuromotion.oms.oms_helpers import egomotion, initialize_oms

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "synthetic"
RESULTS_DIR = ROOT / "results" / "synthetic"

OMS_PARAMS = {
    "size_krn_center": 8,
    "sigma_center": 1,
    "size_krn_surround": 8,
    "sigma_surround": 4,
    "threshold": 0.80,
    "tau_memOMS": 0.01,
    "sc": 1,
    "ss": 1,
}


def main():
    frames = np.load(DATA_DIR / "frames.npy")
    event_frames = np.load(DATA_DIR / "events.npy")
    _, height, width = event_frames.shape

    device = torch.device("cpu")
    masks = []

    with torch.no_grad():
        # On initialise les neurones LIF une fois pour toute la séquence.
        center, surround = initialize_oms(device, OMS_PARAMS)

        for event_map in event_frames:
            # (1, H, W) avant l'appel, puis (1, 1, H, W)
            # après le unsqueeze effectué par egomotion().
            window = torch.from_numpy(event_map).unsqueeze(0)
            _, active = egomotion(
                window, center, surround, device,
                height, width, OMS_PARAMS["threshold"],
            )
            masks.append(active[0, 0].cpu().numpy())

    masks = np.stack(masks)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_DIR / "oms_masks.npy", masks)

    # Les événements d'indice 5 relient les images d'indice 5 et 6.
    k = 5
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))

    for ax, image, title in zip(
        axes,
        (frames[k + 1], event_frames[k], masks[k]),
        ("Scène après déplacement", "Événements en entrée", "Masque OMS"),
    ):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "oms_comparison.png", dpi=150)
    plt.close(fig)

    print("Dimensions des événements", event_frames.shape)
    print("Dimensions des masques OMS", masks.shape)
    print("Pixels actifs par masque", masks.sum(axis=(1, 2)))
    print("Résultats dans", RESULTS_DIR)


if __name__ == "__main__":
    main()