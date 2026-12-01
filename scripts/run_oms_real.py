from pathlib import Path

import dv_processing as dv
import matplotlib
import numpy as np
import torch

from run_oms_synthetic import OMS_PARAMS
from src.neuromotion.oms.oms_helpers import egomotion, initialize_oms

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RECORDING = ROOT / "data/raw/traversee_chambre.aedat4"
OUTPUT = ROOT / "results/real"
WINDOW_US = 10_000


def main():
    reader = dv.io.MonoCameraRecording(str(RECORDING))
    if not reader.isEventStreamAvailable():
        raise RuntimeError("Le fichier ne contient pas de flux d’événements.")

    width, height = reader.getEventResolution()
    batches = []

    while reader.isRunning():
        batch = reader.getNextEventBatch()
        if batch is not None and len(batch):
            batches.append(batch.numpy())

    if not batches:
        raise RuntimeError("Le flux d’événements est vide.")

    events = np.concatenate(batches)
    timestamps = events["timestamp"]
    window_ids = (timestamps - timestamps.min()) // WINDOW_US
    n_windows = int(window_ids.max()) + 1

    # Un pixel vaut 1 s’il a reçu au moins un événement dans la fenêtre.
    event_maps = np.zeros((n_windows, height, width), dtype=np.uint8)
    event_maps[window_ids, events["y"], events["x"]] = 1

    device = torch.device("cpu")
    masks = []

    with torch.no_grad():
        center, surround = initialize_oms(device, OMS_PARAMS)
        for event_map in event_maps:
            window = torch.from_numpy(event_map).unsqueeze(0)
            _, active = egomotion(
                window, center, surround, device,
                height, width, OMS_PARAMS["threshold"],
            )
            masks.append(active[0, 0].cpu().numpy())

    masks = np.stack(masks)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT / "traversee_oms_masks.npy", masks)

    # Aperçu rapide de la fenêtre qui contient le plus de pixels actifs en entrée.
    k = int(event_maps.sum(axis=(1, 2)).argmax())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(event_maps[k], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Événements de la caméra")
    axes[1].imshow(masks[k], cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Masque OMS")
    fig.suptitle(f"Fenêtre à {k * WINDOW_US / 1_000_000:.2f} s")
    fig.tight_layout()
    fig.savefig(OUTPUT / "traversee_comparison.png", dpi=150)
    plt.close(fig)

    print(f"{len(events):,} événements lus")
    print("Cartes d’entrée :", event_maps.shape)
    print("Masques OMS :", masks.shape)
    print("Comparaison :", OUTPUT / "traversee_comparison.png")


if __name__ == "__main__":
    main()