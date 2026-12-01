import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# Paramètres de la scène
HEIGHT = 64
WIDTH = 64
N_FRAMES = 20
SQUARE_SIZE = 10
SPEED = 2

# Dossier de sauvegarde
OUTPUT_DIR = Path("data/processed/synthetic")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Génération des images
frames = []

for t in range(N_FRAMES):

    image = np.zeros((HEIGHT, WIDTH), dtype=np.float32)

    # Position horizontale du carré
    x = 5 + t * SPEED
    y = 27

    image[y:y+SQUARE_SIZE, x:x+SQUARE_SIZE] = 1.0

    frames.append(image)

frames = np.array(frames)

# Calcul des différences entre images successives
event_frames = []

for t in range(1, N_FRAMES):

    difference = frames[t] - frames[t-1]

    # Événements positifs et négatifs
    positive_events = np.maximum(difference, 0)
    negative_events = np.maximum(-difference, 0)

    # Représentation simplifiée des événements
    events = positive_events + negative_events

    event_frames.append(events)

event_frames = np.array(event_frames)

# Sauvegarde
np.save(OUTPUT_DIR / "frames.npy", frames)
np.save(OUTPUT_DIR / "events.npy", event_frames)

# Visualisation
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(frames[0], cmap="gray")
axes[0].set_title("Image initiale")

axes[1].imshow(frames[-1], cmap="gray")
axes[1].set_title("Image finale")

axes[2].imshow(event_frames[5], cmap="gray")
axes[2].set_title("Carte d'événements")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "synthetic_scene.png")

print("Simulation terminée.")
print("Dimensions des images :", frames.shape)
print("Dimensions des événements :", event_frames.shape)
print("Données sauvegardées dans :", OUTPUT_DIR)