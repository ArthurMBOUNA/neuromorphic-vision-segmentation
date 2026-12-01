
  
"""Exporte les images DAVIS et les masques OMS synchronisés en MP4."""

from pathlib import Path

import cv2
import dv_processing as dv
import numpy as np


WINDOW_US = 10_000  # Même valeur que dans run_oms_real.py.
FPS = 25
STEP = 3  # 1 = tous les masques au ralenti ; 4 = vitesse réelle à 25 i/s.


def first_event_timestamp(path):
    reader = dv.io.MonoCameraRecording(str(path))
    if reader.isEventStreamAvailable():
        while reader.isRunning():
            batch = reader.getNextEventBatch()
            if batch is not None and len(batch):
                return int(batch.getLowestTime())
    raise RuntimeError("Aucun événement DVS dans cet enregistrement.")


def iter_frames(reader):
    while reader.isRunning():
        frame = reader.getNextFrame()
        if frame is not None:
            yield frame


def main():
    root = Path(__file__).resolve().parents[1]
    recording = root / "data/raw/traversee_chambre.aedat4"
    results = root / "results/real"
    masks = np.load(results / "traversee_oms_masks.npy", mmap_mode="r")
    output = results / "traversee_reelle_et_oms.mp4"

    reader = dv.io.MonoCameraRecording(str(recording))
    if not reader.isFrameStreamAvailable():
        raise RuntimeError("L’enregistrement ne contient pas d’images APS.")

    t0 = first_event_timestamp(recording)
    width, height = reader.getFrameResolution()
    _, mask_h, mask_w = masks.shape
    if (height - mask_h, width - mask_w) != (7, 7):
        raise RuntimeError("Les dimensions ne correspondent pas au fichier ou au noyau OMS 8 × 8.")
    frames = iter_frames(reader)
    next_frame = next(frames, None)
    if next_frame is None:
        raise RuntimeError("Le flux APS ne contient aucune image.")

    header = 36
    video = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
        (2 * width, height + header),
    )
    if not video.isOpened():
        raise RuntimeError(f"Impossible d’ouvrir la sortie vidéo : {output}")

    # La dernière image APS connue reste affichée entre deux prises.
    aps_image = np.zeros((height, width, 3), dtype=np.uint8)
    has_aps_image = False

    try:
        for k in range(0, len(masks), STEP):
            end_us = t0 + (k + 1) * WINDOW_US
            while next_frame is not None and next_frame.timestamp < end_us:
                image = next_frame.image
                aps_image = (
                    cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                    if image.ndim == 2 else image.copy()
                )
                has_aps_image = True
                next_frame = next(frames, None)

            canvas = np.zeros((height + header, 2 * width, 3), dtype=np.uint8)
            canvas[header:, :width] = aps_image
            # Centre de la fenêtre 8 × 8 : décalage de 3,5 px, arrondi à 3.
            mask = (masks[k] != 0).astype(np.uint8) * 255
            canvas[header + 3:header + 3 + mask_h,
                   width + 3:width + 3 + mask_w] = mask[..., None]

            left = "Scene reelle (APS)" if has_aps_image else "En attente de la premiere image APS"
            cv2.putText(canvas, left, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
            label = f"Masque OMS  |  {k * WINDOW_US / 1e6:.2f} s"
            cv2.putText(canvas, label, (width + 8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
            video.write(canvas)
    finally:
        video.release()

    print(f"Vidéo créée : {output}")


if __name__ == "__main__":
    main()

