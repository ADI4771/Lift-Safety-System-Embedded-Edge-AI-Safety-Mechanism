
import os
import cv2
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "sim_images", "inbox")
os.makedirs(OUT_DIR, exist_ok=True)

W, H = 640, 480   # frame size


def blank():
    img = np.ones((H, W, 3), dtype=np.uint8) * 200  # light grey background
    # Draw a simple lift interior outline
    cv2.rectangle(img, (20, 20), (W-20, H-20), (100, 100, 100), 2)
    cv2.putText(img, "LIFT INTERIOR", (W//2 - 80, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
    return img


def draw_person(img, x, y, w, h, label, colour):
    """Draw a labelled rectangle representing a person."""
    cv2.rectangle(img, (x, y), (x+w, y+h), colour, -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 0), 2)
    cv2.putText(img, label, (x+5, y+20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def save(img, name):
    path = os.path.join(OUT_DIR, name)
    cv2.imwrite(path, img)
    print(f"   {name}")


print("Generating test images …\n")

# ── 01: Empty lift ────────────────────────────────────────────────────────────
img = blank()
cv2.putText(img, "EMPTY", (W//2 - 40, H//2),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (60, 60, 60), 2)
save(img, "01_empty.png")

# ── 02: Adult only ────────────────────────────────────────────────────────────
img = blank()
# Tall rectangle = adult (height > 60% of frame)
draw_person(img, 250, 80, 120, 340, "ADULT", (50, 120, 200))
save(img, "02_adult_only.png")

# ── 03: Child only ────────────────────────────────────────────────────────────
img = blank()
# Short rectangle = child (height < 60% of frame)
draw_person(img, 260, 200, 100, 200, "CHILD", (200, 160, 50))
save(img, "03_child_only.png")

# ── 04: Dog only ─────────────────────────────────────────────────────────────
img = blank()
draw_person(img, 200, 260, 220, 130, "DOG", (60, 180, 60))
save(img, "04_dog_only.png")

# ── 05: Adult + child ────────────────────────────────────────────────────────
img = blank()
draw_person(img, 150, 80,  110, 340, "ADULT", (50, 120, 200))
draw_person(img, 360, 200, 90,  200, "CHILD", (200, 160, 50))
save(img, "05_adult_and_child.png")

# ── 06: Adult leaves (child remains) ─────────────────────────────────────────
img = blank()
draw_person(img, 280, 200, 90, 200, "CHILD", (200, 160, 50))
cv2.putText(img, "adult left", (30, H-20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 180), 1)
save(img, "06_child_after_adult_left.png")

# ── 07: Adult + dog ──────────────────────────────────────────────────────────
img = blank()
draw_person(img, 150, 80,  110, 340, "ADULT", (50, 120, 200))
draw_person(img, 380, 270, 160, 110, "DOG",   (60, 180, 60))
save(img, "07_adult_and_dog.png")

# ── 08: Dog only (no adult) ───────────────────────────────────────────────────
img = blank()
draw_person(img, 200, 260, 220, 130, "DOG", (60, 180, 60))
cv2.putText(img, "no adult", (30, H-20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 180), 1)
save(img, "08_dog_no_adult.png")

print(f"\nDone! Images saved to: {OUT_DIR}")
print("\nSuggested test sequence:")
print("  Run image_sim.py, then drop images one at a time:")
print("  03 → grace starts | 05 → adult arrives → unlocks")
print("  03 → grace starts | wait 10s → locks")
print("  07 → safe          | 08 → adult gone → grace → locks")
