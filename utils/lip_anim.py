import cv2
import numpy as np

def animate_lips(frame, upper_lip, lower_lip, amp):
    frame = frame.copy()

    # Convert to float for precision
    upper = upper_lip.astype(np.float32)
    lower = lower_lip.astype(np.float32)

    # Compute lip center
    center_y = (upper[:, 1].mean() + lower[:, 1].mean()) / 2

    # Stronger motion scale (IMPORTANT)
    OPEN_SCALE = 18.0

    # Move upper lip UP, lower lip DOWN
    for i in range(len(upper)):
        # Distance from center
        du = center_y - upper[i, 1]
        dl = lower[i, 1] - center_y

        upper[i, 1] -= amp * OPEN_SCALE * (du / (abs(du) + 1e-6))
        lower[i, 1] += amp * OPEN_SCALE * (dl / (abs(dl) + 1e-6))

    # Convert to int
    upper = upper.astype(np.int32)
    lower = lower.astype(np.int32)

    # Draw mouth interior (black)
    mouth_poly = np.vstack([upper, lower[::-1]])
    cv2.fillPoly(frame, [mouth_poly], (0, 0, 0))

    # Draw lip contours (optional but helps realism)
    cv2.polylines(frame, [upper], False, (40, 40, 40), 1)
    cv2.polylines(frame, [lower], False, (40, 40, 40), 1)

    return frame
