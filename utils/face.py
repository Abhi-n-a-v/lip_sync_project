import cv2

FACE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def extract_mouth(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = FACE.detectMultiScale(gray, 1.1, 5, minSize=(100,100))

    if len(faces) == 0:
        raise RuntimeError("No face detected")

    x, y, w, h = max(faces, key=lambda f: f[2]*f[3])

    x1 = int(x + 0.2 * w)
    x2 = int(x + 0.8 * w)
    y1 = int(y + 0.50 * h)
    y2 = int(y + 1.00* h)

    mouth = image[y1:y2, x1:x2]
    mouth = cv2.resize(mouth, (96, 96))
    return mouth, (x1, y1, x2-x1, y2-y1)
