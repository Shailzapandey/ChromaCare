import cv2
import numpy as np

# Load OpenCV's built-in, pre-trained face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def extract_skin_tone(image_bytes):
    """
    Takes raw image bytes, finds the face using OpenCV Haar Cascades, 
    targets the cheek region, and extracts the dominant hex color.
    """
    # 1. Convert raw bytes to a numpy array, then to an OpenCV image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Could not decode image.")

    # 2. Convert to grayscale for the detection algorithm
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Detect faces
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        raise ValueError(
            "No face detected in the image. Please upload a clear selfie.")

    # 4. Take the first face found (x, y = top left corner; w, h = width, height)
    x, y, w, h = faces[0]

    # 5. Target the cheek region to avoid eyes/lips/hair
    # We navigate to 20% inward from the left, and 60% down from the top of the bounding box
    cheek_x = x + int(w * 0.2)
    cheek_y = y + int(h * 0.6)

    # We sample a small square (20% of the face width)
    cheek_w = int(w * 0.2)
    cheek_h = int(h * 0.2)

    # 6. Crop that specific region
    cheek_roi = img[cheek_y:cheek_y+cheek_h, cheek_x:cheek_x+cheek_w]

    # 7. OpenCV uses BGR by default. Convert the cropped patch to RGB
    cheek_rgb = cv2.cvtColor(cheek_roi, cv2.COLOR_BGR2RGB)

    # 8. Calculate the average RGB color of that patch
    mean_color = cv2.mean(cheek_rgb)
    r, g, b = int(mean_color[0]), int(mean_color[1]), int(mean_color[2])

    # 9. Convert RGB to Hex
    hex_code = f"{r:02x}{g:02x}{b:02x}".upper()
    return hex_code


def analyze_skin_texture(image_bytes):
    """
    Measures the Variance of Laplacian. 
    In computer vision, high variance means sharp, high-frequency edges (pores, acne).
    Low variance means smooth, blurred surfaces (clear skin).
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Calculate edge variance
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Thresholds (You may need to tweak 250 based on your camera resolution)
    if variance > 250:
        return "Highly Textured (Acne/Pores/Lines)"
    elif variance > 100:
        return "Mildly Textured"
    else:
        return "Smooth"
