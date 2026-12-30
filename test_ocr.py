import pytesseract
from PIL import Image, ImageOps, ImageEnhance

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Users\Sivai\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
)

# Load original image
image = Image.open("image.png")

# Preprocessing
image = ImageOps.grayscale(image)

image = image.resize(
    (image.width * 3, image.height * 3),
    Image.Resampling.LANCZOS
)

image = ImageEnhance.Contrast(image).enhance(2.0)

# Extract percentage values
numbers = pytesseract.image_to_string(
    image,
    config="--psm 11"
)

print("--- Percentage extraction ---")
print(numbers)

# Crop bottom portion containing category labels
width, height = image.size

labels = image.crop((
    0,
    int(height * 0.65),
    width,
    height
))

labels.save("cropped_labels.png")

# Test diagonal rotation
for angle in [45, -45]:

    rotated = labels.rotate(
        angle,
        expand=True,
        fillcolor=255
    )

    rotated.save(f"labels_{angle}.png")

    text = pytesseract.image_to_string(
        rotated,
        config="--psm 11"
    )

    print(f"\n--- Labels at {angle} degrees ---")
    print(text)