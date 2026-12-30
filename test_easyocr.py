import easyocr
import time

start = time.perf_counter()

reader = easyocr.Reader(["en"], gpu=False)

results = reader.readtext(
    "image.png",
    detail=1,
    mag_ratio=3
)

for bbox, text, confidence in results:
    print(f"Text: {text} | Confidence: {confidence:.2f}")

print(f"Total time: {time.perf_counter() - start:.2f} seconds")