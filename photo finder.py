from pathlib import Path
from collections import Counter
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
from PIL import Image
from transformers import pipeline

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Detects objects such as people
object_detector = pipeline(
    "object-detection",
    model="facebook/detr-resnet-50"
)

# Describes the image so we can detect weather words
captioner = pipeline(
    "image-to-text",
    model="Salesforce/blip-image-captioning-base"
)


def inspect_photo(photo_path):
    image = Image.open(photo_path).convert("RGB")

    objects = object_detector(image)
    has_person = any(
        item["label"].lower() == "person" and item["score"] > 0.60
        for item in objects
    )

    caption = captioner(image)[0]["generated_text"].lower()

    weather_words = {
        "sunny": "sunny",
        "sun": "sunny",
        "rain": "rainy",
        "rainy": "rainy",
        "snow": "snowy",
        "snowy": "snowy",
        "cloud": "cloudy",
        "cloudy": "cloudy",
        "storm": "stormy",
        "fog": "foggy",
        "foggy": "foggy",
    }

    weather = "unknown"
    for word, weather_name in weather_words.items():
        if word in caption:
            weather = weather_name
            break

    return has_person, weather, caption


def search_photos(folder):
    results = []

    for photo_path in Path(folder).rglob("*"):
        if photo_path.suffix.lower() not in PHOTO_TYPES:
            continue

        try:
            has_person, weather, caption = inspect_photo(photo_path)

            results.append({
                "file": photo_path,
                "person": has_person,
                "weather": weather,
                "caption": caption,
            })

            print(
                f"{photo_path.name} | "
                f"person: {has_person} | weather: {weather}"
            )

        except Exception as error:
            print(f"Could not read {photo_path}: {error}")

    return results


def show_graph(results):
    matching_photos = [
        item for item in results
        if item["person"] or item["weather"] != "unknown"
    ]

    if not matching_photos:
        print("No matching photos found.")
        return

    weather_counts = Counter(
        item["weather"]
        for item in matching_photos
        if item["weather"] != "unknown"
    )

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Graph 1: number of photos by weather
    axes[0].bar(weather_counts.keys(), weather_counts.values())
    axes[0].set_title("Photos by Weather")
    axes[0].set_xlabel("Weather")
    axes[0].set_ylabel("Number of Photos")

    # Graph 2: matching photo list
    axes[1].axis("off")
    photo_list = "\n".join(
        f"{index + 1}. {item['file'].name} "
        f"(person={item['person']}, weather={item['weather']})"
        for index, item in enumerate(matching_photos)
    )

    axes[1].text(
        0,
        1,
        photo_list,
        verticalalignment="top",
        fontsize=10,
    )

    plt.tight_layout()
    plt.show()


def choose_photo_folder():
    """Let the user choose the folder containing the photos."""
    try:
        root = tk.Tk()
        root.withdraw()
        folder = filedialog.askdirectory(title="Choose your photos folder")
        root.destroy()
    except tk.TclError:
        folder = ""

    if folder:
        return folder

    return input("Enter the folder containing your photos: ").strip()


folder = choose_photo_folder()

photo_results = search_photos(folder)
show_graph(photo_results)