import os
from PIL import Image
import imagehash

def remove_duplicates(folder):
    hashes = {}
    removed = 0

    for filename in os.listdir(folder):
        if filename.endswith(".jpg"):
            path = os.path.join(folder, filename)
            image = Image.open(path)
            hash_val = imagehash.phash(image)

            if hash_val in hashes:
                os.remove(path)
                removed += 1
            else:
                hashes[hash_val] = filename

    print(f"Removed {removed} duplicate images from {folder}")

remove_duplicates("data/raw_frames/normal")
remove_duplicates("data/raw_frames/fall")