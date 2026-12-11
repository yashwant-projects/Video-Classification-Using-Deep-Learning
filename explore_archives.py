import zipfile
import tarfile
import os

print("archive.zip contents (first 100):")
try:
    with zipfile.ZipFile("archive.zip", "r") as z:
        print([f for f in z.namelist()][:100])
except Exception as e:
    print("Error reading archive.zip:", e)

print("\narchive (3).zip contents (first 100):")
try:
    with zipfile.ZipFile("archive (3).zip", "r") as z:
        print([f for f in z.namelist()][:100])
except Exception as e:
    print("Error reading archive (3).zip:", e)

print("\nvideo.tar.gz contents (first 50):")
try:
    with tarfile.open("video.tar.gz", "r:gz") as t:
        print([m.name for i, m in enumerate(t) if i < 50])
except Exception as e:
    print("Error reading video.tar.gz:", e)
