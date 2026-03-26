import urllib.request
import os
import zipfile

def download_text8(url, target_folder):
    os.makedirs(target_folder, exist_ok=True)
    target_file = os.path.join(target_folder, 'text8.zip')
    if not os.path.isfile(target_file):
        print("Downloading text8 dataset...")
        urllib.request.urlretrieve(url, target_file)
        print("Download complete.")
    else:
        print("Text8 dataset already exists.")

def load_text8(zip_path):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(os.path.dirname(zip_path))
    text_file = os.path.join(os.path.dirname(zip_path), 'text8')
    with open(text_file, 'r') as f:
        text = f.read()
    words = text.split()
    print(f"Total words: {len(words)}")
    print(f"First 50 words: {words[:50]}")
    return words