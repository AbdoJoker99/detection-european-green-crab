import os
import hashlib
from collections import defaultdict

def find_duplicate_files(directory):
    """
    Find duplicate files in the given directory by computing MD5 hashes.
    """
    hashes = defaultdict(list)
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, 'rb') as f:
                        file_hash = hashlib.md5(f.read()).hexdigest()
                    hashes[file_hash].append(filepath)
                except Exception as e:
                    print(f"Error reading {filepath}: {e}")
    duplicates = {hash_val: paths for hash_val, paths in hashes.items() if len(paths) > 1}
    return duplicates

def main():
    dataset_dir = 'datasets'
    if not os.path.exists(dataset_dir):
        print(f"Directory {dataset_dir} does not exist.")
        return

    duplicates = find_duplicate_files(dataset_dir)
    if not duplicates:
        print("No duplicate files found.")
    else:
        print("Duplicate files found:")
        for hash_val, paths in duplicates.items():
            print(f"Hash: {hash_val}")
            for path in paths:
                print(f"  {path}")
            print()

if __name__ == '__main__':
    main()
