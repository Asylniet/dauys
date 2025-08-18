import os
from collections import defaultdict

root = input("Enter the root directory: ")

if root is None:
    root = "."

file_entries = []         # (size, path)
dir_sizes = defaultdict(int)

for dirpath, dirnames, filenames in os.walk(root):
    for name in filenames:
        path = os.path.join(dirpath, name)
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        file_entries.append((size, path))
        # добавляем размер файла ко всем предкам
        d = dirpath
        while True:
            dir_sizes[d] += size
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent

# Сортировка
file_entries.sort(key=lambda x: x[0], reverse=True)
dir_entries = sorted(((size, path) for path, size in dir_sizes.items()),
                     key=lambda x: x[0], reverse=True)

print("Top 20 файлов:")
for size, path in file_entries[:20]:
    print(f"{size}\t{path}")

print("\nTop 20 директорий:")
for size, path in dir_entries[:20]:
    print(f"{size}\t{path}")