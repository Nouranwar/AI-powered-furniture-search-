import os

ROOT = "."

IGNORE = {
    ".venv",
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".idea",
    "data",
    ".vscode",
}

def print_tree(path, prefix=""):
    try:
        entries = sorted(
            os.listdir(path),
            key=lambda x: (not os.path.isdir(os.path.join(path, x)), x.lower())
        )
    except PermissionError:
        return

    entries = [
        entry for entry in entries
        if entry not in IGNORE
    ]

    for index, entry in enumerate(entries):
        full_path = os.path.join(path, entry)
        is_last = index == len(entries) - 1

        connector = "└── " if is_last else "├── "
        print(prefix + connector + entry)

        if os.path.isdir(full_path):
            new_prefix = prefix + ("    " if is_last else "│   ")
            print_tree(full_path, new_prefix)


print(os.path.basename(os.path.abspath(ROOT)))
print_tree(ROOT)