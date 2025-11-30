import os

def print_structure(root_path=".", indent=""):
    try:
        entries = list(os.scandir(root_path))
    except PermissionError:
        print(f"{indent}⚠️ Permission denied: {root_path}")
        return

    # Separate folders and files
    folders = [e for e in entries if e.is_dir()]
    files = [e.name for e in entries if e.is_file()]  # first 5 files only

    # Print up to 5 files
    for file in files:
        print(f"{indent}📄 {file}")

    # Recursively print folders
    for folder in folders:
        print(f"{indent}📁 {folder.name}/")
        print_structure(folder.path, indent + "    ")


if __name__ == "__main__":
    print("\n📂 Project Structure:\n")
    print_structure()

