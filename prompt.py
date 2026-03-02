import os

# ==========================
# CONFIGURATION
# ==========================
SOURCE_DIR = r"src"  # <-- CHANGE THIS
OUTPUT_FILE = "prompt.txt"

# Extensions considered as code files
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".java", ".cpp", ".hpp", ".mm", ".metal",".c", ".cs", ".go", ".rs",
    ".php", ".rb", ".swift", ".kt", ".kts", ".scala", ".html",
    ".css", ".scss", ".json", ".yaml", ".yml", ".xml", ".sh",
    ".bat", ".ps1", ".sql", ".md", ".toml"
}


def is_code_file(filename: str) -> bool:
    _, ext = os.path.splitext(filename)
    return ext.lower() in CODE_EXTENSIONS


def collect_code_files(source_dir: str):
    for root, dirs, files in os.walk(source_dir):
        # Optional: skip hidden folders like .git, .venv, etc.
        dirs[:] = [d for d in dirs if not d.startswith(".")]

        for file in files:
            if is_code_file(file):
                full_path = os.path.join(root, file)
                yield full_path


def main():
    source_dir = os.path.abspath(SOURCE_DIR)

    if not os.path.isdir(source_dir):
        raise ValueError(f"Directory does not exist: {source_dir}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:
        for file_path in collect_code_files(source_dir):
            relative_path = os.path.relpath(file_path, source_dir)

            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception as e:
                print(f"Skipping {file_path}: {e}")
                continue

            output.write(f"```{relative_path}\n")
            output.write(content)
            if not content.endswith("\n"):
                output.write("\n")
            output.write("```\n\n")

    print(f"Done. Output written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()