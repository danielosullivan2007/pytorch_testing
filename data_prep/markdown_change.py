import os
import re

obsidian_path = "/Users/osulldan/Library/CloudStorage/OneDrive-TheStarsGroup/Documents/Obsidian Copy"

# Handles:
# 1. ![[image.png]] --> ![](image.png)
# 2. ![](image.png|image.png) --> ![](image.png)
# 3. ![]([image.png]) --> ![](image.png)
# 4. !image.png|image.png --> ![](image.png)
def fix_markdown_images(text):
    # 1. Fix Obsidian embeds
    text = re.sub(r'!\[\[([^\]]+)\]\]', r'![](\1)', text)

    # 2. Fix double-wrapped paths like ![]([image.png])
    text = re.sub(r'!\[\]\(\[([^\]]+)\]\)', r'![](\1)', text)

    # 3. Fix links with pipes: ![](image.png|image.png)
    text = re.sub(r'!\[\]\(([^|)\n\r]+)\|[^)\n\r]*\)', r'![](\1)', text)

    # 4. Fix broken raw image refs like: !image.png|image.png
    text = re.sub(r'!\s*([^|()\n\r]+)\|[^)\n\r]+', r'![](\1)', text)

    return text


for root, _, files in os.walk(obsidian_path):
    for file in files:
        if not file.endswith(".md"):
            continue

        filepath = os.path.join(root, file)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        fixed = fix_markdown_images(content)

        if content != fixed:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(fixed)
            print(f"✅ Fixed: {filepath}")
