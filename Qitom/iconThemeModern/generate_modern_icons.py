"""Generator of the icon themes 'modern bright' and 'modern dark' of itom.

The modern icon themes contain the svg images of the classic icon themes. Each themed icon of the
classic themes (iconThemeBright.qrc, iconThemeDark.qrc) is copied into this folder (bright/, dark/) and
gets its own entry in the resource files iconThemeModernBright.qrc and iconThemeModernDark.qrc. The
modern themes can therefore be changed independently of the classic themes, e.g. by editing single svg
files in bright/ or dark/ by hand. A re-run of this script overwrites all files in bright/ and dark/.

The icon themes are loaded like the classic icon themes (iconThemeBright.rcc and iconThemeDark.rcc): a binary
resource file is registered after the built-in resources. See README.md for the rules of the resource files.

Input:
    ../iconThemeBright.qrc, ../iconThemeDark.qrc   the classic icons (all icons that depend on the theme)

Output (this folder and the parent folder 'Qitom'):
    bright/*.svg, dark/*.svg                    copies of the classic svg images
    ../iconThemeModernBright.qrc, ../iconThemeModernDark.qrc
    (the .rcc files are built by CMake, see iconThemes/CMakeLists.txt)

Usage:
    python generate_modern_icons.py [--rcc PATH_TO_RCC --rcc-out FOLDER]

Requirements: Python 3.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
QITOM = os.path.dirname(HERE)

# images that are not copied: logos, splash screens and animations
KEEP_CLASSIC = ("itomicon/", "splash")

# only image files are copied, other resources (e.g. html templates) are referenced directly
IMAGE_EXTENSIONS = (".svg", ".png")


def read_resources(qrc_name):
    """returns a list of (prefix, alias, file) of a qrc file."""
    with open(os.path.join(QITOM, qrc_name), encoding="utf-8") as f:
        text = f.read()
    result = []
    prefix = None
    for m in re.finditer(r'<qresource prefix="([^"]*)">|<file(?: alias="([^"]*)")?>([^<]*)</file>', text):
        if m.group(1) is not None:
            prefix = m.group(1)
        else:
            result.append((prefix, m.group(2) or m.group(3), m.group(3)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rcc", help="path of the Qt resource compiler, compiles the .rcc files")
    parser.add_argument("--rcc-out", help="folder for the compiled .rcc files (with --rcc)")
    args = parser.parse_args()

    for variant in ("bright", "dark"):
        classic = read_resources("iconThemeBright.qrc" if variant == "bright" else "iconThemeDark.qrc")
        out_root = os.path.join(HERE, variant)
        shutil.rmtree(out_root, ignore_errors=True)

        lines = ["<RCC>"]
        current_prefix = None
        copied = 0

        for prefix, alias, filename in classic:
            if prefix != current_prefix:
                if current_prefix is not None:
                    lines.append("    </qresource>")
                lines.append(f'    <qresource prefix="{prefix}">')
                current_prefix = prefix

            target = filename  # other files (html, logos, splash screens, ...) keep the classic file
            if filename.lower().endswith(IMAGE_EXTENSIONS) and not any(k in filename for k in KEEP_CLASSIC):
                folder = os.path.join(out_root, prefix.strip("/"))
                os.makedirs(folder, exist_ok=True)
                name = alias.replace("/", "__")
                if not name.lower().endswith(IMAGE_EXTENSIONS):
                    name += ".svg"
                path = os.path.join(folder, os.path.splitext(name)[0] + ".svg")
                shutil.copyfile(os.path.join(QITOM, filename), path)
                target = os.path.relpath(path, QITOM).replace(os.sep, "/")
                if alias.lower().endswith(".png"):
                    alias = alias[:-4] + ".svg"
                copied += 1

            lines.append(f'        <file alias="{alias}">{target}</file>')

        lines.append("    </qresource>")
        lines.append("</RCC>")
        qrc_name = f"iconThemeModern{variant.capitalize()}.qrc"
        with open(os.path.join(QITOM, qrc_name), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(f"generated {qrc_name}: {len(classic)} icons, {copied} copied")

        if args.rcc:
            out_dir = args.rcc_out or HERE
            os.makedirs(out_dir, exist_ok=True)
            subprocess.check_call(
                [
                    args.rcc,
                    "--binary",
                    "--format-version",
                    "2",
                    "--compress-algo",
                    "zlib",
                    "-o",
                    os.path.join(out_dir, f"iconThemeModern{variant.capitalize()}.rcc"),
                    os.path.join(QITOM, qrc_name),
                ],
                cwd=QITOM,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
