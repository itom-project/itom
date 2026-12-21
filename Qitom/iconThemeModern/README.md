# Modern icon themes

The modern icon themes use the same svg icons as the classic icon themes. They match the application styles
`modernLight` and `modernDark` (`styles/stylesheets`). The icons are copied into the folders `bright/` and
`dark/`, such that the modern themes can be adapted independently of the classic themes, e.g. by editing single
svg files (see `generate_modern_icons.py`):

* `bright/` contains the icons of the classic bright theme (`../iconThemeBright.qrc`).
* `dark/` contains the icons of the classic dark theme (`../iconThemeDark.qrc`).
* Logos, splash screens, animations and html templates are not copied. They are taken from the classic files.

Select them in the properties dialog, section general > application style > icon theme:
`modernAuto`, `modernBright` or `modernDark`. With the default value `auto`, the modern icons are
used automatically, if the selected style is one of the modern styles.

## How the icon themes work (read this before changing a qrc file)

`qitom.qrc` is compiled into the application. The icon themes are binary resource files
(`iconThemeBright.rcc`, `iconThemeDark.rcc`, `iconThemeModernBright.rcc`, `iconThemeModernDark.rcc`),
and exactly one of them is registered at startup (`MainApplication`, after the compiled-in
resources).

**Qt uses the first registered resource, if a resource path exists more than once.** The compiled-in
resources are registered first, such that a theme file can never replace an icon of `qitom.qrc`.
Therefore:

* An icon, whose appearance depends on the theme, must **not** be listed in `qitom.qrc`.
  It has to be listed in all four theme files (`iconThemeBright.qrc`, `iconThemeDark.qrc` and the two
  generated `iconThemeModern*.qrc`), always with the same resource path (prefix and alias).
* Icons that do not depend on the theme (logos, splash screens, animations, ...) stay in `qitom.qrc`.

## Files

| File | Purpose |
|---|---|
| `generate_modern_icons.py` | copies the classic svg icons into `bright/` and `dark/` and creates `../iconThemeModernBright.qrc`, `../iconThemeModernDark.qrc` |

The images in `bright/` and `dark/` and the two `iconThemeModern*.qrc` files are generated. Do not edit them,
but change the classic icons and run `python generate_modern_icons.py` (requires Python 3). Running the
generator overwrites all files in `bright/` and `dark/`, including manual changes of single svg files.

## Add a new themed icon

1. Add the icon to `iconThemeBright.qrc` and `iconThemeDark.qrc` (not to `qitom.qrc`).
2. Run the generator.
