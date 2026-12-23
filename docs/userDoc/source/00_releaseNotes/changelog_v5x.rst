.. include:: ../include/global.inc

.. |mm| unicode:: U+00B5 m

Changelog Versions 5.x
######################

Version 5.0.0 (2025-MM-DD)
**************************

Itom-Project
------------

* Added external git submodule

External
--------

* This submodule comprises a CMake project to build a relevant external dependencies
  such as Qt, OpenCV Boost, VTK and PCL for all platforms from within the itom-project.
  This is referred as ExternalProject and aims to overcome in particular the binary
  dependencies on Windows Platforms and should enable homogeneous versions and code dependencies
  across all platforms.

itom
----

* The script editor can now open and edit other text-like files (e.g. txt, json, yaml, xml, ini, md, cmake, bat) besides python scripts.
  These files get a suffix specific syntax highlighting. Python specific features (run, debug, code checker, auto completion, ...) are disabled for them.
  The list of supported suffixes is configurable in the property dialog (tab scripts). See :ref:`gui-editor-text-files`.
* ``itom.openScript`` can also open the supported text files in the script editor.
* The script editor detects UTF-16 and UTF-32 files with a byte order mark (e.g. data listings exported by Windows tools) and loads them correctly. The BOM of UTF-8/16/32 files is written again when the file is saved (before, it was dropped).
* Fix: files were read and written in text mode, which removed or added ``\r`` bytes before the decoding. UTF-16/32 files were corrupted (garbage characters, missing lines) and the garbage made the editor very slow. Files are now read and written in binary mode, the line endings are handled after the decoding.
* The python specific actions (run, debug, step, auto format, rename, docstring), the script toolbar and the outline navigation bar are hidden, if the current tab is a text file.
* Script editor: very long lines (e.g. data listings with thousands of characters per line) are drawn clipped to the visible part. Before, Qt drew the complete lines at every repaint, such that every keystroke took hundreds of milliseconds in such files.
* Script editor: the highlighting of the occurrences of the word under the cursor was very slow (seconds) for frequent words in big files. The search is now linear and stops at the maximum number of highlighted occurrences.
* Script editor: the line ending of a file (LF or CRLF) is kept when it is saved (before, the line ending of the platform was always used). The line ending is shown in the status bar and can be changed via the context menu of the editor. See :ref:`gui-editor-line-endings`.
* Script editor: UTF-16 files without BOM are detected, if their first bytes look like latin text.
* Script editor: files bigger than 5 MB (setting ``CodeEditor/largeFileSizeKB``) are opened in a reduced mode without occurrence highlighting, bracket matching, caret line and folding, such that the editor stays responsive. See :ref:`gui-editor-large-files`.
* Script editor: the "Go To" dialog (Ctrl+G) accepts a column in addition to the line number.
* New unittest ``unittest_codeeditor`` (GoogleTest) for the file type registry and the syntax highlighting of the text-like files.
* Fix: itom crashed at startup if the clipboard has no mime data (e.g. with the Qt platform plugin ``offscreen``).
* New docking system of the main window, based on the `Qt Advanced Docking System <https://github.com/githubuser0xFFFF/Qt-Advanced-Docking-System>`_ (ADS): the console, all toolboxes, the script editors, docked figures, the toolboxes of plugins and user interfaces of type dock widget are docked by one docking system. They can be moved, split, grouped as tabs and floated by drag and drop. Drop markers show where a window will be placed. See :ref:`gui-docking`.
* Every script is one tab of the docking system (before: tabs inside of a script window). The tab shows the file name, the tooltip the full path. A new or opened script is placed next to the active script; a file, that is dropped onto a script, is opened next to this script. See :ref:`gui-editor-dock-drag-drop`.
* The layout of the docking system (positions, sizes, visibility of the toolboxes) is saved in the settings and restored at the next start. **View >> Reset Layout** restores the default layout. Layouts of older versions of itom are not converted: the default layout is used once.
* ADS is a new mandatory dependency of itom (5.1 or higher of the major version 5, LGPL 2.1). It is built by the *external* project of itomProject (``qtads-host``) and found by its CMake package ``qtadvanceddocking-qt6``. See :ref:`install-depend-qtads`.
* Removed: the own drag and drop of script tabs and script windows (``DockDragDropController``) and the undocked window mode of script windows. Script windows are floated by the docking system now.
* Fix: the class and method navigation boxes of the script editor defined the minimum width of a script window by their longest entry, if the script was loaded before the window was shown (e.g. scripts of the last session). The boxes have a small minimum width now, their popup lists are as wide as the longest entry.
* New self tests of the docking system, that run in the real application (only if itom is built with ``BUILD_UNITTEST``): ``qitom nolog selftest=dock``. See :ref:`contributing-selftests`. The GitHub workflow *Build and unit tests* runs them in a new job.
* A file, that is dragged over a script (e.g. from the file system toolbox), shows a preview of the place where it will be opened: as new tab or in a new group at the left, right, top or bottom side of the script.
* The toolboxes of the plots in a figure window (e.g. the properties toolbox) and the toolboxes of the help viewer (content, index, search) are docked by the same docking system. The docking of Qt is not used any more in |itom|.
* A window that is dragged out of the main window (floating window of the docking system) has large toolbar icons, like an undocked figure window. Docked again, the icons are small again.
* A floating script window shows its own menu bar. The tabs of the docking system take their colors from the application style (bright and dark styles).
* Bugfix: the shortcut F12 (go to definition) did not work in a script that is read-only, e.g. while a script is executed or the debugger waits at a breakpoint.
* The CMake find module ``FindLAPACKE.cmake`` was removed, since LAPACKE is not used anymore (see plugin **FittingFilters**).

Plugins
-------

* FittingFilters: removed the optional, but never activated dependency to LAPACKE. The polynomial fits always solve the system of linear equations with the solve-command of OpenCV.
* PclTools (version 2.0.0, incompatible change): the output parameter ``inliers`` of the fit filters (``pclFitModel``, ``pclFitModelDObj``, ``pclFitPlane``, ``pclFitLine``, ``pclFitCircle2D``, ``pclFitCircle3D``, ``pclFitSphere``, ``pclFitCylinder``, ``pclFitCone``) now contains the indices of the inliers in the input point cloud (as returned by PCL) instead of their number. The number of inliers is ``len(inliers)``.
