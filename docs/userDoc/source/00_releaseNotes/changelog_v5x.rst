.. include:: ../include/global.inc

.. |mm| unicode:: U+00B5 m

Changelog Versions 5.x
######################

Version 5.0.0 (2025-MM-DD)
**************************

Itom-Project
------------

* Added external git submodule
* Setup created with CMake (cpack): the folders lib, licenses and translation were missing. Default installation folder is now the same as in the Inno Setup script (e.g. itom (x64) 5.0.0dev).

External
--------

* This submodule comprises a CMake project to build a relevant external dependencies
  such as Qt, OpenCV Boost, VTK and PCL for all platforms from within the itom-project.
  This is referred as ExternalProject and aims to overcome in particular the binary
  dependencies on Windows Platforms and should enable homogeneous versions and code dependencies
  across all platforms.
* Added **libptp2** 1.2.0 (GPL, control of digital cameras via PTP), which is used by the plugin DslrRemote2 (CMake option ``EXTERNAL_WITH_LIBPTP2``).
* Windows: Boost, VTK and PCL are built in Release and Debug. Fix: the designer plugin vtk3dVisualizer crashed in Debug builds of itom, since the Release version of VTK loaded a second, Release version of Qt.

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
* Fix: script editor: the highlighted current line had a wrong height for very long lines, if the font has an additional line spacing.
* DataObject: the results of comparisons (e.g. ``obj1 < obj2`` or ``obj > 5``) and matrix multiplications keep the tags and the axis and value meta information of the first operand, as it has already been the case for the other arithmetic operators.
* Fix: widget ``DoubleSpinBox``: a decimal comma at the beginning of the typed value was ignored, if a comma is the decimal separator (e.g. ``,5`` resulted in 5 instead of 0.5).
* Script editor windows can be docked and undocked by drag and drop. Tabs can be dragged to other script windows, to the edges of the main window or outside of itom. Undocked script windows can be docked by releasing them above the edges of the main window. See :ref:`gui-editor-dock-drag-drop`.
* The CMake find module ``FindLAPACKE.cmake`` was removed, since LAPACKE is not used anymore (see plugin **FittingFilters**).
* Windows: the build links the DLLs of the external dependencies next to ``qitom.exe`` / ``qitomd.exe`` and creates a ``qt.conf``. itom can therefore be started and debugged directly from the build directory.
* Windows: new CMake option ``ITOM_LINK_EXTERNAL_DLLS``. By default (``ON``), the external libraries are copied (linked) into the folder of ``qitom.exe`` as described above. If it is ``OFF``, they are not copied and the build creates the start script ``itom.bat`` / ``itomd.bat`` instead. Folders with other 3rd party DLLs can then be set by the environment variable ``ITOM_3RDPARTY_PATH``; they are preferred to the libraries of the build. See :ref:`install-cmake-external-dlls`.
* Plugins and designer plugins can be loaded from additional folders, that are defined in the property dialog (section Plugins, page Search Paths). See :ref:`gui-propertydialog-plugin-search-paths`. The build of itomProject uses this to load plugins and designer plugins from their own build folders instead of copying them into the itom folder (Windows and Linux).

Plugins
-------

* DslrRemote: the plugin was removed from the plugins repository and moved to the `archive repository <https://github.com/itom-project/archive>`_. It is no longer supported and no longer part of the itom setup. Use the plugin **DslrRemote2** instead.
* DslrRemote2: the license was changed from LGPL to GPL (version 3 or later), since the plugin uses the library libptp2 and code of its program ptpcam, which are licensed under the GPL. The sources of libptp2 are not part of the plugin any more, libptp2 is now built by the ``external`` submodule.
* PclTools: point clouds in the ply format, that were saved by itom, can be loaded again (filter loadPointCloud).
* FittingFilters: removed the optional, but never activated dependency to LAPACKE. The polynomial fits always solve the system of linear equations with the solve-command of OpenCV.
* PclTools (version 2.0.0, incompatible change): the output parameter ``inliers`` of the fit filters (``pclFitModel``, ``pclFitModelDObj``, ``pclFitPlane``, ``pclFitLine``, ``pclFitCircle2D``, ``pclFitCircle3D``, ``pclFitSphere``, ``pclFitCylinder``, ``pclFitCone``) now contains the indices of the inliers in the input point cloud (as returned by PCL) instead of their number. The number of inliers is ``len(inliers)``.
