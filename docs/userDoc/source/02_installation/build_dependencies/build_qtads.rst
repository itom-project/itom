:orphan:

.. include:: ../../include/global.inc

.. _build_dependencies_qtads:

Compile the Qt Advanced Docking System
======================================

The Qt Advanced Docking System (ADS) is the docking system of the main window of |itom|.
If |itom| is built as part of *itomProject*, the *external* project builds it automatically
and this page is not needed.

Get the sources of a release 5.1 or higher (major version 5) from
https://github.com/githubuser0xFFFF/Qt-Advanced-Docking-System and build them with CMake.
Use the same Qt installation and the same compiler as for |itom|:

.. code-block:: bash

    git clone --branch v5.1.1 https://github.com/githubuser0xFFFF/Qt-Advanced-Docking-System.git qtads
    cmake -S qtads -B qtads_build -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_PREFIX_PATH=<Qt install folder> \
          -DCMAKE_INSTALL_PREFIX=<ADS install folder> -DCMAKE_INSTALL_LIBDIR=lib \
          -DQT_VERSION_MAJOR=6 -DBUILD_STATIC=OFF -DBUILD_EXAMPLES=OFF
    cmake --build qtads_build --config Release
    cmake --install qtads_build --config Release

Important options:

* **CMAKE_INSTALL_PREFIX**: absolute path of the install folder.
* **QT_VERSION_MAJOR**: 6 (|itom| is built with Qt6).
* **BUILD_STATIC**: OFF. |itom| links the shared library.
* **BUILD_EXAMPLES**: OFF.

The install folder then contains the library (``lib``, on Windows the dll in ``bin``), the
headers (``include/qtadvanceddocking-qt6``) and the CMake package
(``lib/cmake/qtadvanceddocking-qt6``). For the CMake configuration of |itom| set
**qtadvanceddocking-qt6_DIR** to ``<ADS install folder>/lib/cmake/qtadvanceddocking-qt6`` or
the environment variable **QTADS_ROOT** to the install folder.

On Windows, build the *Debug* configuration in the same way, if |itom| should be built in
debug mode (the debug library has the postfix ``d``).

On Linux, ADS needs the private headers of QtGui and the development files of xcb, e.g.
on Debian or Ubuntu:

.. code-block:: bash

    sudo apt install qt6-base-private-dev libxcb1-dev
