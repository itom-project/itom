.. include:: ../include/global.inc

.. |star| unicode:: U+002A

Setup creation
**************

Responsible for Setup Releases and maintenance of the versioning system is
the [ITOM Release-Team](https://github.com/orgs/itom-project/teams/itom-release/).

Version Management in ITOM
--------------------------

ITOM version numbers are assigned and maintained via Git-Tags.
For each Release a specific GIT Tag is created with regards to
the central **itomProject** repository and it's correspondand
submodules (e.g. **itom**, **plugins** and **designerPlugins**).

Git TAG are assigned according to the principle of [semantic versioning](https://semver.org)
according to the syntax:

**v\<MAJOR\>.\<MINOR\>.\<PATCH\>[-\<IDENTIFIERS\>]**

1. \<MAJOR\> numeric value changes when a new Release is incompatible with the previous API
2. \<MINOR\> numeric value changes backward compatible functionality is added
3. \<PATCH\> numeric value changes backward compatible bug fixes are made
4. \<IDENTIFIERS\> additional string designator to highlight non-release Tags not intended
   for official releases and official distributions


CMake automatically detects the latest Tag number in a series of derived branches.
It sets the version number for the following files in the build directory:

- itom\Qitom\global.h
- itom\Qitom\version.rc
- itom\itomWidgets\global.h
- itom\SDK.h
- plugins\<PluginName>\pluginVersion.h
- designerplugins\<PluginName>\pluginVersion.h

> Note: It is possible for Developers to combine different versions of Itom, Plugins and
> Designerplugins, by checking out different sets of Git-Tags.
> This is not intended for regular releases, whereby the version number should be
> unified throughout all Repositories.

Besides this the Itom-Release team checks the manually assigned Version Number
for the Interface modules in the files **addInInterfaceVersion.h** and
**designerPluginInterfaceVersion.h**. They are not related to the Itom Versioning
system.


Create the installation packages
--------------------------------

The installation packages of all platforms are created with CMake/CPack from the build
directory of **itomProject**. The configuration is in ``install/ItomPackaging.cmake``
(included by the top level ``CMakeLists.txt``), the install step in
``install/cmake/itom_install.cmake.in``. Further details are given in ``install/README.md``.

=============================== ========================== ==============================================
Platform                        Package                    Content
=============================== ========================== ==============================================
Windows                         NSIS setup (``.exe``)      itom, Qt runtime and tools, third party DLLs,
                                                           Python of the build with the packages of
                                                           ``install/PythonRequirements``, MSVC runtime;
                                                           optional component *SDK*
Ubuntu                          ``.deb``                   itom in ``/opt/itom``, launcher
                                                           ``/usr/bin/itom``; Qt, OpenCV, Python and
                                                           numpy are package dependencies
Raspberry Pi OS, NVIDIA Jetson  ``.deb`` (arm64)           like Ubuntu
macOS                           ``.dmg`` with ``itom.app`` itom with the Qt frameworks (macdeployqt)
=============================== ========================== ==============================================

The install step does not use the ``install()`` rules of the single targets: it copies the
finished itom folder of the build (``<build>/itom``, Release files only) and adds the runtime
dependencies. This replaces the former procedure with ``start_qt_deployment.bat`` and the
InnoSetup script ``itom_setup_win64.iss`` of the build directory. The scripts
``install/build_stage.ps1`` and ``install/itom_setup.iss`` remain as an alternative way to
create an InnoSetup based Windows setup.

**Requirements**

* Windows: `NSIS <https://nsis.sourceforge.io>`_ 3.x (e.g. ``winget install NSIS.NSIS``).
  The Python wheels must be downloaded to ``install/PythonRequirements`` before:

  .. code-block:: bat

      cd [itomProject]\install\PythonRequirements
      python -m pip download --prefer-binary -r requirementsMandatory.txt

* Ubuntu, Raspberry Pi OS, Jetson: ``dpkg-dev`` and ``file`` (the dependencies of the package
  are determined with ``dpkg-shlibdeps``).
* macOS: ``macdeployqt`` of the Qt installation.

**Steps**

1. Build itom, the plugins and the designer plugins in **Release**
   (``BUILD_ITOM_CORE``, ``BUILD_ITOM_PLUGINS`` and ``BUILD_ITOM_DESIGNERPLUGINS`` set to ``ON``).
   The plugins that are built by default depend on the platform: the column of the plugin
   tables (``cmake/plugins_options.cmake`` of plugins, designerplugins and the private plugins)
   is detected automatically (Windows, macOS, Linux, Raspbian or Jetson) and can be set with the
   CMake variable ``ITOM_PLUGIN_PLATFORM``, e.g. when building in a container.
2. Optionally build the documentation according to the :ref:`build-documentation-label` section.
3. Create the package in the build directory:

   .. code-block:: bash

       cd [build]
       cpack -C Release

   The package is written to ``[build]/packages/itom-<version>-<platform>.*``. The version is
   taken from the git tag (see above).

   Without package, the installation can be done with
   ``cmake --install . --config Release --prefix <folder>``.

**Test**

``install/tests/package_smoke_test.py`` checks an installed itom (Python, numpy, plugins,
camera, plots):

.. code-block:: bash

    itom run=install/tests/package_smoke_test.py

With the environment variable ``ITOM_SMOKE_TEST_EXIT=1``, itom exits after the test with the
exit code 0 (passed) or 1.

**Silent installation (Windows)**

.. code-block:: bat

    itom-<version>-win64.exe /S [/D=C:\path\to\itom]
    "<installation>\Uninstall.exe" /S

``/D`` must be the last argument.

**Continuous integration**

The GitHub workflow ``.github/workflows/packages.yml`` of **itomProject** builds, installs and
tests the packages for Ubuntu, macOS, Raspberry Pi OS (Debian 13, arm64) and NVIDIA Jetson
(Ubuntu 22.04, arm64) on every push to the packaging branch; the packages are attached to the
workflow run as artifacts. The Windows setup is built locally. The private plugins are not
accessible from GitHub Actions and are therefore not part of these packages.
