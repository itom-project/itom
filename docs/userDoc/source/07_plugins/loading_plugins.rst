.. include:: /include/global.inc

.. _plugins-loading:

Loading plugins
**************************************

itom plugins are dynamically linked libraries (Windows: DLL files, Linux: SO files), based on the Qt plugin
mechanism (see :ref:`the plugin programming section <plugins-dev>` of this documentation for more information).

At startup of |itom|, the subdirectory **plugins** of the |itom| root directory is recursively scanned for all
available library files. Usually the folder structure of the **plugins** directory is like the following example
(Windows):

.. figure:: images/folderStructure.png
    :scale: 100%
    :align: center

Usually, each plugin project automatically creates a subfolder in the **plugins** base directory. This subfolder
then contains optional translation, documentation or sample files as well as at least one library (DLL). Usually
libraries with the file suffix **d.dll** correspond to debug built versions of the libraries and *dll* files
without the suffix *d* are the release versions. Of course, the debug versions are usually not contained in
default versions of |itom|.

Plugins can also be loaded from further directories outside of the |itom| root directory, see the section
:ref:`plugins-search-paths` below.

When |itom| detects any kind of library in any subfolder of a **plugins** directory, it is tested with
respect to different rules, before it is accepted as |itom| plugin and loaded.

All plugins of |itom| can make use of commonly used libraries of |itom|, located in the SDK subfolder of the
|itom| root directory. Plugins can only be successfully loaded by |itom|, if they where compiled with binary
compatible versions of all common libraries (e.g. dataObject, commonLib, commonLibQt...) than the current version
of |itom|. To ensure this, the major interface to all plugins, denoted as **ito::AddInInterface**, is eqipped
with a version number, following the scheme of semantic versioning (semver.org). Hence, a core developer of
|itom| has to increment the major version number of this interface (see file **addInInterfaceVersion.h**)
if at least one of the commonly used libraries are changed in a binary-incompatible way. If methods are
added to one of these libraries, the minor version number of the add-in interface has to be incremented...

At the startup of |itom|, the application recursively scans the **plugins** folder(s) and looks for any *DLL*-file on
Windows machines or *so*-file on a Linux operating system. Then each DLL is tried to be loaded using the plugin
system provided by the |Qt|-framework. The *DLL* can successfully be loaded if the following prerequisites are fulfilled:

* The plugin is a release version if |itom| is started in release mode OR
* The plugin is a debug version (this can for example be seen if the DLL-name ends with *...d.dll*) if |itom| is started in debug mode
* The plugin is compiled using the same major and minor version of |Qt| than |itom|
  (it is possible to load a plugin compiled with |Qt| 5.9.6 with |itom| compiled with 5.9.3)
* The plugin is compiled with the same compiler and the same bitness level (x86/x64) than |itom| (e.g. MSVC 2015, x64)
* If the plugin is dependent on other shared libraries which are not linked using a delay-load mechanism, the plugin
  can only be loaded if every necessary shared library can be found and successfully be loaded. If the dependency
  could not be loaded, the plugin-load fails with an error message *module could not be loaded*.
* The remarks contained in the plugin with respect to a minimum and maximum version number of |itom| must correspond
  to the version number of your |itom|
* The add-in interface number, that was used to compile a plugin, has to be compatible to the current add-in interface
  number of |itom|. The compatibility is given if the major part of the version number is equal and if the minor
  version number of the plugin is greater or equal than the minor number, contained in |itom|.

Finally, every successfully loaded plugin is included in the :ref:`plugins toolbox <gui-plugins>` of |itom|.

.. note::

    The version number of the add-in interface has nothing to do with the version number of |itom|. This
    add-in interface version number is contained in the file **common/addInInterfaceVersion.h** and can also
    be seen in the property dialog of any plugin library (under Windows).

The load status of all plugins can be seen in the **loaded plugins** dialog of |itom| (menu **file >> loaded plugins...**):

.. figure:: images/loadStatusOfPlugins.png
    :scale: 100%
    :align: center

In this dialog, you can see all detected libraries including their load status. Whenever a plugin could not be loaded,
expand the major entry and click the subentry. Then you can read the full error message below the tree view.

Here is a list of common error messages in this dialog:

1. **Could not load library '...': Module could not be loaded**: It is likely, that the plugin library depends on further
   3rd party libraries, which could not be detected (in the itom root directory, in the subdirectory **lib** (also of
   the additional :ref:`plugin search paths <plugins-search-paths>`) or in any paths, contained in the PATH environment variable of the operating system). Under Windows, it is recommended to
   use the *dependency walker* tool to check the dependencies of the corresponding plugin library.
2. **AddIn '...' fits to the obsolete interface 3.3.2. The AddIn interface of this version of 'itom' is 4.0.0.**: This
   indicates that the plugin is compiled with an older version of the itom SDK. Please re-compile the plugin with the
   current version of the SDK.
3. **AddIn '...' fits to a new addIn-interface, which is not supported by this version of itom.
   The AddIn interface of this version of 'itom' is 4.0.0.**: The plugin is likely to be compiled with a newer version
   of the itom SDK than used by this version of |itom|.
4. **The plugin '...' uses an incompatible Qt library**: The plugin has been compiled with an incompatible version of
   Qt, also with respect to the release / debug match between itom and its plugins.
5. **The file '...' is not a valid Qt plugin.**: This library is no Qt / itom plugin at all. Maybe it is a 3rd party
   library, used by any other plugin.
6. **AddIn '...' does not fit to the general interface AddInInterfaceBase**: This library seems to be a Qt library,
   but does not implement the required interface of |itom| plugins (*ito.AddIn.InterfaceBase/major-version-number*).

Please note that the loaded plugins dialog also displays the load status of additional designer plugins
(located in the subfolder *designer* of |itom| and of the additional plugin search paths). These designer plugins contain plots or additional widgets, that
can be included in user defined GUIs of |itom|. They follow another interface system. For more information see
:ref:`PlotsAndFigures` or :ref:`listCustomDesignerWidgets`.

.. _plugins-search-paths:

Additional plugin search paths
==============================

.. versionadded:: 5.0.0

Plugins and designer plugins do not have to be copied into the |itom| root directory. Further directories can be
added, for instance for plugins that are distributed separately or for the output directory of an own plugin project:

1. Open the menu **File >> Properties...** and select the page **Plugins >> Search Paths**
   (see :ref:`gui-propertydialog-plugin-search-paths`).
2. Click **Add Path** and select the directory, that **contains** the subfolders **plugins**, **designer** or
   **lib** (not the subfolder **plugins** itself).
3. Close the dialog with **OK** and restart |itom|.

An additional directory has the same structure as the |itom| root directory. Every subfolder is optional:

.. code-block:: none

    D:/myItomPlugins
        plugins
            MyGrabber
                MyGrabber.dll
                docs
                translation
        designer
            myPlot.dll
        lib
            cameraSdk.dll

* **plugins** is recursively scanned for hardware and algorithm plugins. Their documentation is also considered by
  the plugin help viewer.
* **designer** is scanned for plots and other widgets. If the Qt Designer is started from |itom|, it obtains these
  widgets, too.
* **lib** contains 3rd party libraries, that are required by the plugins.

The |itom| root directory is always scanned first, followed by the additional directories in the order of the list.
If several directories contain a plugin with the same filename, only the first one is loaded. A directory that does
not exist is skipped with a warning at the startup of |itom|.

If |itom| is started from the build directory of **itomProject**, the plugins and designer plugins of the same
build are found automatically. They are not copied into the |itom| directory, but stay in their own directories
(e.g. **<build>/plugins/install** and **<build>/designerplugins/install**, not on macOS). CMake lists these directories
in the file **pluginSearchPaths.txt** next to the |itom| executable. They are displayed in gray in the property dialog
and are scanned before the directories of the user. The setup of |itom| still contains all plugins in the |itom| root
directory.

All prerequisites, listed above, also hold for these plugins. Use different directories for release and debug
versions and only add the one, that fits to the started version of |itom|.

The paths are stored in the settings file (**itom.ini**) of the current user. They can also be defined there
directly, for example to prepare a common configuration. Relative paths refer to the directory of the |itom|
executable:

.. code-block:: ini

    [Plugins]
    searchPaths\1\path=D:/myItomPlugins
    searchPaths\2\path=../sharedPlugins
    searchPaths\size=2
