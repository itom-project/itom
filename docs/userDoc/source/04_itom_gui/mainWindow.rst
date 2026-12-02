.. include:: ../include/global.inc

.. _gui-mainwindow:

Main Window
****************

During the startup of |itom| a splash screen shows the current state of the load process. After having finished, the |itom| main window appears like in the following screenshot:

.. figure:: images/iTOM.PNG
    :scale: 100%
    :align: center

The appearance of the application after its start may vary with respect to the depicted screenshot, since the current position, size and visibility of many toolboxes and other components of the overall graphical user interface as stored in the settings at shutdown. They are reloaded at the next startup.

In general, the GUI consists of a command line widget (console_) in the center and several toolboxes_ that can be
arbitrarily positioned as well as moved out of the main window itself (floated state). The toolboxes provide access
to many main functionalities of |itom|. Additionally, every opened hardware plugin may provide its own toolbox, that
can also be docked into |itom|'s main window.

Further functionalities of |itom| are reached by the menu or the toolbars. It is possible to add further user defined
menus and toolbars using the python scripting language (see :ref:`toolbar-start`).

To support high dpi screens, |itom| enables |Qt| automatic scaling.

.. seealso::

    https://doc.qt.io/qt-5/highdpi.html

    https://www.qt.io/blog/2016/01/26/high-dpi-support-in-qt-5-6


.. _console:

Command Line
========================

The command line in the center of the main window allows executing single or multi-line python commands. Additionally
all messages, warnings and errors coming from python method calls or |itom| itself are printed in the command line
widget. Errors are highlighted with a red background:

.. figure:: images/consoleError.png
    :scale: 100%
    :align: center

Usually, the last line of the command line shows the ">>" sign, that indicates that the console is ready for a new
input. You can either write a single python command and press the return key in order to execute it or you can write
multiline commands. In order to create a new line for this, press the Shift + Return (smooth line break). After the
final command simply press the return key such that the whole command block is executed.

.. figure:: images/consoleMultiLine.png
    :scale: 100%
    :align: center

The current line or code-block that is executed is highlighted with a yellow background. For multi-line commands,
|itom| parses the whole command block and divides it into logical blocks, such that the highlighted background
switches from one block to the other one.

In the command line you can use every python command. For inputs you can either use the :py:meth:`input` method or
consider using the input dialog mechanism of |itom| (see :ref:`msgInputBoxes`). Additionally you can use one of
the following keywords in order to clear the command line::

    clc
    clear

To clear the command line from an ordinary script, use the command :py:meth:`itom.clc`.

Instead of typing all commands in the console, write your entire python scripts in the :doc:`editor`.

Usually, the command line automatically scrolls to the last line. However, if you use the mouse wheel during a
script execution in order to navigate to a certain line in the command line, the auto-scroll option will be disabled
until the command line is cleared again.

Main menus and toolbars
========================

This is an overview about the menu structure of itom

+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
| **Structure**                                                                                                                                       |
+============+====================+======================+============================================================================================+
| **File**   | New Script         | |mainnew| Ctrl+N     | Opens a new Python script in the :doc:`editor`                                             |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Open File          | |mainopen| Ctrl+O    | Opens a saved Python script in the :doc:`editor`                                           |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Properties...      |                      | property dialog for important settings of itom                                             |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | User Management... |                      | organizing the user dependent appearance of itom                                           |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Loaded plugins...  |                      | opens dialog to see the load status of all plugins                                         |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Exit               |                      | terminates and quits itom                                                                  |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
| **View**   | Toolboxes          |                      | In the submenu you can toggle the visibility of all toolbars and -boxes                    |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
| **Script** | stop               | Shift+F10            | Stop currently running python code                                                         |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | continue           | F6                   | Run till end or next break point                                                           |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Step               | F11                  | Step into call or if not possible make a stepover                                          |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Step over          | F10                  | Step to next call in the current function                                                  |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Step out           | Shift+F11            | Go on with code till next method call outside current function                             |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Run ... debug      | |debugOn|            | If toggled python methods triggered by user interfaces is executed in debug.               |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Reload modules     |                      | :ref:`Reload imported python packages <script-language-reload-modules>` (e.g. import numpy)|
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Timer Manager...   |                      | :ref:`timer manager <gui-timermanager>` to list, stop or restart timer instances           |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Package Manager... |                      | :ref:`python package manager <gui-pipmanager>` to install python packages                  |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
| **Help**   | Assistant          | |mainhelp| F1        | Opens this documentation                                                                   |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | About Qt           |                      | Information about Qt                                                                       |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | About Itom         |                      | Information about your current itom-Version                                                |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
|            | Copy Log           |                      | Copy the log files to a given directory                                                    |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+
| **Tools**  | UI Designer        | |mainqtdesigner|     | Opens the Qt Designer (see :ref:`qtdesigner`)                                              |
+------------+--------------------+----------------------+--------------------------------------------------------------------------------------------+

.. |mainsymbols| image:: images/mainsymbols.PNG
.. |mainnew| image:: images/mainnew.PNG
.. |mainopen| image:: images/mainopen.PNG
.. |mainqtdesigner| image:: images/mainqtdesigner.PNG
.. |mainhelp| image:: images/mainhelp.PNG
.. |debugOn| image:: images/pythonDebug.png

All the actions mentioned in the table above are accessible by either the menu of |itom| or some of them are also available in some main toolbars that come with |itom|.

Toolboxes
========================

Content:

.. toctree::
   :maxdepth: 1

   workspace
   plugins
   filesystem
   breakpoints
   bookmarks
   commandHistory
   callStack

The core application of |itom| already comes with a set of different toolboxes. Additionally, many plugins provide the
possibility to open a toolbox for every opened hardware instance, like actuators or cameras. These toolboxes are then
also inserted into the main window of |itom|. All toolboxes are part of the docking system of the main window
(see :ref:`gui-docking`): they can be docked at any side, grouped as tabs or be floating windows.

All available toolboxes are listed in the menu **View >> Toolboxes**, where hidden toolboxes can be shown again.
Additionally, a right click to any place in the toolbar opens the following context menu where the first items also access
the loaded toolboxes. The items after the separator correspond to the toolbars, such that they can be hidden or shown:

.. figure:: images/toolboxmenu.PNG
    :scale: 100%
    :align: center

The following main toolbars are available:

- :doc:`workspace` shows the global and local workspaces of Python.
- :doc:`plugins` shows all loaded plugins including opened instances.
- :doc:`filesystem` gives you access to the file system of your harddrive.
- :doc:`breakpoints` shows all breakpoints added to Python scripts.
- :doc:`callStack` shows the callstack when the Python script execution stops at a breakpoint.
- :doc:`bookmarks` shows all bookmarks added to any Python scripts.


.. _gui-docking:

Docking system
==============

The console, the toolboxes, the script editors (see :ref:`gui-editor`) and docked figures are arranged by one docking
system. It is based on the `Qt Advanced Docking System <https://github.com/githubuser0xFFFF/Qt-Advanced-Docking-System>`_.
The console is the fixed center of the main window: it has no title bar and cannot be moved or closed.

Every other window is a *dock window*:

* **Title bar:** the title bar above a dock window shows the title of the window. It contains a menu with all windows
  of this group, a button to detach the group as floating window and a close button.
* **Tabs:** several dock windows can share the same place. Then, they form a group and a tab bar is shown below the
  windows. Click a tab to show its window. A group with only one window has no tab bar.
* **Moving a window:** drag a tab to move one window, or drag the title bar to move the entire group. While dragging,
  drop markers appear above the main window and above the dock window under the mouse cursor. Release the mouse above
  a marker to dock the window at this side, or above the center marker to add it as tab to this group. The new
  position is highlighted.
* **Floating windows:** release a dragged window outside of the drop markers, or click the detach button of the title bar,
  to get a floating window. Floating windows can contain several dock windows, too, and can be docked again by dragging
  their title bar onto a drop marker.
* **Resizing:** drag the border between two dock windows. A new dock window shares the space equally with its neighbors.
* **Closing:** the close button of a toolbox only hides it. It can be shown again by the menu **View >> Toolboxes**.
  The close button of a script closes the script (see :ref:`gui-editor`).

Toolboxes are docked at the left and right side of the console by default. Scripts and docked figures are opened as tabs
of one group above the console. Scripts, figures and toolboxes can be mixed in any way.

A figure window and the help viewer have a docking system of their own, that works in the same way: the toolboxes
of the plots (e.g. *Properties*) are arranged around the plots of the figure, the toolboxes *content*, *index* and
*search* around the page of the help viewer. These toolboxes cannot be moved to the main window.

The layout (positions, sizes and visibility of the dock windows) is saved, when |itom| is closed, and is restored at the
next start. The menu **View >> Reset Layout** restores the default layout: all built-in toolboxes are docked at their
default positions and all scripts and docked figures are put into one group above the console.

Figures have an additional mode: the button *undock* of the toolbar of a figure turns it into an independent window with
its own menu and toolbars, the button *dock* puts it back into the docking system (see :doc:`../05_plots/plotOverview`).
