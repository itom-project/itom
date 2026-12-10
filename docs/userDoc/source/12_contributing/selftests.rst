.. include:: ../include/global.inc

.. _contributing-selftests:

Self tests of the application
*****************************

Most parts of |itom| are tested by the unittests in the folder ``itom_unittests`` (GoogleTest).
Some code however depends on the main window, the script editor organizer and the Python
engine and cannot be linked into an own test executable. This code is tested by *self tests*,
that run in the real application.

Self tests are only compiled, if |itom| is built with the CMake option ``BUILD_UNITTEST``.
They are started by an argument of the executable and need no display, if the Qt platform
plugin ``offscreen`` is used:

.. code-block:: bash

    export QT_QPA_PLATFORM=offscreen      # Windows: set QT_QPA_PLATFORM=offscreen
    qitom nolog selftest=dock
    qitom nolog selftest=dockSession1
    qitom nolog selftest=dockSession2

Every self test prints one line per test case (``[PASS]``, ``[FAIL]`` or ``[SKIP]``) and a
summary, and then quits |itom|. The exit code is the number of failed test cases. The optional
argument ``selftestLog=<file>`` writes the report to a file in addition.

.. note::

    The self tests use the settings file of the application. Start them without open
    scripts from the last session, else they stop with a failed test case.

Docking system
==============

The self tests of the docking system of the main window (see :ref:`gui-docking`) are
implemented in ``Qitom/selftest/dockSelfTest.cpp``:

``selftest=dock``
    New scripts, moving a script to the sides of the document area, splitting, activating a
    hidden tab, closing, a file that is dropped onto a script, a dock widget of a plugin or
    user interface (add, hide, show by its view action, remove), the view actions of the
    toolboxes, *Reset Layout*, the minimum width of a script window, equal sizes of new
    neighbors and saving and restoring the layout.

``selftest=dockSession1`` and ``selftest=dockSession2``
    These two runs belong together and have to be started one after the other. The first run
    opens three scripts, arranges them and closes |itom| like a user does. The second run
    checks, that the scripts are restored in their own tabs at the same positions.

The tests call the same functions as the mouse operations do, but they do not simulate mouse
drags. Dragging dock windows with the mouse has to be tested manually.

The self tests are also registered as ctest tests (``qitom_selftest_dock``,
``qitom_selftest_dockSession1``, ``qitom_selftest_dockSession2``), if ``enable_testing()`` is
called by the top level CMake project.

The GitHub workflow ``.github/workflows/tests.yml`` builds |itom| on Linux and runs the three
self tests in its job ``docking-selftests``. A failed check fails the workflow.

Add a new test case as a private method ``test...`` of ``DockSelfTest``, call it in
``DockSelfTest::runDockTests`` and report the results with ``check(name, condition, details)``.
