# - itom software
# URL: http://www.uni-stuttgart.de/ito
# Copyright (C) 2020, Institut für Technische Optik (ITO),
# Universität Stuttgart, Germany
#
# This file is part of itom and its software development toolkit (SDK).
#
# itom is free software; you can redistribute it and/or modify it
# under the terms of the GNU Library General Public Licence as published by
# the Free Software Foundation; either version 2 of the Licence, or (at
# your option) any later version.
#
# itom is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU Library
# General Public Licence for more details.
#
# You should have received a copy of the GNU Library General Public License
# along with itom. If not, see <http://www.gnu.org/licenses/>.

cmake_minimum_required(VERSION 3.12...3.29)
set(target_name qitom)
project(${target_name})

message(STATUS "--------------- EXECUTABLE ${target_name} -----------------")

# include commonly used itom CMake macros (internal can only be used within the core projects)
include("../cmake/ItomBuildMacros.cmake")
include("../cmake/ItomBuildMacrosInternal.cmake")

if(BUILD_QTVERSION STREQUAL "Qt6")
    set(CMAKE_CXX_STANDARD 17)
elseif(BUILD_QTVERSION STREQUAL "Qt5")
    set(CMAKE_CXX_STANDARD 11)
endif(BUILD_QTVERSION STREQUAL "Qt6")

set(CMAKE_CXX_STANDARD_REQUIRED ON)

itom_init_cmake_policy(3.12)
itom_init_core_common_vars()

option(BUILD_WITH_PYMATLAB "Build itom with integrated python module 'matlab' to control and use Matlab within itom." OFF)
option(BUILD_WITH_HELPVIEWER "Build itom with help viewer for the itom documentation (only >= Qt 5.6.0)." ON)
option(BUILD_WITH_GIMMICKS "Build itom with gimmicks." ON)
option(CONSIDER_GIT_SVN "If ON GIT version history will be considered." ON)

set(CMAKE_MODULE_PATH
    ${CMAKE_MODULE_PATH}
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/../cmake)
set(CMAKE_INCLUDE_CURRENT_DIR ON)

if(${BUILD_WITH_HELPVIEWER})
    #HELPVIEWER is only available for Qt >= 5.6.0
    #at first, get the available Qt version
    itom_find_package_qt(ON Core)

    if (QT5_FOUND AND (Qt5_VERSION VERSION_LESS 5.6.0))
        message(WARNING "BUILD_WITH_HELPVIEWER is set to FALSE, since it is only possible for Qt >= 5.6.0")
        set(BUILD_WITH_HELPVIEWER FALSE)
    endif()
endif()

if(${BUILD_WITH_HELPVIEWER})
    #requires Qt5 and Qt5WebEngine in order to built a built-in help viewer, since QtAssistant only has a limited set of rendering options since Qt5.6.
    itom_find_package_qt(ON Core Widgets UiTools PrintSupport Network Sql Xml OpenGL Svg WebEngineWidgets Help Designer LinguistTools)

    if(Qt5WebEngineWidgets_FOUND OR Qt6WebEngineWidgets_FOUND)
        add_definitions(-DUSEHELPVIEWER -D_USEHELPVIEWER)
    else()
        message(FATAL "Your Qt installation does not provide the component WebEngineWidgets. Disable the option BUILD_WITH_HELPVIEWER in CMAKE to proceed without the integrated help viewer")
    endif()
else()
    #uses the old QtAssistant as help viewer.
    itom_find_package_qt(ON Core Widgets UiTools PrintSupport Network Sql Xml OpenGL Svg Designer LinguistTools)
endif()

# Qt Advanced Docking System (ADS, https://github.com/githubuser0xFFFF/Qt-Advanced-Docking-System),
# LGPL 2.1: docking system of the main window. It is found by its CMake package, like Qt or
# OpenCV. In itomProject it is built by the 'external' project (qtads-host). Else set
# qtadvanceddocking-qt6_DIR, CMAKE_PREFIX_PATH or the environment variable QTADS_ROOT to its
# installation directory. Supported versions: 5.1 or higher of the major version 5.
if(NOT qtadvanceddocking-qt6_DIR AND EXISTS "$ENV{QTADS_ROOT}")
    list(APPEND CMAKE_PREFIX_PATH "$ENV{QTADS_ROOT}")
endif()

find_package(qtadvanceddocking-qt6 5.1 QUIET)

if(NOT qtadvanceddocking-qt6_FOUND)
    message(FATAL_ERROR "Dependencies missing for the Qt Advanced Docking System (ADS, >= 5.1). \\
Please make sure that the CMake variable qtadvanceddocking-qt6_DIR points to the directory, \\
that contains the file qtadvanceddocking-qt6Config.cmake (<ADS install directory>/lib/cmake/qtadvanceddocking-qt6), \\
or that CMAKE_PREFIX_PATH or the environment variable QTADS_ROOT contain the install directory of ADS. \\
ADS must be built with the same Qt version as itom.")
endif()

message(STATUS "Qt Advanced Docking System ${qtadvanceddocking-qt6_VERSION} found (${qtadvanceddocking-qt6_DIR})")

# QTADS_BINARY_DIR: directory of the shared library of ADS (Windows: the dll). Like the
# directories of Qt or OpenCV, it has to be part of the PATH to run itom. It is added to
# itom.bat, itomd.bat, to the environment of the Visual Studio debugger and to the settings of
# the Google Test Adapter, and it is used by the Windows setup.
set(_qtads_location "")
get_target_property(_qtads_configs ads::qtadvanceddocking-qt6 IMPORTED_CONFIGURATIONS)

foreach(_qtads_config IN LISTS _qtads_configs)
    get_target_property(_qtads_config_location ads::qtadvanceddocking-qt6 IMPORTED_LOCATION_${_qtads_config})

    if(_qtads_config_location AND NOT _qtads_location)
        set(_qtads_location "${_qtads_config_location}")
    endif()
endforeach()

if(_qtads_location)
    get_filename_component(_qtads_binary_dir "${_qtads_location}" DIRECTORY)
else()
    # default layout of an installation of ADS: <prefix>/lib/cmake/qtadvanceddocking-qt6, <prefix>/bin
    get_filename_component(_qtads_binary_dir "${qtadvanceddocking-qt6_DIR}/../../../bin" ABSOLUTE)
endif()

set(QTADS_BINARY_DIR "${_qtads_binary_dir}" CACHE INTERNAL "Directory of the shared library of the Qt Advanced Docking System")
message(STATUS "Qt Advanced Docking System, directory of the shared library: ${QTADS_BINARY_DIR}")

# Prefer the Python installation given by Python_ROOT_DIR over a newer Python
# version found elsewhere (registry, PATH). The cmake policy version of this
# file is below 3.15, hence CMP0094 is not NEW and FindPython would search for the
# newest version in all locations (Python_FIND_STRATEGY = VERSION).
if(NOT DEFINED Python_FIND_STRATEGY)
    set(Python_FIND_STRATEGY LOCATION)
endif()

find_package(Python 3.7 REQUIRED COMPONENTS Interpreter Development NumPy)

if (${Python_VERSION} VERSION_LESS "3.5.0")
    message(FATAL_ERROR "The minimum required Python version is 3.5.0")
endif()

# Require OpenCV 3.0 or higher (supports 3.x, 4.x, and 5.0+)
find_package(OpenCV REQUIRED COMPONENTS core)

# Verify OpenCV version is 3.0 or higher
if(OpenCV_VERSION VERSION_LESS "3.0")
	message(FATAL_ERROR "OpenCV version ${OpenCV_VERSION} found, but version 3.0 or higher is required (supports 3.x, 4.x, and 5.0+)")
endif()

if(BUILD_WITH_PCL)
    include(Setup_PCL_Itom)
    if(WIN32)
        find_package(PCL 1.5.1 QUIET REQUIRED COMPONENTS common PATHS ${PCL_CMAKE_DIR} NO_DEFAULT_PATH)
    else(WIN32)
        find_package(PCL 1.5.1 QUIET REQUIRED COMPONENTS common)
    endif(WIN32)
    add_definitions(-DUSEPCL -D_USEPCL)

    # actually we need this only to configure the itom.bat including vtk, otherwise
    # eventually pcl-tools plugin will not be loaded
    find_package(VTK QUIET)
endif(BUILD_WITH_PCL)

find_package(VisualLeakDetector QUIET)
find_package(HTMLHelp)
find_package(LATEX QUIET)

# set some preprocessor directives
add_definitions(${Qt5Widgets_DEFINITIONS})
add_definitions(-DUNICODE -D_UNICODE)
add_definitions(-DITOM_CORE -DITOMSHAREDDESIGNER)

if(BUILD_WITH_PCL)
    add_definitions(-DUSEPCL -D_USEPCL)
endif()

if(BUILD_WITH_PYMATLAB)
    add_definitions(-DUSEPYMATLAB -D_USEPYMATLAB)
endif()

if(BUILD_WITH_GIMMICKS)
    add_definitions(-DUSEGIMMICKS -D_USEGIMMICKS)
endif()

# it is possible to add an optional, additional string as edition name
# of itom (e.g. in order to indicate a special combination of plugins,
# build settings etc.). This optional name is shown in both the startup
# splashscreen as well as the about dialog of itom.
set(ITOM_ADDITIONAL_EDITION_NAME "" CACHE
    STRING "Optional, additional name of this itom edition (shown in splashscreen and about dialog)")
add_definitions( "-DITOM_ADDITIONAL_EDITION_NAME=\"${ITOM_ADDITIONAL_EDITION_NAME}\"")

option(ITOM_ADDITIONAL_BUILD_DATE "Optional, additional build date and time in splashscreen" OFF)
if (ITOM_ADDITIONAL_BUILD_DATE)
    add_definitions(-DITOM_ADDITIONAL_BUILD_DATE=1)
else()
    add_definitions(-DITOM_ADDITIONAL_BUILD_DATE=0)
endif()

# check files and directories from pymatlab, if flag BUILD_WITH_PYMATLAB is set
if(BUILD_WITH_PYMATLAB)
    if(WIN32)
        set(MATLAB_ROOT_PATH
            ${MATLAB_ROOT_PATH}
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\7.0;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\7.12;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\7.14;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\8.0;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\8.1;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2015a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2015b;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2016a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2016b;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2017a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2017b;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2018a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2018b;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2019a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2019b;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2020a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2020b;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2021a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2021b;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2022a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2022b;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2023a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2023b;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2024a;MATLABROOT]"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\MathWorks\\MATLAB\\R2024b;MATLABROOT]"
        )

        if(BUILD_TARGET64)
            set(MATLAB_LIB_SUFFIXES
                "lib/win64"
                "lib/win64/microsoft"
                "extern/lib/win64"
                "extern/lib/win64/microsoft"
            )
        else()
            set(MATLAB_LIB_SUFFIXES
                "lib/win32"
                "lib/win32/microsoft"
                "extern/lib/win32"
                "extern/lib/win32/microsoft"
            )
        endif()
    else()
        set(MATLAB_LIB_SUFFIXES)
    endif()

    find_path(PYMATLAB_INCLUDE_DIR "engine.h" PATHS ${MATLAB_ROOT_PATH}/extern/include)
    if(NOT PYMATLAB_INCLUDE_DIR)
        message(FATAL_ERROR "BUILD_WITH_PYMATLAB is checked, but PYMATLAB_INCLUDE_DIR could not be found")
    endif()
else()
    set(PYMATLAB_INCLUDE_DIR "")
endif()

if(MSVC)
    # Qt disables the native wchar_t type, do it too to avoid linking issues
    # well that changed in qt5 so go back to built-in type
    if(QT5_FOUND)
        set( CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Zc:wchar_t" )
    endif()
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ../)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ../)

# First for the generic no-config case (e.g. with mingw)
set(ITOMOUTPUTDIR "../")
set( CMAKE_RUNTIME_OUTPUT_DIRECTORY ${ITOMOUTPUTDIR} )
set( CMAKE_LIBRARY_OUTPUT_DIRECTORY ${ITOMOUTPUTDIR} )
set( CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${ITOMOUTPUTDIR} )

# Second, for multi-config builds (e.g. msvc)
foreach( OUTPUTCONFIG ${CMAKE_CONFIGURATION_TYPES} )
    string( TOUPPER ${OUTPUTCONFIG} OUTPUTCONFIG )
    set( CMAKE_RUNTIME_OUTPUT_DIRECTORY_${OUTPUTCONFIG} ${ITOMOUTPUTDIR} )
    set( CMAKE_LIBRARY_OUTPUT_DIRECTORY_${OUTPUTCONFIG} ${ITOMOUTPUTDIR} )
    set( CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${OUTPUTCONFIG} ${ITOMOUTPUTDIR} )
endforeach()

include_directories(
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}/..
    ${CMAKE_CURRENT_BINARY_DIR}/python
    ${CMAKE_CURRENT_BINARY_DIR}/GeneratedFiles
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${Qt5Widgets_INCLUDE_DIRS}
    ${Qt5WebEngineWidgets_INCLUDE_DIRS}
    ${Qt5Help_INCLUDE_DIRS}
    ${Qt5Network_INCLUDE_DIRS}
    ${Qt6Widgets_INCLUDE_DIRS}
    ${Qt6WebEngineWidgets_INCLUDE_DIRS}
    ${Qt6Help_INCLUDE_DIRS}
    ${Qt6Network_INCLUDE_DIRS}
    ${Python_INCLUDE_DIRS}
    ${Python_NumPy_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
    ${PYMATLAB_INCLUDE_DIR}
    ${VISUALLEAKDETECTOR_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ../DataObject/
    ../PointCloud/
    ../AddInManager/
    ../itomWidgets
    ${CMAKE_CURRENT_BINARY_DIR}/../SDK/include
)

link_directories(
    ${CMAKE_CURRENT_BINARY_DIR}/../DataObject
    ${CMAKE_CURRENT_BINARY_DIR}/../PointCloud
    ${CMAKE_CURRENT_BINARY_DIR}/../AddInManager
    ${CMAKE_CURRENT_BINARY_DIR}/../itomWidgets
)

set(qitom_HEADERS_NOMOC
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/addInGrabber.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/addInInterface.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/helperCommon.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/sharedFunctionsQt.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/sharedStructures.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/sharedStructuresGraphics.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/sharedStructuresQt.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/sharedStructuresPrimitives.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/typeDefs.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/numeric.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/color.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../AddInManager/pluginModel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../AddInManager/addInManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../AddInManager/algoInterfaceValidator.h
)

set(qitom_HEADERS
    ${CMAKE_CURRENT_BINARY_DIR}/global.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../AddInManager/0.h   # this file must be first in list for automoc
    ${CMAKE_CURRENT_SOURCE_DIR}/main.h
    ${CMAKE_CURRENT_SOURCE_DIR}/AppManagement.h
    ${CMAKE_CURRENT_SOURCE_DIR}/mainApplication.h
    ${CMAKE_CURRENT_SOURCE_DIR}/api/apiFunctionsGraph.h
    ${CMAKE_CURRENT_SOURCE_DIR}/delegates/htmlItemDelegate.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/compatHelper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/guiHelper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/IOHelper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/charsetEncoding.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/lineEnding.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/editorFileType.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/versionHelper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helpViewer/helpViewer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helpViewer/qtHelpUrlSchemeHandler.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/qpropertyHelper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/languageServerBackend.h
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/jediLanguageServer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/languageServerManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/lspClient.h
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/zubanLspBackend.h
    ${CMAKE_CURRENT_SOURCE_DIR}/models/breakPointModel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/models/bookmarkModel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/models/outlineItem.h
    ${CMAKE_CURRENT_SOURCE_DIR}/models/itomFileSystemModel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/models/leafFilterProxyModel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/models/pipManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/models/timerModel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/models/UserModel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/designerWidgetOrganizer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/helpSystem.h
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/paletteOrganizer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/processOrganizer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/scriptEditorOrganizer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/uiOrganizer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/userInteractionWatcher.h
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/userOrganizer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/widgetWrapper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonAutoInterval.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonAlgorithms.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonCommon.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonDataObject.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonDateTime.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonEngine.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonEngineInc.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonFigure.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonFont.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonItom.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonItomMetaObject.h
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/languageServerTypes.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonJediRunner.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonLogger.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonMatlab.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonNone.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonPCL.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonPlotItem.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonProgressObserver.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonPlugins.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonProxy.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonQtConversion.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonQtSignalMapper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonRegion.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonRgba.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonShape.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonSharedPointerGuard.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonStatePublisher.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonStream.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythontParamConversion.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonUi.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonUiTimer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonWorkspace.h
    ${CMAKE_CURRENT_SOURCE_DIR}/python/qDebugStream.h
	${CMAKE_CURRENT_SOURCE_DIR}/python/pythonWrapper.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/abstractFilterDialog.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/abstractPropertyPageWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogAbout.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogCloseItom.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogEditBreakpoint.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogGoto.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogIconBrowser.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogLoadedPlugins.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogNewPluginInstance.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogOpenFileWithFilter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogOpenNewGui.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogPipManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogPipManagerInstall.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogPluginPicker.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogProperties.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogReloadModule.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogReplace.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogSaveFileWithFilter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogSelectUser.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogSnapshot.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogScriptCharsetEncoding.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogTimerManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogVariableDetail.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogVariableDetailDataObject.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/helpTreeDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/itomSpinBox.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/paramInputDialog.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/paramInputParser.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetFindWord.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetInfoBox.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleGeneral.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleLastCommand.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleWrap.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorAutoCompletion.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorAutoCodeFormat.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorCalltips.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorGeneral.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorGotoAssignment.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorDocstringGenerator.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorScripts.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorCodeCheckers.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorStyles.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropFigurePlugins.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralApplication.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralLanguage.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralPlotSettings.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralStyles.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropHelpDock.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPalettes.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPluginsAlgorithms.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPluginsActuators.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPythonGeneral.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPythonStartup.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropWorkspaceUnpack.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/abstractDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/abstractCodeEditorWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/AIManagerWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/breakPointDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/bookmarkDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/callStackDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/consoleWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/extendedDataObjectTable.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/figureWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/fileSystemDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/helpDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/itomQWidgets.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/lastCommandDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/mainWindow.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/menuOnlyForEnter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/outlineSelectorWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/scriptDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/adsDockHost.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/scriptEditorWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/scriptEditorPrinter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/shortcutAction.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/tabSwitcherWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userManagement.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userManagementEdit.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userUiDialog.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userUiWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/workspaceDockWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/workspaceWidget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../plot/AbstractDObjFigure.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../plot/AbstractDObjPCLFigure.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../plot/AbstractFigure.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../plot/AbstractItomDesignerPlugin.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../plot/AbstractNode.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/codeEditor.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/delayJobRunner.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/mode.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/textDecoration.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/codeCheckerItem.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/pyCodeFormatter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/pyCodeReferenceRenamer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/textBlockUserData.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/toolTip.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/foldDetector/foldDetector.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/foldDetector/charBasedFoldDetector.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/foldDetector/indentFoldDetector.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/managers/manager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/managers/modesManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/managers/panelsManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/managers/textDecorationsManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/autoindent.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/caretLineHighlight.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/errorLineHighlight.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/codeCellHighlight.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/lineBackgroundMarker.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/indenter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/occurrences.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/pyAutoIndent.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/symbolMatcherMode.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/pyCalltips.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/pyGotoAssignment.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/pyDocstringGenerator.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/codeCompletion.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/wordclick.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/wordHoverTooltip.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/checkerBookmarkPanel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/breakpointPanel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/foldingPanel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/lineNumber.h
	${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/globalCheckerPanel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/syntaxHighlighter/pythonSyntaxHighlighter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/syntaxHighlighter/genericSyntaxHighlighter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/syntaxHighlighter/syntaxHighlighterBase.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/syntaxHighlighter/codeEditorStyle.h
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/utils/utils.h
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/allocator.h
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/dbug.h
    ${CMAKE_CURRENT_SOURCE_DIR}/textdiff/diff.h
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/hashmap.h
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/iterator.h
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/msgno.h
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/suba.h
    ${CMAKE_CURRENT_SOURCE_DIR}/textdiff/varray.h
)

set(qitom_UI
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogAbout.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogCloseItom.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogEditBreakpoint.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogGoto.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogIconBrowser.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogLoadedPlugins.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogNewPluginInstance.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogOpenFileWithFilter.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogOpenNewGui.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogPipManager.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogPipManagerInstall.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogPluginPicker.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogReloadModule.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogReplace.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogSaveFileWithFilter.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogSelectUser.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogScriptCharsetEncoding.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogSnapshot.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogTimerManager.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogVariableDetail.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogVariableDetailDataObject.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/helpTreeDockWidget.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/paramInputDialog.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetFindWord.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetInfoBox.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleGeneral.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleGeneral.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleLastCommand.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleWrap.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorAutoCompletion.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorAutoCodeFormat.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorCalltips.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorGeneral.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorGotoAssignment.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorDocstringGenerator.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorScripts.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorCodeCheckers.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorStyles.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropFigurePlugins.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralApplication.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralLanguage.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralPlotSettings.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralStyles.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropHelpDock.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPalettes.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPluginsAlgorithms.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPluginsActuators.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPythonGeneral.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPythonStartup.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropWorkspaceUnpack.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/uiDebugViewer.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/uiMainWindow.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userManagement.ui
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userManagementEdit.ui
)

set(qitom_RCC
    ${CMAKE_CURRENT_SOURCE_DIR}/qitom.qrc
)

set(qitom_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/AppManagement.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/global.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mainApplication.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/api/apiFunctionsGraph.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/delegates/htmlItemDelegate.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/compatHelper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/guiHelper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/IOHelper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/charsetEncoding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/lineEnding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/editorFileType.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/versionHelper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helper/qpropertyHelper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helpViewer/helpViewer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helpViewer/qtHelpUrlSchemeHandler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/languageServerManager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/jediLanguageServer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/lspClient.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/languageServer/zubanLspBackend.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/models/breakPointModel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/models/bookmarkModel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/models/outlineItem.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/models/itomFileSystemModel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/models/leafFilterProxyModel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/models/pipManager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/models/timerModel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/models/UserModel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/designerWidgetOrganizer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/helpSystem.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/paletteOrganizer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/processOrganizer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/scriptEditorOrganizer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/uiOrganizer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/userInteractionWatcher.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/userOrganizer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/organizer/widgetWrapper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonAutoInterval.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonAlgorithms.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonCommon.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonDataObject.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonDateTime.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonEngine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonFigure.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonFont.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonItom.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonJediRunner.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonLogger.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonMatlab.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonPCL.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonPlotItem.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonProgressObserver.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonPlugins.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonProxy.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonQtConversion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonQtSignalMapper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonRegion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonRgba.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonShape.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonSharedPointerGuard.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonStatePublisher.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonStream.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythontParamConversion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonUi.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonUiTimer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonWorkspace.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/python/qDebugStream.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/abstractFilterDialog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogAbout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogCloseItom.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogEditBreakpoint.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogGoto.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogIconBrowser.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogLoadedPlugins.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogNewPluginInstance.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogOpenFileWithFilter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogOpenNewGui.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogPipManager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogPipManagerInstall.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogPluginPicker.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogProperties.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogReloadModule.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogReplace.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogSaveFileWithFilter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogSelectUser.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogScriptCharsetEncoding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogSnapshot.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogTimerManager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogVariableDetail.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/dialogVariableDetailDataObject.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/helpTreeDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/paramInputDialog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/paramInputParser.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetFindWord.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleGeneral.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleLastCommand.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropConsoleWrap.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorAutoCompletion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorAutoCodeFormat.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorCalltips.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorGotoAssignment.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorDocstringGenerator.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorGeneral.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorScripts.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorCodeCheckers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropEditorStyles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropFigurePlugins.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralApplication.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralLanguage.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralPlotSettings.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropGeneralStyles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropHelpDock.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPalettes.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPluginsAlgorithms.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPluginsActuators.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPythonGeneral.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropPythonStartup.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/widgetPropWorkspaceUnpack.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/abstractDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/abstractCodeEditorWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/AIManagerWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/breakPointDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/bookmarkDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/callStackDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/consoleWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/extendedDataObjectTable.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/figureWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/fileSystemDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/helpDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/itomQWidgets.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/lastCommandDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/mainWindow.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/outlineSelectorWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/scriptDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/adsDockHost.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/scriptEditorWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/scriptEditorWidget_file.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/scriptEditorPrinter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/shortcutAction.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/tabSwitcherWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userManagement.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userManagementEdit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userUiDialog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/userUiWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/workspaceDockWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets/workspaceWidget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/codeEditor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/codeEditor_paint.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/delayJobRunner.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/mode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/textDecoration.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/codeCheckerItem.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/pyCodeFormatter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/pyCodeReferenceRenamer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/textBlockUserData.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/toolTip.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/foldDetector/foldDetector.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/foldDetector/charBasedFoldDetector.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/foldDetector/indentFoldDetector.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/managers/manager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/managers/modesManager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/managers/panelsManager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/managers/textDecorationsManager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/autoindent.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/caretLineHighlight.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/errorLineHighlight.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/lineBackgroundMarker.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/codeCellHighlight.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/indenter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/occurrences.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/pyAutoIndent.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/pyDocstringGenerator.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/symbolMatcherMode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/pyCalltips.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/pyGotoAssignment.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/codeCompletion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/wordclick.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/modes/wordHoverTooltip.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/checkerBookmarkPanel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/breakpointPanel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/foldingPanel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/lineNumber.cpp
	${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/panels/globalCheckerPanel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/syntaxHighlighter/pythonSyntaxHighlighter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/syntaxHighlighter/genericSyntaxHighlighter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/syntaxHighlighter/syntaxHighlighterBase.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/syntaxHighlighter/codeEditorStyle.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/codeEditor/utils/utils.cpp
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/allocator.c
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/dbug.c
    ${CMAKE_CURRENT_SOURCE_DIR}/textdiff/diff.cpp
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/hashmap.c
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/msgno.c
    #${CMAKE_CURRENT_SOURCE_DIR}/textdiff/suba.c
    ${CMAKE_CURRENT_SOURCE_DIR}/textdiff/varray.cpp
)

if(MSVC)
    list(APPEND qitom_SOURCES ${CMAKE_CURRENT_BINARY_DIR}/version.rc)
endif()

#add filters to visual studio
itom_add_source_group(api)
itom_add_source_group(delegates)
itom_add_source_group(helper)
itom_add_source_group(languageServer)
itom_add_source_group(models)
itom_add_source_group(organizer)
itom_add_source_group(python)
itom_add_source_group(ui)
itom_add_source_group(widgets)
itom_add_source_group(helpViewer)
itom_add_source_group(codeEditor)
itom_add_source_group(codeEditor/foldDetector)
itom_add_source_group(codeEditor/managers)
itom_add_source_group(codeEditor/modes)
itom_add_source_group(codeEditor/panels)
itom_add_source_group(codeEditor/syntaxHighlighter)
itom_add_source_group(codeEditor/utils)
itom_add_source_group(textdiff)
#end add filters to visual studio


#Define Version in global.h
configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/global.h.in ${CMAKE_CURRENT_BINARY_DIR}/global.h)

if(BUILD_UNITTEST)
    # self tests, that need the whole application (start them with: qitom selftest=dock)
    set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp APPEND PROPERTY COMPILE_DEFINITIONS ITOM_SELFTEST)
    list(APPEND qitom_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/selftest/dockSelfTest.h)
    list(APPEND qitom_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/selftest/dockSelfTest.cpp)
endif()

if(APPLE)
    # Set meta data for OS X bundle
    set(MACOSX_BUNDLE TRUE)
    set(MACOSX_BUNDLE_BUNDLE_NAME "itom")
    set(MACOSX_BUNDLE_GUI_IDENTIFIER "ITO.itom")
    set(MACOSX_BUNDLE_INFO_STRING "itom - an Open Source Measurement, Automation and Evaluation Software\nhttps://github.com/itom-project")
    set(MACOSX_BUNDLE_LONG_VERSION_STRING "${ITOM_VERSION_STRING}")
    set(MACOSX_BUNDLE_SHORT_VERSION_STRING "${ITOM_VERSION_STRING}")
    set(MACOSX_BUNDLE_BUNDLE_VERSION ${ITOM_VERSION_STRING})
    set(MACOSX_BUNDLE_COPYRIGHT "GNU LGPL with itom exception. Used plugins and libraries might differ. https://itom-project.github.io/latest/docs/01_introduction/introduction.html#licensing.")

    # Setting icon for OS X
    set(target_icon itomicon.icns)
    set(target_icon_path "${CMAKE_CURRENT_SOURCE_DIR}/appicon/osx/${target_icon}")
    set(MACOSX_BUNDLE_ICON_FILE "${target_icon}")
    set_source_files_properties(${target_icon_path} PROPERTIES MACOSX_PACKAGE_LOCATION "Resources")

    # Add executable for OS X
    add_executable(${target_name}
        MACOSX_BUNDLE ${target_icon_path}
        ${qitom_SOURCES}
        ${qitom_HEADERS}
        ${qitom_UI}
        ${qitom_RCC}
        )

    # Set binary file names for OS X
    set_target_properties(${target_name}
        PROPERTIES OUTPUT_NAME itom$<$<CONFIG:Debug>:${CMAKE_DEBUG_POSTFIX}>)

    # Copy files into app bundle after build
    itom_copy_type_to_bundle_nonrec(${target_name} "${CMAKE_CURRENT_BINARY_DIR}/../" "" ".dylib")
    itom_copy_type_to_bundle_nonrec(${target_name} "${CMAKE_CURRENT_BINARY_DIR}/../" "" ".py")
	itom_copy_type_to_bundle_nonrec(${target_name} "${CMAKE_CURRENT_BINARY_DIR}/../" "" ".rcc")
    itom_copy_to_bundle(${target_name} "${CMAKE_CURRENT_BINARY_DIR}/../itom-packages" "itom-packages")
    itom_copy_to_bundle(${target_name} "${CMAKE_CURRENT_BINARY_DIR}/../plugins" "plugins")
    itom_copy_to_bundle(${target_name} "${CMAKE_CURRENT_BINARY_DIR}/../designer" "designer")
    itom_copy_to_bundle(${target_name} "${CMAKE_CURRENT_BINARY_DIR}/../help" "help")
    itom_copy_to_bundle(${target_name} "${CMAKE_CURRENT_BINARY_DIR}/../demo" "../demo")
    itom_copy_to_bundle(${target_name} "${CMAKE_CURRENT_BINARY_DIR}/../itomSettings" "itomSettings")
else(APPLE)
    # Executable for WINDOWS and LINUX
    add_executable(${target_name}
        WIN32
        ${qitom_SOURCES}
        ${qitom_HEADERS}
        ${qitom_UI}
        ${qitom_RCC}
        )

    # Set binary file names for  WINDOWS and LINUX
    set_target_properties(${target_name}
        PROPERTIES OUTPUT_NAME qitom$<$<CONFIG:Debug>:${CMAKE_DEBUG_POSTFIX}>)
endif(APPLE)



# HANDLE VERSION (FROM GIT)
unset(GIT_FOUND CACHE)
find_package(Git)

if(CONSIDER_GIT_SVN AND GIT_FOUND)
    message(STATUS "Using GIT as repository information")
    configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/pyGit2Header.py.in ${CMAKE_CURRENT_BINARY_DIR}/pyGit2Header.py )

    add_custom_target(
        ${target_name}_versionCheck
        COMMAND    ${Python_EXECUTABLE}
        "${CMAKE_CURRENT_BINARY_DIR}/pyGit2Header.py"
    )

    add_dependencies(${target_name} ${target_name}_versionCheck)
else()
    message(STATUS "Git versioning was not enabled (CONSIDER_GIT_SVN OFF) or git could not be found. Default version.h file is generated")
    message(STATUS "CONSIDER_GIT_SVN: ${CONSIDER_GIT_SVN}. GIT_FOUND: ${GIT_FOUND}. GIT_REPO_FOUND: ${GIT_REPO_FOUND}")
    file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/version_nogit.h DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
    file(REMOVE ${CMAKE_CURRENT_BINARY_DIR}/version.h)
    file(RENAME ${CMAKE_CURRENT_BINARY_DIR}/version_nogit.h ${CMAKE_CURRENT_BINARY_DIR}/version.h)
endif()
# END HANDLE VERSION

add_dependencies(${target_name} itomWidgets iconThemeBright iconThemeDark iconThemeModernBright iconThemeModernDark)

set( WINICONRES "" )

if(MSVC)
    set(CMAKE_CXX_STANDARD_LIBRARIES "user32.lib")
    if(CMAKE_CL_64)
        set( WINICONRES ${CMAKE_CURRENT_SOURCE_DIR}/appicon/windows/itomicon64.res )
    else()
        set( WINICONRES ${CMAKE_CURRENT_SOURCE_DIR}/appicon/windows/itomicon32.res )
    endif()
endif()

if(Python_LIBRARY_DEBUG AND Python_LIBRARY_RELEASE)
    set(PYTHON_LIBRARY_ITOM ${Python_LIBRARY_RELEASE})
#only debug
elseif(Python_LIBRARY_DEBUG)
    message(STATUS "Python is always linked as release version to itom, therefore indicate the release library of python")
#only release
elseif(Python_LIBRARY_RELEASE)
    set(PYTHON_LIBRARY_ITOM ${Python_LIBRARY_RELEASE})
elseif(Python_LIBRARY)
    set(PYTHON_LIBRARY_ITOM ${Python_LIBRARY})
#no library found
else()
    message(STATUS "Python could not be found")
endif()

if(BUILD_WITH_PCL)
    set(POINTCLOUD_LIBRARIES pointcloud)
    target_link_libraries(pointcloud)
else()
    set(POINTCLOUD_LIBRARIES "")
endif()

if(WIN32)
    target_link_libraries(${target_name}
        ${WINICONRES}
        ${PYTHON_LIBRARY_ITOM}
        ${OpenCV_LIBS}
        ${POINTCLOUD_LIBRARIES}
        ${VISUALLEAKDETECTOR_LIBRARIES}
        ${QT5_LIBRARIES}
        addinmanager
        itomCommonLib
        itomCommonQtLib
        dataobject
        itomWidgets
        itomCommonPlotLib
        qpropertyeditor
        itomShapeLib
        ${PYMATLAB_LIBRARIES}
        shell32)
else()
    target_link_libraries(${target_name}
        ${WINICONRES}
        ${PYTHON_LIBRARY_ITOM}
        ${OpenCV_LIBS}
        ${POINTCLOUD_LIBRARIES}
        ${VISUALLEAKDETECTOR_LIBRARIES}
        ${QT5_LIBRARIES}
        addinmanager
        itomCommonLib
        itomCommonQtLib
        dataobject
        itomWidgets
        itomCommonPlotLib
        qpropertyeditor
        itomShapeLib
        ${PYMATLAB_LIBRARIES})
endif()

# docking system of the main window
target_link_libraries(${target_name} ads::qtadvanceddocking-qt6)

if(MSVC)
    # Visual Studio: the debugger (F5) starts itom with the same PATH as itom.bat / itomd.bat,
    # such that the dlls of Qt, the Qt Advanced Docking System, OpenCV, Python, ... are found.
    set_target_properties(${target_name} PROPERTIES
        VS_DEBUGGER_ENVIRONMENT "PATH=${QT_BINARY_DIR};${QTADS_BINARY_DIR};${OpenCV_DIR}/../bin;${PCL_DIR}/../bin;${Python_ROOT_DIR};$<IF:$<CONFIG:Debug>,${Boost_LIBRARY_DIR_DEBUG},${Boost_LIBRARY_DIR_RELEASE}>;${VTK_DIR}/../../../bin;%PATH%")
endif()

if(BUILD_UNITTEST)
    # register the self tests of the docking system with ctest (only effective if
    # enable_testing() is called in a parent directory). They run in the real application.
    foreach(_selftest dock dockSession1 dockSession2)
        add_test(
            NAME qitom_selftest_${_selftest}
            COMMAND ${CMAKE_COMMAND} -E env QT_QPA_PLATFORM=offscreen $<TARGET_FILE:${target_name}> nolog selftest=${_selftest}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    endforeach()

    # they share the settings file and the second session run needs the first one
    set_tests_properties(qitom_selftest_dock qitom_selftest_dockSession1 qitom_selftest_dockSession2
        PROPERTIES RUN_SERIAL TRUE)
    set_tests_properties(qitom_selftest_dockSession1 PROPERTIES DEPENDS qitom_selftest_dock)
    set_tests_properties(qitom_selftest_dockSession2 PROPERTIES DEPENDS qitom_selftest_dockSession1)
endif()

#translation
itom_library_translation(QM_FILES
    TARGET ${target_name}
    FILES_TO_TRANSLATE
    ${qitom_SOURCES}
    ${qitom_HEADERS}
    ${qitom_HEADERS_NOMOC}
    ${qitom_UI})

foreach(_nomoc_header ${qitom_HEADERS_NOMOC})
    set_property(SOURCE ${_nomoc_header} PROPERTY SKIP_AUTOMOC ON)
endforeach()

# Qt: enable all automoc, autouic and autorcc. Autouic file will be disabled for all files that are processed manually by itom_qt_wrap_ui.
set_target_properties(${target_name} PROPERTIES AUTOMOC ON AUTORCC ON AUTOUIC ON)

# increase the stack size of the linker to avoid stack overflow errors for recursive calls
# Since stack size holds for all threads. The python thread itself gets its own.
# From Qt 5.10 on, it is possible to directly set the stack size of relevant threads,
# including the worker thread for Jedi calls. Since the stack size of the thread pool
# for Jedi cannot be changed with Qt < 5.10, the overall stack size is changed then here.
if(MSVC)
    if((NOT ${Qt5_FOUND}) OR (Qt5_VERSION VERSION_LESS 5.10.0))
        # see https://stackoverflow.com/questions/49644273/cmake-change-stack-size
        set_target_properties(${target_name} PROPERTIES LINK_FLAGS "/STACK:4000000")
    endif()

    if(QT6_FOUND)
        target_compile_options(${target_name} PUBLIC "/Zc:__cplusplus") #  "permissive-")
    endif()
endif()

itom_build_parallel_linux(${target_name})

# for backward compatibility: enum.py is a default python library from Python 3.4 on. In order to
# also support earlier versions, enum.py was also part of the itom-packages folder. However, this
# version is old and creates conflicts with newer versions required by further modern python packages.
# Therefore, enum.py was removed from itom-packages. If one uses Python 3.3 or earlier, the packages enum34
# has to be installed manually!
if(EXISTS "${CMAKE_CURRENT_BINARY_DIR}/../itom-packages/enum.py")
    message(WARNING "itom-packages/enum.py exists. This file will be deleted.")
    file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/../itom-packages/enum.py")
endif()

if(EXISTS "${CMAKE_CURRENT_BINARY_DIR}/../SDK/include/plotLegends")
    message(WARNING "SDK/include/plotLegends exists. This folder will be removed.")
    file(REMOVE_RECURSE "${CMAKE_CURRENT_BINARY_DIR}/../SDK/include/plotLegends")
endif()

if(EXISTS "${CMAKE_CURRENT_BINARY_DIR}/../designer/dataObjectTable.dll")
    message(WARNING "dataObjectTable.dll exists in designer. This file will be removed.")
    file(REMOVE_RECURSE "${CMAKE_CURRENT_BINARY_DIR}/../designer/dataObjectTable.dll")
endif()

if(EXISTS "${CMAKE_CURRENT_BINARY_DIR}/../designer/dataObjectTabled.dll")
    message(WARNING "dataObjectTabled.dll exists in designer. This file will be removed.")
    file(REMOVE_RECURSE "${CMAKE_CURRENT_BINARY_DIR}/../designer/dataObjectTabled.dll")
endif()

if(EXISTS "${CMAKE_CURRENT_BINARY_DIR}/../designer/dObMetaDataTable.dll")
    message(WARNING "dObMetaDataTable.dll exists in designer. This file will be removed.")
    file(REMOVE_RECURSE "${CMAKE_CURRENT_BINARY_DIR}/../designer/dObMetaDataTable.dll")
endif()

if(EXISTS "${CMAKE_CURRENT_BINARY_DIR}/../designer/dObMetaDataTabled.dll")
    message(WARNING "dObMetaDataTabled.dll exists in designer. This file will be removed.")
    file(REMOVE_RECURSE "${CMAKE_CURRENT_BINARY_DIR}/../designer/dObMetaDataTabled.dll")
endif()

# copy some folders and files during generate
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/../itom-packages                 DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/.. PATTERN ".svn" EXCLUDE PATTERN "__pycache__" EXCLUDE)
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/../demo                          DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/.. PATTERN ".svn" EXCLUDE PATTERN "__pycache__" EXCLUDE)
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/../itomSettings/itomDefault.ini  DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/../itomSettings)
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/../itoDebugger.py                DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/..)
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/../itoFunctions.py               DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/..)

# - copy files to itom SDK folder in binary directory as post build step (after every build)
set(COPY_SOURCES ${CMAKE_CURRENT_BINARY_DIR}/version.h)
set(COPY_DESTINATIONS ${CMAKE_CURRENT_BINARY_DIR}/../SDK/include)

#copy all qm files to the translations subfolder of the itom root directory
foreach(_qm ${QM_FILES})
    set(COPY_SOURCES ${COPY_SOURCES} ${_qm})
    set(COPY_DESTINATIONS ${COPY_DESTINATIONS} "${CMAKE_CURRENT_BINARY_DIR}/../translation")
endforeach()

itom_post_build_copy_files(${target_name} COPY_SOURCES COPY_DESTINATIONS)

file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../common/addInInterfaceVersion.h ITOM_VERSION_TMP REGEX "^.*#define ITOM_ADDININTERFACE_MAJOR [0-9]+$")
if(ITOM_VERSION_TMP)
    string(REGEX REPLACE "^.*#define ITOM_ADDININTERFACE_MAJOR ([0-9]+)$" "\\1" ITOM_ADDININTERFACE_VERSION_MAJOR ${ITOM_VERSION_TMP})
else(ITOM_VERSION_TMP)
    message(WARNING "#define ITOM_ADDININTERFACE_MAJOR in addInInterfaceVersion.h missing. Can not detect version of itom SDK")
    set(ITOM_ADDININTERFACE_VERSION_MAJOR "?")
endif(ITOM_VERSION_TMP)

file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../common/addInInterfaceVersion.h ITOM_VERSION_TMP REGEX "^.*#define ITOM_ADDININTERFACE_MINOR [0-9]+$")
if(ITOM_VERSION_TMP)
    string(REGEX REPLACE "^.*#define ITOM_ADDININTERFACE_MINOR ([0-9]+)$" "\\1" ITOM_ADDININTERFACE_VERSION_MINOR ${ITOM_VERSION_TMP})
else(ITOM_VERSION_TMP)
    message(WARNING "#define ITOM_ADDININTERFACE_MINOR in addInInterfaceVersion.h missing. Can not detect version of itom SDK")
    set(ITOM_ADDININTERFACE_VERSION_MINOR "?")
endif(ITOM_VERSION_TMP)

file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../common/addInInterfaceVersion.h ITOM_VERSION_TMP REGEX "^.*#define ITOM_ADDININTERFACE_PATCH [0-9]+$")
if(ITOM_VERSION_TMP)
    string(REGEX REPLACE "^.*#define ITOM_ADDININTERFACE_PATCH ([0-9]+)$" "\\1" ITOM_ADDININTERFACE_VERSION_PATCH ${ITOM_VERSION_TMP})
else(ITOM_VERSION_TMP)
    message(WARNING "#define ITOM_ADDININTERFACE_PATCH in addInInterfaceVersion.h missing. Can not detect version of itom SDK")
    set(ITOM_ADDININTERFACE_VERSION_PATCH "?")
endif(ITOM_VERSION_TMP)

set(ITOM_VERSION_STRING_WITH_API "ito.AddIn.InterfaceBase/${ITOM_ADDININTERFACE_VERSION_MAJOR}.${ITOM_ADDININTERFACE_VERSION_MINOR}.${ITOM_ADDININTERFACE_VERSION_PATCH}")

#find designer plugin interface version from plot/designerPluginInterfaceVersion.h
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../plot/designerPluginInterfaceVersion.h DesignerPluginInterfaceVersionFull LIMIT_COUNT 1 REGEX "^#define ITOM_DESIGNERPLUGININTERFACE_VERSION_STR.*$")
string(REGEX MATCH "([0-9]+),([0-9]+),([0-9]+)" DESIGNER_PLUGIN_INTERFACE_VERSION ${DesignerPluginInterfaceVersionFull}) #searches for Number.Number.Number[.Number] in DesignerPluginInterfaceVersionFull
string(REPLACE "," "." DESIGNER_PLUGIN_INTERFACE_VERSION ${DESIGNER_PLUGIN_INTERFACE_VERSION})

configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/itom_sdk.h.in ${CMAKE_CURRENT_BINARY_DIR}/../SDK/include/itom_sdk.h)
configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/../pluginMetaData.json.in ${CMAKE_CURRENT_BINARY_DIR}/../SDK/include/pluginMetaData.json )

file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/../translation )
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/../lib )
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/python)

if(ITOM_BUILD_PACKAGE)
    set(Python_Itom_Build_Dir "./python3" )
    configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonBuildDir.h.in ${CMAKE_CURRENT_BINARY_DIR}/python/pythonBuildDir.h)
else(ITOM_BUILD_PACKAGE)
    cmake_path(GET Python_EXECUTABLE PARENT_PATH Python_Itom_Build_Dir)
    configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/python/pythonBuildDir.h.in ${CMAKE_CURRENT_BINARY_DIR}/python/pythonBuildDir.h)
endif(ITOM_BUILD_PACKAGE)

#ADD symbols/lib directory in application directory where pdb files will be loaded for debugging (MSVC only)
if(MSVC)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/../symbols/dll )
endif()

#ADD a batch file for itom-release
if(MSVC)
    # Directory of the OpenCV DLLs for itom.bat / itomd.bat: taken from the location
    # of opencv_core, since it depends on the OpenCV version (OpenCV 4: next to the
    # config in x64/vcNN; OpenCV 5: config in lib/cmake/opencv5, DLLs in x64/vcNN/bin).
    set(ITOM_OPENCV_BIN_DIR "${OpenCV_DIR}/../bin")
    if(TARGET opencv_core)
        get_target_property(_itom_opencv_core_dll opencv_core IMPORTED_LOCATION_RELEASE)
        if(_itom_opencv_core_dll)
            get_filename_component(ITOM_OPENCV_BIN_DIR "${_itom_opencv_core_dll}" DIRECTORY)
        endif()
        unset(_itom_opencv_core_dll)
    endif()

    # PATH of itom.bat / itomd.bat (ITOM_LAUNCHER_PATH_RELEASE / _DEBUG):
    # - ENABLE_ITOM_EXTERNAL: all directories of the external installation of this
    #   platform (EXTERNAL_INSTALL_PREFIX = itomProject/3rdParty/<platform>, with the
    #   externals in <name>-<version>) that contain
    #   DLLs, i.e. also the runtime dependencies of PCL (Boost, lz4 of FLANN, qhull,
    #   libusb), VTK, GLEW, GenICam, ...
    # - otherwise: the directories of the individual dependencies as before
    #   (incl. the Qt Advanced Docking System, QTADS_BINARY_DIR).
    set(ITOM_LAUNCHER_PATH_RELEASE "${QT_BINARY_DIR};${QTADS_BINARY_DIR};${ITOM_OPENCV_BIN_DIR};${PCL_DIR}/../bin;${Python_ROOT_DIR};${Boost_LIBRARY_DIR_RELEASE};${VTK_DIR}/../../../bin")
    set(ITOM_LAUNCHER_PATH_DEBUG "${QT_BINARY_DIR};${QTADS_BINARY_DIR};${ITOM_OPENCV_BIN_DIR};${PCL_DIR}/../bin;${Python_ROOT_DIR};${Boost_LIBRARY_DIR_DEBUG};${VTK_DIR}/../../../bin")
    if(ENABLE_ITOM_EXTERNAL)
        set(_itom_external_install "${EXTERNAL_INSTALL_PREFIX}")
        if(EXTERNAL_INSTALL_PREFIX AND IS_DIRECTORY "${_itom_external_install}")
            # <pkg>/*.dll (Python), <pkg>/bin, <pkg>/lib (Boost), <pkg>/x64/vcNN/bin (OpenCV),
            # <pkg>/bin/<platform> (GenICam); vcpkg is only used to build FLANN (its lz4.dll
            # is copied into the FLANN installation).
            file(GLOB _itom_external_dlls
                "${_itom_external_install}/*/*.dll"
                "${_itom_external_install}/*/bin/*.dll"
                "${_itom_external_install}/*/lib/*.dll"
                "${_itom_external_install}/*/x64/*/bin/*.dll"
                "${_itom_external_install}/*/bin/*/*.dll")
            set(_itom_external_dirs "")
            foreach(_dll IN LISTS _itom_external_dlls)
                get_filename_component(_dir "${_dll}" DIRECTORY)
                if(NOT _dir MATCHES "/vcpkg-")
                    list(APPEND _itom_external_dirs "${_dir}")
                endif()
            endforeach()
            list(REMOVE_DUPLICATES _itom_external_dirs)
            list(SORT _itom_external_dirs)
            if(_itom_external_dirs)
                set(ITOM_LAUNCHER_PATH_RELEASE "${_itom_external_dirs}")
                set(ITOM_LAUNCHER_PATH_DEBUG "${_itom_external_dirs}")
            endif()
            unset(_itom_external_dlls)
            unset(_itom_external_dirs)
            unset(_dll)
            unset(_dir)
        else()
            message(WARNING "itom.bat: external installation directory not found (${_itom_external_install}); using the individual dependency directories.")
        endif()
        unset(_itom_external_install)
    endif()

    configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/../itom.bat.in ${CMAKE_CURRENT_BINARY_DIR}/../itom.bat )
    configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/../itomd.bat.in ${CMAKE_CURRENT_BINARY_DIR}/../itomd.bat )

    # configuration file for the Google Test Adapter as Visual Studio Extension
    configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/../itom.gta.runsettings.in ${CMAKE_CURRENT_BINARY_DIR}/../itom.gta.runsettings )
endif()

#Configure a RC file for MS visual studio to add version information in explorer to exe file
if(MSVC)
    message(STATUS "Using rc-File for version information under windows")
    configure_file( ${CMAKE_CURRENT_SOURCE_DIR}/version.rc.in ${CMAKE_CURRENT_BINARY_DIR}/version.rc )
endif()

# Copying scripts for OS X build process
if(APPLE)
    file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/../osx_install_dependencies.sh DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/..)
endif(APPLE)
