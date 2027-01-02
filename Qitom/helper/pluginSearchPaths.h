/* ********************************************************************
    itom software
    URL: http://www.uni-stuttgart.de/ito
    Copyright (C) 2020, Institut für Technische Optik (ITO),
    Universität Stuttgart, Germany

    This file is part of itom.

    itom is free software; you can redistribute it and/or modify it
    under the terms of the GNU Library General Public Licence as published by
    the Free Software Foundation; either version 2 of the Licence, or (at
    your option) any later version.

    itom is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU Library
    General Public Licence for more details.

    You should have received a copy of the GNU Library General Public License
    along with itom. If not, see <http://www.gnu.org/licenses/>.
*********************************************************************** */

#ifndef PLUGINSEARCHPATHS_H
#define PLUGINSEARCHPATHS_H

#include <qprocess.h>
#include <qstringlist.h>

namespace ito
{

//! Additional search paths for plugins and designer plugins
/*!
    itom loads its plugins from the sub-folders 'plugins' and 'designer' of its application
    directory. The user can define additional search paths (property dialog, section Plugins).
    Each search path is a folder with the same structure as the application directory:

    - plugins: hardware and algorithm plugins (one sub-folder per plugin)
    - designer: designer plugins
    - lib: 3rd party libraries, required by the plugins

    All sub-folders are optional.

    If itom is started from the build directory, the plugins and designer plugins of the same
    build are located in further folders. These folders are listed in the file
    'pluginSearchPaths.txt' in the application directory (created by CMake of itomProject, not
    part of an installed itom) and are searched before the paths of the user.
*/
class PluginSearchPaths
{
public:
    //! returns the folders of 'pluginSearchPaths.txt' (empty, if the file does not exist)
    static QStringList buildPaths();

    //! returns the search paths as they are saved in the settings file
    static QStringList readSettings();

    //! saves the given search paths in the settings file
    static void writeSettings(const QStringList& paths);

    //! returns all existing search paths of this session (without the application directory)
    static QStringList paths();

    //! returns the existing sub-folders with the given name of all search paths
    static QStringList subfolders(const QString& name);

    //! reads the build paths and the search paths from the settings and extends the environment of this process
    /*!
        The lib and designer folders are appended to the PATH environment variable and the search
        paths are added to the library paths of Qt (such that QUiLoader finds the designer
        plugins). To be called once at startup, before any plugin is loaded.

        \return search paths of the settings, that do not exist
    */
    static QStringList initialize();

    //! sets the variables of the environment, that are required to start Qt Designer
    static void prepareDesignerEnvironment(QProcessEnvironment& env);

private:
    static QStringList m_paths;
};

} // end namespace ito

#endif
