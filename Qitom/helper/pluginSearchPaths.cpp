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

#include "pluginSearchPaths.h"

#include "../AppManagement.h"

#include <qcoreapplication.h>
#include <qdir.h>
#include <qfile.h>
#include <qsettings.h>

namespace ito
{

QStringList PluginSearchPaths::m_paths;

//-------------------------------------------------------------------------------------
/*static*/ QStringList PluginSearchPaths::buildPaths()
{
    QStringList paths;
    QFile file(QDir(QCoreApplication::applicationDirPath()).filePath("pluginSearchPaths.txt"));

    if (file.open(QIODevice::ReadOnly | QIODevice::Text))
    {
        foreach (const QString& line, QString::fromUtf8(file.readAll()).split('\n'))
        {
            if (!line.trimmed().isEmpty())
            {
                paths.append(line.trimmed());
            }
        }
    }

    return paths;
}

//-------------------------------------------------------------------------------------
/*static*/ QStringList PluginSearchPaths::readSettings()
{
    QStringList paths;
    QSettings settings(AppManagement::getSettingsFile(), QSettings::IniFormat);
    settings.beginGroup("Plugins");
    int size = settings.beginReadArray("searchPaths");

    for (int i = 0; i < size; ++i)
    {
        settings.setArrayIndex(i);
        QString path = settings.value("path", "").toString().trimmed();

        if (!path.isEmpty())
        {
            paths.append(path);
        }
    }

    settings.endArray();
    settings.endGroup();
    return paths;
}

//-------------------------------------------------------------------------------------
/*static*/ void PluginSearchPaths::writeSettings(const QStringList& paths)
{
    QSettings settings(AppManagement::getSettingsFile(), QSettings::IniFormat);
    settings.beginGroup("Plugins");
    settings.remove("searchPaths");
    settings.beginWriteArray("searchPaths", paths.size());

    for (int i = 0; i < paths.size(); ++i)
    {
        settings.setArrayIndex(i);
        settings.setValue("path", paths[i]);
    }

    settings.endArray();
    settings.endGroup();
}

//-------------------------------------------------------------------------------------
/*static*/ QStringList PluginSearchPaths::paths()
{
    return m_paths;
}

//-------------------------------------------------------------------------------------
/*static*/ QStringList PluginSearchPaths::subfolders(const QString& name)
{
    QStringList folders;

    foreach (const QString& path, m_paths)
    {
        QDir dir(path);

        if (dir.cd(name))
        {
            folders.append(QDir::cleanPath(dir.absolutePath()));
        }
    }

    return folders;
}

//-------------------------------------------------------------------------------------
/*static*/ QStringList PluginSearchPaths::initialize()
{
    QStringList missingPaths;
    m_paths.clear();

    QDir appDir(QCoreApplication::applicationDirPath());
    QStringList canonicalPaths(appDir.canonicalPath());

    const QStringList userPaths = readSettings();

    foreach (const QString& path, buildPaths() + userPaths)
    {
        // relative paths are relative to the application directory
        QDir dir(QDir::cleanPath(appDir.absoluteFilePath(QDir::fromNativeSeparators(path))));

        if (!dir.exists())
        {
            // a folder of the build does not exist before its first plugin is built
            if (userPaths.contains(path))
            {
                missingPaths.append(path);
            }
        }
        else if (!canonicalPaths.contains(dir.canonicalPath()))
        {
            canonicalPaths.append(dir.canonicalPath());
            m_paths.append(dir.absolutePath());
        }
    }

    if (m_paths.isEmpty())
    {
        return missingPaths;
    }

    QStringList pathFolders;

    foreach (const QString& folder, subfolders("lib") + subfolders("designer"))
    {
        pathFolders.append(QDir::toNativeSeparators(folder));
    }

    if (!pathFolders.isEmpty())
    {
        QString pathEnv = qEnvironmentVariable("PATH");
        pathEnv += QDir::listSeparator() + pathFolders.join(QDir::listSeparator());
#ifdef WIN32
        _wputenv_s(L"PATH", pathEnv.toStdWString().c_str());
#else
        qputenv("PATH", pathEnv.toLocal8Bit());
#endif
    }

    QCoreApplication::setLibraryPaths(QCoreApplication::libraryPaths() + m_paths);

    return missingPaths;
}

//-------------------------------------------------------------------------------------
/*static*/ void PluginSearchPaths::prepareDesignerEnvironment(QProcessEnvironment& env)
{
    QString appPath = QDir::cleanPath(QCoreApplication::applicationDirPath());

    // Qt Designer searches designer plugins in the sub-folder 'designer' of these paths
    env.insert("QT_PLUGIN_PATH", (QStringList(appPath) + m_paths).join(QDir::listSeparator()));

    // the names of the variables are case-insensitive on Windows. The lib and designer folders
    // of the search paths are already contained in PATH, see initialize().
    env.insert("PATH", appPath + QDir::listSeparator() + env.value("PATH"));
}

} // end namespace ito
