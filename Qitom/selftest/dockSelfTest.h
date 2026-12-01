/* ********************************************************************
    itom software
    URL: http://www.uni-stuttgart.de/ito
    Copyright (C) 2026, Institut für Technische Optik (ITO),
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

#pragma once

#include <qlist.h>
#include <qobject.h>
#include <qpointer.h>
#include <qstring.h>
#include <qstringlist.h>

class QWidget;

namespace ito {

class MainWindow;
class ScriptDockWidget;
class ScriptEditorOrganizer;

//! Self test of the docking of the script editors.
/*!
    This class is only compiled, if itom is built with BUILD_UNITTEST. The docking code
    depends on the main window, the script editor organizer and the python engine. Therefore,
    it cannot be linked into an own test executable. Instead, the test runs in the real
    application:

        qitom selftest=dock [selftestLog=<file>]

    Use the environment variable QT_QPA_PLATFORM=offscreen to run it without a display.
    The test prints one line per test case ([PASS], [FAIL] or [SKIP]), closes all script
    windows, that it opened, and quits itom. The exit code is the number of failed cases.

    The test must be started without open script windows from the last session.
*/
class DockSelfTest : public QObject
{
    Q_OBJECT

public:
    explicit DockSelfTest(const QString& logFile = QString(), QObject* parent = nullptr);

public slots:
    void run();

private:
    void check(const QString& name, bool condition, const QString& details = QString());
    void skip(const QString& name, const QString& reason);
    void wait(int ms = 150) const;

    QList<ScriptDockWidget*> scriptDocks() const;
    ScriptDockWidget* dockWithMoreThanOneTab() const;
    ScriptDockWidget* originDock();
    ScriptDockWidget* dockOfFile(const QString& filename) const;
    ScriptDockWidget* moveFirstTabToNewDock(Qt::DockWidgetArea area, ScriptDockWidget* splitTarget);
    static QRect globalRect(const QWidget* w);
    bool closeDock(ScriptDockWidget* dock);

    void testNewScript();
    void testMoveToAreas();
    void testSplit();
    void testUndockDock();
    void testClose();
    void testDropFile();
    void testExternalDockWidget();
    void testNewDockIgnoresOldPlaceholder();
    void testMinimumWidth();
    void testEqualSizes();
    void testLayoutRoundTrip();
    void cleanup();

    MainWindow* m_mainWin;
    ScriptEditorOrganizer* m_seo;
    QString m_logFile;
    QList<QPointer<ScriptDockWidget>> m_keep; //!< script windows, that are part of the layout of the current test
    QStringList m_lines;
    int m_passed;
    int m_failed;
    int m_skipped;
};

} // end namespace ito
