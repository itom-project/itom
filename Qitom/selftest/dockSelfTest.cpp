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

#include "dockSelfTest.h"

#include "../AppManagement.h"
#include "../organizer/scriptEditorOrganizer.h"
#include "../widgets/mainWindow.h"
#include "../widgets/scriptDockWidget.h"
#include "../widgets/scriptEditorWidget.h"

#ifdef ITOM_USE_ADS
#include "../widgets/adsScriptDockHost.h"
#include <DockWidget.h>
#endif

#include <qapplication.h>
#include <qcombobox.h>
#include <qdir.h>
#include <qelapsedtimer.h>
#include <qfile.h>
#include <qaction.h>
#include <qdockwidget.h>
#include <qfileinfo.h>
#include <qlabel.h>
#include <qtabbar.h>
#include <qtextstream.h>
#include <qthread.h>

#include <iostream>

namespace ito {

//-------------------------------------------------------------------------------------
DockSelfTest::DockSelfTest(const QString& logFile /*= QString()*/, QObject* parent /*= nullptr*/) :
    QObject(parent), m_mainWin(nullptr), m_seo(nullptr), m_logFile(logFile), m_passed(0),
    m_failed(0), m_skipped(0)
{
}

//-------------------------------------------------------------------------------------
void DockSelfTest::check(const QString& name, bool condition, const QString& details)
{
    if (condition)
    {
        m_passed++;
        m_lines << QString("[PASS] %1").arg(name);
    }
    else
    {
        m_failed++;
        m_lines << QString("[FAIL] %1%2").arg(name, details.isEmpty() ? QString() : ": " + details);
    }
}

//-------------------------------------------------------------------------------------
void DockSelfTest::skip(const QString& name, const QString& reason)
{
    m_skipped++;
    m_lines << QString("[SKIP] %1: %2").arg(name, reason);
}

//-------------------------------------------------------------------------------------
//! processes the events for the given time (layouts, deferred deletes, queued signals)
void DockSelfTest::wait(int ms /*= 150*/) const
{
    QElapsedTimer timer;
    timer.start();

    do
    {
        QApplication::processEvents();
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        QThread::msleep(10);
    } while (timer.elapsed() < ms);
}

//-------------------------------------------------------------------------------------
//! all script windows. findChildren of the main window is not sufficient, since a docking
//! system can temporarily detach hidden tabs from the widget tree.
QList<ScriptDockWidget*> DockSelfTest::scriptDocks() const
{
    QList<ScriptDockWidget*> docks;

    foreach (QWidget* w, QApplication::allWidgets())
    {
        ScriptDockWidget* dock = qobject_cast<ScriptDockWidget*>(w);

        if (dock)
        {
            docks << dock;
        }
    }

    return docks;
}

//-------------------------------------------------------------------------------------
ScriptDockWidget* DockSelfTest::dockWithMoreThanOneTab() const
{
    foreach (ScriptDockWidget* dock, scriptDocks())
    {
        if (dock->docked() && dock->getTabCount() > 1)
        {
            return dock;
        }
    }

    return nullptr;
}

//-------------------------------------------------------------------------------------
//! the reference script window of a test: the first window of the layout of this test. If there
//! is none yet, it is the window with several tabs or (single editor mode) the visible window.
ScriptDockWidget* DockSelfTest::originDock()
{
    foreach (const QPointer<ScriptDockWidget>& dock, m_keep)
    {
        if (dock)
        {
            return dock;
        }
    }

    ScriptDockWidget* origin = dockWithMoreThanOneTab();

    if (!origin)
    {
        foreach (ScriptDockWidget* dock, scriptDocks())
        {
            if (dock->docked() && static_cast<QWidget*>(dock)->isVisible())
            {
                origin = dock;
                break;
            }
        }
    }

    if (origin)
    {
        m_keep << origin;
    }

    return origin;
}

//-------------------------------------------------------------------------------------
//! the script window, whose current script is the given file
ScriptDockWidget* DockSelfTest::dockOfFile(const QString& filename) const
{
    foreach (ScriptDockWidget* dock, scriptDocks())
    {
        if (QFileInfo(dock->property("dockTabToolTip").toString()) == QFileInfo(filename))
        {
            return dock;
        }
    }

    return nullptr;
}

//-------------------------------------------------------------------------------------
//! moves one script into a new script window at the given area or next to splitTarget.
/*!
    The script is the first tab of a script window with several tabs. In the single editor mode,
    it is the script of a window, that is not yet part of the layout of this test.
*/
ScriptDockWidget* DockSelfTest::moveFirstTabToNewDock(
    Qt::DockWidgetArea area, ScriptDockWidget* splitTarget)
{
    ScriptDockWidget* source = dockWithMoreThanOneTab();

    if (!source)
    {
        foreach (ScriptDockWidget* dock, scriptDocks())
        {
            if (dock->docked() && dock->getTabCount() == 1 && !m_keep.contains(dock))
            {
                source = dock;
                break;
            }
        }
    }

    if (!source)
    {
        return nullptr;
    }

    ScriptDockWidget* newDock =
        m_seo->moveScriptEditorToNewDock(source->editorAtIndex(0), area, splitTarget);
    wait();

    if (newDock)
    {
        m_keep << newDock;
    }

    return newDock;
}

//-------------------------------------------------------------------------------------
/*static*/ QRect DockSelfTest::globalRect(const QWidget* w)
{
    return QRect(w->mapToGlobal(QPoint(0, 0)), w->size());
}

//-------------------------------------------------------------------------------------
bool DockSelfTest::closeDock(ScriptDockWidget* dock)
{
    const int countBefore = scriptDocks().size();
    static_cast<QWidget*>(dock)->close();
    wait(300);
    return scriptDocks().size() == countBefore - 1;
}

//-------------------------------------------------------------------------------------
void DockSelfTest::run()
{
    m_mainWin = qobject_cast<MainWindow*>(AppManagement::getMainWindow());
    m_seo = qobject_cast<ScriptEditorOrganizer*>(AppManagement::getScriptEditorOrganizer());

#ifdef ITOM_USE_ADS
    m_lines << "dock self test (script editors are docked by the Qt Advanced Docking System)";
#else
    m_lines << "dock self test (script editors are docked by the main window)";
#endif

    if (!m_mainWin || !m_seo)
    {
        check("main window and script editor organizer are available", false);
    }
    else if (!scriptDocks().isEmpty())
    {
        check(
            "no script windows are open at startup",
            false,
            "close all scripts and restart the test (the session of the settings file is restored)");
    }
    else
    {
        const QRect oldGeometry = m_mainWin->geometry();
        m_mainWin->setGeometry(0, 0, 1900, 1000); // enough space for several script windows
        wait();

        testNewScript();
        testMoveToAreas();
        testSplit();
        testUndockDock();
        testClose();
        cleanup();

        testDropFile();
        cleanup();

        testExternalDockWidget();

        testNewDockIgnoresOldPlaceholder();
        cleanup();

        testMinimumWidth();
        cleanup();

        testEqualSizes();
        cleanup();

        testLayoutRoundTrip();
        cleanup();

        m_mainWin->setGeometry(oldGeometry);
        wait();
    }

    m_lines << QString("passed: %1, failed: %2, skipped: %3").arg(m_passed).arg(m_failed).arg(m_skipped);

    foreach (const QString& line, m_lines)
    {
        std::cout << line.toStdString() << std::endl;
    }

    if (!m_logFile.isEmpty())
    {
        QFile file(m_logFile);

        if (file.open(QIODevice::WriteOnly | QIODevice::Text))
        {
            QTextStream stream(&file);
            stream << m_lines.join("\n") << "\n";
        }
    }

    QApplication::exit(m_failed);
}

//-------------------------------------------------------------------------------------
//! closes all script windows (the scripts of this test are unmodified or saved)
void DockSelfTest::cleanup()
{
    m_keep.clear();

    foreach (ScriptDockWidget* dock, scriptDocks())
    {
        static_cast<QWidget*>(dock)->close();
        wait(100);
    }

    wait(300);

    if (!scriptDocks().isEmpty())
    {
        check("cleanup: all script windows are closed", false);
    }
}

//-------------------------------------------------------------------------------------
void DockSelfTest::testNewScript()
{
    for (int i = 0; i < 6; ++i)
    {
        m_seo->newScript();
    }

    wait();

    const QList<ScriptDockWidget*> docks = scriptDocks();
    int tabCount = 0;
    bool allDocked = !docks.isEmpty();

    foreach (ScriptDockWidget* dock, docks)
    {
        tabCount += dock->getTabCount();
        allDocked = allDocked && dock->docked();
    }

    check("newScript: six scripts are open", tabCount == 6, QString::number(tabCount));
    check("newScript: all script windows are docked", allDocked);

    if (!docks.isEmpty() && docks[0]->singleEditorMode())
    {
        check(
            "newScript: every script has its own script window (single editor mode)",
            docks.size() == 6,
            QString("%1 windows").arg(docks.size()));
    }
    else
    {
        check(
            "newScript: all scripts are tabs of one script window",
            docks.size() == 1,
            QString("%1 windows").arg(docks.size()));
    }

    ScriptDockWidget* origin = originDock();
    check("newScript: a script window is visible", origin && static_cast<QWidget*>(origin)->isVisible());

    if (origin && origin->singleEditorMode())
    {
        const QTabBar* tabBar = origin->findChild<QTabBar*>();
        check(
            "newScript: the tab bar of a script window with one script is hidden (single editor mode)",
            tabBar && !tabBar->isVisible());
    }

#ifdef ITOM_USE_ADS
    if (origin)
    {
        const QString shortTitle = origin->property("dockTabTitle").toString();
        QString adsTitle;

        foreach (QWidget* w, QApplication::allWidgets())
        {
            if (qobject_cast<ads::CDockWidget*>(w) && w->objectName() == origin->objectName())
            {
                adsTitle = w->windowTitle();
            }
        }

        check(
            "newScript: the tab of the docking system shows the short name of the script",
            !shortTitle.isEmpty() && adsTitle == shortTitle,
            QString("tab title '%1', short name '%2'").arg(adsTitle, shortTitle));
    }
#endif
}

//-------------------------------------------------------------------------------------
//! a tab, that is moved to a docking area, becomes a new script window at this side
void DockSelfTest::testMoveToAreas()
{
    ScriptDockWidget* origin = originDock();

    if (!origin)
    {
        check("move to area: a script window with several tabs exists", false);
        return;
    }

    struct Case
    {
        Qt::DockWidgetArea area;
        const char* name;
    };

    const Case cases[] = {
        {Qt::LeftDockWidgetArea, "left"},
        {Qt::RightDockWidgetArea, "right"},
        {Qt::BottomDockWidgetArea, "bottom"}};

    for (const Case& c : cases)
    {
        // in the single editor mode, the source window is closed, since it is empty then
        const int countBefore = scriptDocks().size();
        ScriptDockWidget* dock = moveFirstTabToNewDock(c.area, nullptr);
        const QString name = QString("move tab to the %1 area").arg(c.name);
        const int expectedCount = origin->singleEditorMode() ? countBefore : countBefore + 1;

        if (!dock || scriptDocks().size() != expectedCount)
        {
            check(name + ": a new script window is created", false);
            continue;
        }

        check(
            name + ": the new script window is docked and visible",
            dock->docked() && static_cast<QWidget*>(dock)->isVisible());

#ifndef ITOM_USE_ADS
        check(
            name + ": it is in the requested area of the main window",
            m_mainWin->dockWidgetArea(dock) == c.area,
            QString("area is %1").arg(m_mainWin->dockWidgetArea(dock)));
#endif

        const QPoint newCenter = globalRect(dock).center();
        const QPoint originCenter = globalRect(origin).center();
        bool positionOk = false;

        switch (c.area)
        {
        case Qt::LeftDockWidgetArea:
            positionOk = newCenter.x() < originCenter.x();
            break;
        case Qt::RightDockWidgetArea:
            positionOk = newCenter.x() > originCenter.x();
            break;
        default:
            positionOk = newCenter.y() > originCenter.y();
            break;
        }

        check(
            name + ": it is at this side of the first script window",
            positionOk,
            QString("new center %1,%2, first center %3,%4")
                .arg(newCenter.x())
                .arg(newCenter.y())
                .arg(originCenter.x())
                .arg(originCenter.y()));
    }
}

//-------------------------------------------------------------------------------------
//! a tab, that is dropped at the right side of a script window, splits this window
void DockSelfTest::testSplit()
{
    ScriptDockWidget* target = originDock();

    if (!target)
    {
        check("split: a script window with several tabs exists", false);
        return;
    }

    ScriptDockWidget* dock = moveFirstTabToNewDock(Qt::RightDockWidgetArea, target);

    if (!dock)
    {
        check("split: a new script window is created", false);
        return;
    }

    const QRect t = globalRect(target);
    const QRect d = globalRect(dock);

    check("split: the new script window is docked and visible", dock->docked() && static_cast<QWidget*>(dock)->isVisible());
    check(
        "split: the new script window is right of the target",
        d.center().x() > t.center().x(),
        QString("new center x %1, target center x %2").arg(d.center().x()).arg(t.center().x()));
    check(
        "split: both script windows are in the same row",
        // a dock area with several docks has a tab bar below its content. Therefore, the
        // heights can differ by the height of a tab bar.
        qAbs(d.top() - t.top()) <= 4 && qAbs(d.height() - t.height()) <= 40,
        QString("new %1+%2, target %3+%4").arg(d.top()).arg(d.height()).arg(t.top()).arg(t.height()));
}

//-------------------------------------------------------------------------------------
void DockSelfTest::testUndockDock()
{
    const QList<ScriptDockWidget*> docks = scriptDocks();

    if (docks.isEmpty())
    {
        check("undock: a script window exists", false);
        return;
    }

    ScriptDockWidget* dock = docks.last();
    const int count = docks.size();

    dock->undockWidget();
    wait();

#ifdef ITOM_USE_ADS
    // floating windows are done by the docking system only
    check("undock: the request is ignored, the script window is still docked", dock->docked());
#else
    check("undock: the script window is undocked", !dock->docked());
#endif

    check("undock: no script window is lost", scriptDocks().size() == count);

    dock->dockWidget();
    wait();
    check("dock again: the script window is docked", dock->docked());

    // a script window, that is a hidden tab, becomes visible, if it is activated
    // (e.g. if an already opened file is opened again)
    ScriptDockWidget* hiddenDock = nullptr;

    foreach (ScriptDockWidget* d, docks)
    {
        if (d->docked() && !static_cast<QWidget*>(d)->isVisible())
        {
            hiddenDock = d;
            break;
        }
    }

    if (hiddenDock)
    {
        hiddenDock->raiseAndActivate();
        wait();
        check(
            "activate: a script window, that was a hidden tab, is visible",
            static_cast<QWidget*>(hiddenDock)->isVisible());
    }

    dock->raiseAndActivate();
    wait();
    check("activate: the script window is visible", static_cast<QWidget*>(dock)->isVisible());

#ifdef ITOM_USE_ADS
    check(
        "dock again: the script window is still hosted by the docking system",
        m_mainWin->adsScriptDockHost() && m_mainWin->adsScriptDockHost()->contains(dock));
#endif
}

//-------------------------------------------------------------------------------------
void DockSelfTest::testClose()
{
    const QList<ScriptDockWidget*> docks = scriptDocks();

    if (docks.size() < 2)
    {
        check("close: several script windows exist", false);
        return;
    }

    check("close: the script window is removed", closeDock(docks.last()));
}

//-------------------------------------------------------------------------------------
//! a dock widget, that is no AbstractDockWidget (dock widget of a plugin or of a user interface,
//! that is created by python), can be added, hidden, shown and removed
void DockSelfTest::testExternalDockWidget()
{
    QDockWidget* dock = new QDockWidget("self test dock");
    dock->setObjectName("itomDockSelfTestExternalDock");
    dock->setWidget(new QLabel("content", dock));

    m_mainWin->addExternalDockWidget((int)Qt::RightDockWidgetArea, dock);
    wait();
    check("external dock widget: it is visible after it has been added", dock->isVisible());

#ifdef ITOM_USE_ADS
    AdsScriptDockHost* host = m_mainWin->adsScriptDockHost();
    check("external dock widget: it is hosted by the docking system", host && host->containsPlain(dock));

    QAction* viewAction = nullptr;

    if (host)
    {
        foreach (QAction* a, host->toolViewActions())
        {
            if (a->text() == dock->windowTitle())
            {
                viewAction = a;
            }
        }
    }

    check("external dock widget: it has a view action", viewAction != nullptr);
#else
    check(
        "external dock widget: it is in the right area of the main window",
        m_mainWin->dockWidgetArea(dock) == Qt::RightDockWidgetArea);
#endif

    dock->hide();
    wait();
    check("external dock widget: it can be hidden", !dock->isVisible());

#ifdef ITOM_USE_ADS
    check("external dock widget: its view action is unchecked then", viewAction && !viewAction->isChecked());

    if (viewAction)
    {
        viewAction->trigger(); // show it again by the view action
        wait();
        check("external dock widget: the view action shows it again", dock->isVisible());
    }
#else
    dock->show();
    wait();
    check("external dock widget: it can be shown again", dock->isVisible());
#endif

    m_mainWin->removeExternalDockWidget(dock);
    wait();

#ifdef ITOM_USE_ADS
    check("external dock widget: it is not hosted any more after its removal", host && !host->containsPlain(dock));
#endif

    delete dock;
    wait();
}

//-------------------------------------------------------------------------------------
//! regression test: a file, that is dropped on a script, is opened next to this script and not
//! next to the script, that had the focus before.
void DockSelfTest::testDropFile()
{
    const QString filename = QDir::temp().absoluteFilePath("itom_dockselftest_drop.py");
    QFile file(filename);

    if (!file.open(QIODevice::WriteOnly | QIODevice::Text))
    {
        skip("drop file", "the temporary file could not be written");
        return;
    }

    file.write("x = 1\n");
    file.close();

    for (int i = 0; i < 2; ++i)
    {
        m_seo->newScript();
    }

    wait();

    // two script windows side by side. The right one is the active one.
    ScriptDockWidget* left = originDock();
    ScriptDockWidget* right = left ? moveFirstTabToNewDock(Qt::RightDockWidgetArea, left) : nullptr;

    if (!left || !right || left->getTabCount() < 1)
    {
        check("drop file: preparation", false);
        QFile::remove(filename);
        return;
    }

    QMetaObject::invokeMethod(
        m_seo, "widgetFocusChanged", Q_ARG(QWidget*, nullptr), Q_ARG(QWidget*, right));
    wait();

    const QRect leftRect = globalRect(left);
    const bool singleEditorMode = left->singleEditorMode();
    ScriptEditorWidget* editor = left->editorAtIndex(left->getCurrentIndex());

    // ScriptEditorWidget::dropEvent tells the organizer, that its script window is the active one
    // and opens the files then. (A synthetic drop event does not reach the editor in this test.)
    QMetaObject::invokeMethod(
        m_seo, "widgetFocusChanged", Q_ARG(QWidget*, nullptr), Q_ARG(QWidget*, editor));
    m_seo->openScript(filename, nullptr);
    wait(800);

    ScriptDockWidget* dock = dockOfFile(filename);
    QStringList openFiles;

    foreach (ScriptDockWidget* d, scriptDocks())
    {
        openFiles << d->property("dockTabToolTip").toString();
    }

    check(
        "drop file: the dropped file is opened",
        dock != nullptr,
        QString("open scripts: %1").arg(openFiles.join(", ")));

    if (dock)
    {
        if (singleEditorMode)
        {
            const QRect r = globalRect(dock);
            check(
                "drop file: the file is a new tab at the place of the script, where it was dropped",
                dock != right && qAbs(r.left() - leftRect.left()) <= 4 &&
                    qAbs(r.width() - leftRect.width()) <= 4,
                QString("left %1, width %2 instead of left %3, width %4")
                    .arg(r.left())
                    .arg(r.width())
                    .arg(leftRect.left())
                    .arg(leftRect.width()));
        }
        else
        {
            check(
                "drop file: the file is a new tab of the script window, where it was dropped",
                dock == left);
        }
    }

    cleanup();
    QFile::remove(filename);
}

//-------------------------------------------------------------------------------------
//! regression test: a new script window must not be put to the position of an older, closed
//! script window with the same object name, that is still part of a restored layout.
void DockSelfTest::testNewDockIgnoresOldPlaceholder()
{
#ifdef ITOM_USE_ADS
    skip("new window ignores the position of a closed window", "only relevant for the docking by the main window");
#else
    for (int i = 0; i < 6; ++i)
    {
        m_seo->newScript();
    }

    wait();

    const QString prefix = "new window ignores the position of a closed window: ";

    // 1. a closed script window leaves a placeholder with its object name in the layout of the
    //    main window. A new window with the same name must not be put to this placeholder.
    ScriptDockWidget* first = moveFirstTabToNewDock(Qt::LeftDockWidgetArea, nullptr);

    if (!first)
    {
        check(prefix + "preparation", false);
        return;
    }

    const QString firstName = first->objectName();
    check(
        prefix + "the first window is in the left area",
        m_mainWin->dockWidgetArea(first) == Qt::LeftDockWidgetArea,
        QString("area is %1").arg(m_mainWin->dockWidgetArea(first)));
    closeDock(first);

    ScriptDockWidget* dock = moveFirstTabToNewDock(Qt::RightDockWidgetArea, nullptr);

    if (!dock)
    {
        check(prefix + "a new window is created", false);
        return;
    }

    check(
        prefix + "the object name of the closed window is reused",
        dock->objectName() == firstName,
        QString("%1 instead of %2 (the test does not cover the bug any more)").arg(dock->objectName(), firstName));
    check(
        prefix + "the new window is in the requested right area",
        m_mainWin->dockWidgetArea(dock) == Qt::RightDockWidgetArea,
        QString("area is %1").arg(m_mainWin->dockWidgetArea(dock)));

    // 2. the same with a restored layout (like the layout of the last session at startup)
    ScriptDockWidget* second = moveFirstTabToNewDock(Qt::LeftDockWidgetArea, nullptr);

    if (!second)
    {
        check(prefix + "preparation of the restored layout", false);
        return;
    }

    const QString secondName = second->objectName();
    check(
        prefix + "the second window is in the left area",
        m_mainWin->dockWidgetArea(second) == Qt::LeftDockWidgetArea,
        QString("area is %1").arg(m_mainWin->dockWidgetArea(second)));

    const QByteArray state = m_mainWin->saveState();
    closeDock(second);
    m_mainWin->restoreState(state);
    wait();

    m_seo->newScript();
    wait();
    dock = moveFirstTabToNewDock(Qt::BottomDockWidgetArea, nullptr);

    if (!dock)
    {
        check(prefix + "a new window is created after the restored layout", false);
        return;
    }

    check(
        prefix + "the object name is reused after the restored layout",
        dock->objectName() == secondName,
        QString("%1 instead of %2 (the test does not cover the bug any more)").arg(dock->objectName(), secondName));
    check(
        prefix + "the new window is in the requested bottom area after the restored layout",
        m_mainWin->dockWidgetArea(dock) == Qt::BottomDockWidgetArea,
        QString("area is %1").arg(m_mainWin->dockWidgetArea(dock)));
#endif
}

//-------------------------------------------------------------------------------------
//! regression test: long class or method names must not enlarge the minimum width
void DockSelfTest::testMinimumWidth()
{
    const QString filename = QDir::temp().absoluteFilePath("itom_dockselftest_long_names.py");
    QFile file(filename);

    if (!file.open(QIODevice::WriteOnly | QIODevice::Text))
    {
        skip("minimum width", "the temporary file could not be written");
        return;
    }

    file.write(
        "class TestPreProcessRawFrameTo2SubFramesWithAVeryVeryLongClassNameForTheSelfTest:\n"
        "    def _callAlgorithm(self, arguments: dict[str, base_test_adapter.ArgumentTypes], "
        "more: dict[str, base_test_adapter.ArgumentTypes]) -> dict[str, "
        "base_test_adapter.ArgumentTypes]:\n"
        "        return arguments\n");
    file.close();

    m_seo->newScript();
    m_seo->openScript(filename, nullptr);
    wait(1500); // the outline is parsed asynchronously

    // the script is moved to a new window: its combo boxes are shown for the first time,
    // while the long names are already known.
    ScriptDockWidget* dock = dockOfFile(filename);

    if (dock && dock->getTabCount() > 1)
    {
        dock = m_seo->moveScriptEditorToNewDock(
            dock->editorAtIndex(dock->getCurrentIndex()), Qt::RightDockWidgetArea, nullptr);
        wait(1500);
    }

    if (!dock)
    {
        check("minimum width: the script is opened in a new window", false);
    }
    else
    {
        int maxComboWidth = 0;
        bool policyOk = true;

        foreach (const QComboBox* combo, dock->findChildren<QComboBox*>())
        {
            maxComboWidth = qMax(maxComboWidth, combo->minimumSizeHint().width());

            // with AdjustToContents or AdjustToContentsOnFirstShow, the minimum width is the
            // width of the longest name, if the names are known before the first show event
            // (e.g. scripts of the last session). This cannot be reproduced within one session.
            if (combo->sizeAdjustPolicy() != QComboBox::AdjustToMinimumContentsLengthWithIcon)
            {
                policyOk = false;
            }
        }

        check(
            "minimum width: the class and method boxes do not adjust their width to the names",
            policyOk);

        check(
            "minimum width: the class and method boxes have a small minimum width",
            maxComboWidth > 0 && maxComboWidth < 250,
            QString("%1 px").arg(maxComboWidth));
        check(
            "minimum width: the script window can be narrower than 600 px",
            dock->minimumSizeHint().width() < 600,
            QString("%1 px").arg(dock->minimumSizeHint().width()));
    }

    cleanup();
    QFile::remove(filename);
}

//-------------------------------------------------------------------------------------
//! a new script window shares the space equally with the existing ones
void DockSelfTest::testEqualSizes()
{
#ifndef ITOM_USE_ADS
    skip("equal sizes", "only implemented for the Qt Advanced Docking System");
#else
    for (int i = 0; i < 4; ++i)
    {
        m_seo->newScript();
    }

    wait();

    ScriptDockWidget* origin = originDock();
    ScriptDockWidget* right1 = moveFirstTabToNewDock(Qt::RightDockWidgetArea, origin);

    if (!origin || !right1)
    {
        check("equal sizes: preparation", false);
        return;
    }

    check(
        "equal sizes: two script windows side by side have the same width",
        qAbs(globalRect(origin).width() - globalRect(right1).width()) <= 4,
        QString("%1 and %2 px").arg(globalRect(origin).width()).arg(globalRect(right1).width()));

    ScriptDockWidget* right2 = moveFirstTabToNewDock(Qt::RightDockWidgetArea, right1);

    if (right2)
    {
        const int w0 = globalRect(origin).width();
        const int w1 = globalRect(right1).width();
        const int w2 = globalRect(right2).width();
        check(
            "equal sizes: three script windows side by side have the same width",
            qAbs(w0 - w1) <= 4 && qAbs(w1 - w2) <= 4,
            QString("%1, %2 and %3 px").arg(w0).arg(w1).arg(w2));
    }

    ScriptDockWidget* below = moveFirstTabToNewDock(Qt::BottomDockWidgetArea, origin);

    if (below)
    {
        check(
            "equal sizes: a split below has the same height as its target",
            qAbs(globalRect(origin).height() - globalRect(below).height()) <= 4,
            QString("%1 and %2 px").arg(globalRect(origin).height()).arg(globalRect(below).height()));
    }
    else
    {
        check("equal sizes: the split window is created", false);
    }
#endif
}

//-------------------------------------------------------------------------------------
//! the saved layout of the docking system can be restored
void DockSelfTest::testLayoutRoundTrip()
{
#ifndef ITOM_USE_ADS
    skip("layout round trip", "only implemented for the Qt Advanced Docking System");
#else
    AdsScriptDockHost* host = m_mainWin->adsScriptDockHost();

    for (int i = 0; i < 3; ++i)
    {
        m_seo->newScript();
    }

    wait();

    ScriptDockWidget* origin = originDock();
    ScriptDockWidget* left = moveFirstTabToNewDock(Qt::LeftDockWidgetArea, nullptr);
    ScriptDockWidget* bottom = moveFirstTabToNewDock(Qt::BottomDockWidgetArea, nullptr);

    if (!host || !origin || !left || !bottom)
    {
        check("layout round trip: preparation", false);
        return;
    }

    const QRect originRect = globalRect(origin);
    const QRect leftRect = globalRect(left);
    const QRect bottomRect = globalRect(bottom);
    const QByteArray state = host->saveState();
    check("layout round trip: the layout can be saved", !state.isEmpty());

    // scramble the layout
    host->moveToArea(left, Qt::RightDockWidgetArea);
    host->tabify(origin, bottom);
    wait();
    check("layout round trip: the layout has been changed", globalRect(left) != leftRect);

    check("layout round trip: the layout can be restored", host->restoreState(state));
    wait();

    auto similar = [](const QRect& a, const QRect& b) {
        return qAbs(a.left() - b.left()) <= 4 && qAbs(a.top() - b.top()) <= 4 &&
            qAbs(a.width() - b.width()) <= 4 && qAbs(a.height() - b.height()) <= 4;
    };

    check("layout round trip: the first script window is at its old position", similar(globalRect(origin), originRect));
    check("layout round trip: the left script window is at its old position", similar(globalRect(left), leftRect));
    check("layout round trip: the bottom script window is at its old position", similar(globalRect(bottom), bottomRect));
#endif
}

} // end namespace ito
