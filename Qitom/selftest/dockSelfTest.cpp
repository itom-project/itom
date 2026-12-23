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

#include "../helpViewer/helpViewer.h"
#include "../widgets/adsDockHost.h"
#include "../widgets/figureWidget.h"
#include <DockManager.h>
#include <DockAreaWidget.h>
#include <DockWidget.h>

#include <qabstractitemview.h>
#include <qapplication.h>
#include <qevent.h>
#include <qmainwindow.h>
#include <qmenubar.h>
#include <qstyle.h>
#include <qtoolbar.h>
#include <qmimedata.h>
#include <qurl.h>
#include <qcombobox.h>
#include <qdir.h>
#include <qelapsedtimer.h>
#include <qfile.h>
#include <qaction.h>
#include <qdockwidget.h>
#include <qfileinfo.h>
#include <qsettings.h>
#include <qlabel.h>
#include <qtabbar.h>
#include <qtextstream.h>
#include <qthread.h>

#include <cstdio>

namespace ito {

//-------------------------------------------------------------------------------------
DockSelfTest::DockSelfTest(
    const QString& mode, const QString& logFile /*= QString()*/, QObject* parent /*= nullptr*/) :
    QObject(parent), m_mainWin(nullptr), m_seo(nullptr), m_mode(mode), m_logFile(logFile),
    m_passed(0), m_failed(0), m_skipped(0)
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
//! the reference script window of a test: the first window of the layout of this test. If there
//! is none yet, it is the visible script window.
ScriptDockWidget* DockSelfTest::originDock()
{
    foreach (const QPointer<ScriptDockWidget>& dock, m_keep)
    {
        if (dock)
        {
            return dock;
        }
    }

    ScriptDockWidget* origin = nullptr;

    foreach (ScriptDockWidget* dock, scriptDocks())
    {
        if (dock->docked() && static_cast<QWidget*>(dock)->isVisible())
        {
            origin = dock;
            break;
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
//! moves one script window, that is not yet part of the layout of this test, to the given side
//! of the document area or to this side of splitTarget.
ScriptDockWidget* DockSelfTest::moveNextDock(Qt::DockWidgetArea area, ScriptDockWidget* splitTarget)
{
    AdsDockHost* host = m_mainWin->dockHost();
    ScriptDockWidget* source = nullptr;

    foreach (ScriptDockWidget* dock, scriptDocks())
    {
        if (dock->docked() && !m_keep.contains(dock))
        {
            source = dock;
            break;
        }
    }

    if (!source || !host->contains(source))
    {
        return nullptr;
    }

    if (splitTarget)
    {
        host->split(splitTarget, source, area);
    }
    else
    {
        host->moveToArea(source, area);
    }

    source->raiseAndActivate();
    wait();
    m_keep << source;
    return source;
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
//! file with the data, that the first session run passes to the second one
static QString sessionDataFile()
{
    return QDir::temp().absoluteFilePath("itom_dockselftest_session.ini");
}

//-------------------------------------------------------------------------------------
static QString sessionScriptFile(int index)
{
    return QDir::temp().absoluteFilePath(QString("itom_dockselftest_session%1.py").arg(index));
}

//-------------------------------------------------------------------------------------
void DockSelfTest::run()
{
    m_mainWin = qobject_cast<MainWindow*>(AppManagement::getMainWindow());
    m_seo = qobject_cast<ScriptEditorOrganizer*>(AppManagement::getScriptEditorOrganizer());

    m_lines << QString("dock self test '%1'").arg(m_mode);

    if (!m_mainWin || !m_seo || !m_mainWin->dockHost())
    {
        check("main window, docking system and script editor organizer are available", false);
        report(m_failed);
        return;
    }

    const QRect oldGeometry = m_mainWin->geometry();
    m_mainWin->setGeometry(0, 0, 1900, 1000); // enough space for several script windows
    wait();

    if (m_mode == "dockSession2")
    {
        runSession2();
    }
    else if (!scriptDocks().isEmpty())
    {
        check(
            "no script windows are open at startup",
            false,
            "close all scripts and restart the test (the session of the settings file is restored)");
    }
    else if (m_mode == "dockSession1")
    {
        runSession1();
        return; // itom is closed by runSession1 like by a user
    }
    else
    {
        runDockTests();
    }

    m_mainWin->setGeometry(oldGeometry);
    wait();
    report(m_failed);
}

//-------------------------------------------------------------------------------------
//! prints the result and quits itom with the given exit code (negative: do not quit)
void DockSelfTest::report(int exitCode)
{
    m_lines << QString("passed: %1, failed: %2, skipped: %3").arg(m_passed).arg(m_failed).arg(m_skipped);

    // std::cout is redirected to the console widget of itom: use the C stream
    foreach (const QString& line, m_lines)
    {
        fputs(line.toLocal8Bit().constData(), stdout);
        fputc('\n', stdout);
    }

    fflush(stdout);

    if (!m_logFile.isEmpty())
    {
        QFile file(m_logFile);

        if (file.open(QIODevice::WriteOnly | QIODevice::Text))
        {
            QTextStream stream(&file);
            stream << m_lines.join("\n") << "\n";
        }
    }

    if (exitCode >= 0)
    {
        QApplication::exit(exitCode);
    }
}

//-------------------------------------------------------------------------------------
void DockSelfTest::runDockTests()
{
    testNewScript();
    testMoveToAreas();
    testSplit();
    testUndockDock();
    testClose();
    cleanup();

    testDropFile();
    cleanup();

    testExternalDockWidget();

    testDropFilePreview();
    cleanup();

    testFigureToolbox();

    testHelpViewer();

    testFloating();
    cleanup();

    testOldSessionWithSeveralTabs();
    cleanup();

    testToolViewActions();
    testResetLayout();
    cleanup();

    testMinimumWidth();
    cleanup();

    testEqualSizes();
    cleanup();

    testLayoutRoundTrip();
    cleanup();
}

//-------------------------------------------------------------------------------------
//! the dock widget of the docking system with the given object name
QWidget* DockSelfTest::adsDockOf(const QString& objectName) const
{
    foreach (QWidget* w, QApplication::allWidgets())
    {
        if (qobject_cast<ads::CDockWidget*>(w) && w->objectName() == objectName)
        {
            return w;
        }
    }

    return nullptr;
}

//-------------------------------------------------------------------------------------
//! a file, that is dragged over a script, shows a preview of the place where it will be opened
/*!
    The drag and drop events are sent to the editor like Qt does it for a drag from the file
    system toolbox (enter, move, leave or drop).
*/
void DockSelfTest::testDropFilePreview()
{
    const QString filename = QDir::temp().absoluteFilePath("itom_dockselftest_droppreview.py");
    QFile file(filename);

    if (!file.open(QIODevice::WriteOnly | QIODevice::Text))
    {
        skip("drop preview", "the temporary file could not be written");
        return;
    }

    file.write("x = 1\n");
    file.close();

    m_seo->newScript();
    wait();

    ScriptDockWidget* target = originDock();
    ScriptEditorWidget* editor = target ? target->editorAtIndex(target->getCurrentIndex()) : nullptr;
    ads::CDockWidget* adsTarget =
        target ? qobject_cast<ads::CDockWidget*>(adsDockOf(target->objectName())) : nullptr;

    if (!editor || !adsTarget || !adsTarget->dockAreaWidget())
    {
        check("drop preview: preparation", false);
        QFile::remove(filename);
        return;
    }

    QWidget* viewport = editor->viewport();
    QWidget* area = adsTarget->dockAreaWidget();
    const QRect areaRect = globalRect(area);
    QMimeData mimeData;
    mimeData.setUrls(QList<QUrl>() << QUrl::fromLocalFile(filename));

    // positions in the dock area: its center and a point close to its right border
    const QPoint centerPos = viewport->mapFromGlobal(areaRect.center());
    const QPoint rightPos =
        viewport->mapFromGlobal(QPoint(areaRect.right() - areaRect.width() / 10, areaRect.center().y()));

    auto preview = [this]() {
        return m_mainWin->findChild<QWidget*>("itomAdsFileDropPreview");
    };

    auto previewRect = [this, &preview]() {
        QWidget* w = preview();
        return (w && w->isVisible()) ? globalRect(w) : QRect();
    };

    auto similar = [](const QRect& a, const QRect& b) {
        return qAbs(a.left() - b.left()) <= 2 && qAbs(a.top() - b.top()) <= 2 &&
            qAbs(a.right() - b.right()) <= 2 && qAbs(a.bottom() - b.bottom()) <= 2;
    };

    auto rectText = [](const QRect& r) {
        return QString("(%1, %2, %3 x %4)").arg(r.left()).arg(r.top()).arg(r.width()).arg(r.height());
    };

    QDragEnterEvent enterEvent(
        centerPos, Qt::CopyAction | Qt::MoveAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(viewport, &enterEvent);
    check("drop preview: the editor accepts the dragged file", enterEvent.isAccepted());

    QDragMoveEvent moveCenter(
        centerPos, Qt::CopyAction | Qt::MoveAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(viewport, &moveCenter);
    check(
        "drop preview: in the center of a script, the preview covers its whole dock area (new tab)",
        similar(previewRect(), areaRect),
        QString("preview %1, dock area %2").arg(rectText(previewRect()), rectText(areaRect)));

    QRect rightHalf = areaRect;
    rightHalf.setLeft(areaRect.left() + areaRect.width() / 2);
    QDragMoveEvent moveRight(
        rightPos, Qt::CopyAction | Qt::MoveAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(viewport, &moveRight);
    check(
        "drop preview: at the right border of a script, the preview covers the right half",
        similar(previewRect(), rightHalf),
        QString("preview %1, right half %2").arg(rectText(previewRect()), rectText(rightHalf)));

    QDragLeaveEvent leaveEvent;
    QApplication::sendEvent(viewport, &leaveEvent);
    check("drop preview: the preview is hidden, if the drag leaves the script", previewRect().isNull());

    // drop at the right border: the file is opened in a new dock area at the right side
    QDragEnterEvent enterEvent2(
        rightPos, Qt::CopyAction | Qt::MoveAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(viewport, &enterEvent2);
    QDragMoveEvent moveRight2(
        rightPos, Qt::CopyAction | Qt::MoveAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(viewport, &moveRight2);
    QDropEvent dropEvent(
        rightPos, Qt::CopyAction | Qt::MoveAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(viewport, &dropEvent);
    wait(800);

    ScriptDockWidget* dropped = dockOfFile(filename);
    check("drop preview: the preview is hidden after the drop", previewRect().isNull());
    check("drop preview: the dropped file is opened", dropped != nullptr);

    if (dropped)
    {
        ads::CDockWidget* adsDropped =
            qobject_cast<ads::CDockWidget*>(adsDockOf(dropped->objectName()));
        const QRect droppedRect = globalRect(dropped);
        const QRect targetRect = globalRect(target);
        check(
            "drop preview: the dropped file is placed at the right side of the script",
            adsDropped && adsDropped->dockAreaWidget() != adsTarget->dockAreaWidget() &&
                droppedRect.left() >= targetRect.right() - 2 &&
                qAbs(droppedRect.top() - targetRect.top()) <= 4 &&
                qAbs(droppedRect.width() - targetRect.width()) <= 12,
            QString("script %1, dropped file %2").arg(rectText(targetRect), rectText(droppedRect)));

        // the file is open now. Dropped again at the bottom border of the script, it is not
        // opened twice, but its dock is moved below the script.
        const int numDocks = scriptDocks().size();
        const QRect areaRect2 = globalRect(adsTarget->dockAreaWidget());
        const QPoint bottomPos = viewport->mapFromGlobal(
            QPoint(areaRect2.center().x(), areaRect2.bottom() - areaRect2.height() / 10));
        QDragEnterEvent enterEvent3(
            bottomPos, Qt::CopyAction | Qt::MoveAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &enterEvent3);
        QDragMoveEvent moveBottom(
            bottomPos, Qt::CopyAction | Qt::MoveAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &moveBottom);
        QDropEvent dropEvent2(
            bottomPos, Qt::CopyAction | Qt::MoveAction, &mimeData, Qt::LeftButton, Qt::NoModifier);
        QApplication::sendEvent(viewport, &dropEvent2);
        wait(800);

        const QRect droppedRect2 = globalRect(dropped);
        const QRect targetRect2 = globalRect(target);
        check(
            "drop preview: a file, that is already open, is moved to the previewed side (below)",
            scriptDocks().size() == numDocks && dockOfFile(filename) == dropped &&
                droppedRect2.top() >= targetRect2.bottom() - 2 &&
                qAbs(droppedRect2.left() - targetRect2.left()) <= 4,
            QString("script %1, dropped file %2").arg(rectText(targetRect2), rectText(droppedRect2)));
    }

    cleanup();
    QFile::remove(filename);
}

//-------------------------------------------------------------------------------------
//! the toolboxes of the plots of a figure window are docked by a docking system of the figure
void DockSelfTest::testFigureToolbox()
{
    // an undocked figure window without plots
    FigureWidget* figure = new FigureWidget("self test figure", false, true, 1, 1, m_mainWin);
    figure->setObjectName("itomDockSelfTestFigure");
    figure->show();
    wait(300);

    QDockWidget* toolbox = new QDockWidget("self test toolbox", figure);
    toolbox->setObjectName("itomDockSelfTestFigureToolbox");
    toolbox->setWidget(new QLabel("toolbox of a plot", toolbox));
    figure->addToolbox(toolbox, Qt::RightDockWidgetArea);
    wait(400);

    ads::CDockWidget* adsToolbox = qobject_cast<ads::CDockWidget*>(adsDockOf(toolbox->objectName()));
    ads::CDockWidget* adsPlots = qobject_cast<ads::CDockWidget*>(adsDockOf("figurePlotArea"));
    QMainWindow* canvas = toolbox->window() ? toolbox->window()->findChild<QMainWindow*>() : nullptr;

    if (!canvas)
    {
        canvas = qobject_cast<QMainWindow*>(toolbox->window());
    }

    check(
        "figure: the toolbox of a plot is a dock of the docking system of the figure window",
        adsToolbox && adsPlots && adsToolbox->dockManager() == adsPlots->dockManager() &&
            adsToolbox->dockManager() != m_mainWin->dockHost()->widget() &&
            toolbox->window() == adsPlots->window() && toolbox->window() != m_mainWin);

    check(
        "figure: the toolbox is not docked by the Qt docking of the figure window",
        canvas && canvas->dockWidgetArea(toolbox) == Qt::NoDockWidgetArea);

    if (adsToolbox && adsPlots)
    {
        const QRect toolboxRect = globalRect(toolbox);
        const QRect plotRect = globalRect(adsPlots);
        check(
            "figure: the toolbox is visible at the right side of the plots",
            toolbox->isVisible() && toolboxRect.left() >= plotRect.right() - 2 &&
                toolboxRect.width() > 20,
            QString("plots: left %1, width %2; toolbox: left %3, width %4")
                .arg(plotRect.left())
                .arg(plotRect.width())
                .arg(toolboxRect.left())
                .arg(toolboxRect.width()));

        // plots show and hide their toolboxes by the toggle view action of the dock widget
        toolbox->toggleViewAction()->trigger();
        wait(300);
        const bool hidden = !toolbox->isVisible() && adsToolbox->isClosed();
        const QString hiddenState =
            QString("hidden: visible %1, closed %2").arg(toolbox->isVisible()).arg(adsToolbox->isClosed());
        toolbox->toggleViewAction()->trigger();
        wait(300);
        check(
            "figure: the toolbox is hidden and shown by its toggle view action",
            hidden && toolbox->isVisible() && !adsToolbox->isClosed(),
            QString("%1; shown: visible %2, closed %3")
                .arg(hiddenState)
                .arg(toolbox->isVisible())
                .arg(adsToolbox->isClosed()));
    }

    delete figure;
    wait(300);
    check(
        "figure: the toolbox is removed together with the figure window",
        adsDockOf("itomDockSelfTestFigureToolbox") == nullptr);
}

//-------------------------------------------------------------------------------------
//! the toolboxes of the help viewer are docked by a docking system of the help viewer
void DockSelfTest::testHelpViewer()
{
#ifdef ITOM_USEHELPVIEWER
    HelpViewer* viewer = new HelpViewer(nullptr);
    viewer->show();
    wait(800);

    // the content of a hidden tab is no child of the window (see ads::CDockAreaLayout)
    auto dockByName = [](const QString& name) {
        foreach (QWidget* w, QApplication::allWidgets())
        {
            if (qobject_cast<QDockWidget*>(w) && w->objectName() == name)
            {
                return qobject_cast<QDockWidget*>(w);
            }
        }

        return static_cast<QDockWidget*>(nullptr);
    };

    QDockWidget* content = dockByName("helpViewerContent");
    QDockWidget* index = dockByName("helpViewerIndex");
    QDockWidget* search = dockByName("helpViewerSearch");
    ads::CDockWidget* adsContent = qobject_cast<ads::CDockWidget*>(adsDockOf("helpViewerContent"));
    ads::CDockWidget* adsIndex = qobject_cast<ads::CDockWidget*>(adsDockOf("helpViewerIndex"));
    ads::CDockWidget* adsSearch = qobject_cast<ads::CDockWidget*>(adsDockOf("helpViewerSearch"));
    ads::CDockWidget* adsPage = qobject_cast<ads::CDockWidget*>(adsDockOf("helpViewerPage"));

    if (!content || !index || !search || !adsContent || !adsIndex || !adsSearch || !adsPage)
    {
        check(
            "help viewer: its toolboxes are docks of a docking system",
            false,
            QString("found: %1%2%3 %4%5%6%7")
                .arg(content != nullptr)
                .arg(index != nullptr)
                .arg(search != nullptr)
                .arg(adsContent != nullptr)
                .arg(adsIndex != nullptr)
                .arg(adsSearch != nullptr)
                .arg(adsPage != nullptr));
        delete viewer;
        return;
    }

    check(
        "help viewer: its toolboxes are docks of a docking system of the help viewer",
        adsContent->dockManager() == adsPage->dockManager() &&
            adsContent->dockManager() != m_mainWin->dockHost()->widget() &&
            content->window() == viewer);
    check(
        "help viewer: the toolboxes are not docked by the Qt docking",
        viewer->dockWidgetArea(content) == Qt::NoDockWidgetArea &&
            viewer->dockWidgetArea(index) == Qt::NoDockWidgetArea &&
            viewer->dockWidgetArea(search) == Qt::NoDockWidgetArea);
    check(
        "help viewer: content, index and search are tabs of one group, content is visible",
        adsContent->dockAreaWidget() && adsContent->dockAreaWidget() == adsIndex->dockAreaWidget() &&
            adsContent->dockAreaWidget() == adsSearch->dockAreaWidget() && content->isVisible() &&
            !index->isVisible() && !search->isVisible());

    const QRect contentRect = globalRect(adsContent->dockAreaWidget());
    const QRect pageRect = globalRect(adsPage);
    check(
        "help viewer: the toolboxes are at the left side of the page",
        contentRect.right() <= pageRect.left() + 2 && pageRect.width() > contentRect.width(),
        QString("toolboxes: left %1, width %2; page: left %3, width %4")
            .arg(contentRect.left())
            .arg(contentRect.width())
            .arg(pageRect.left())
            .arg(pageRect.width()));

    adsIndex->setAsCurrentTab();
    wait(300);
    check("help viewer: the tab index shows the index", index->isVisible() && !content->isVisible());

    viewer->close();
    delete viewer;
    wait(300);
#else
    skip("help viewer", "itom is built without the help viewer (BUILD_WITH_HELPVIEWER)");
#endif
}

//-------------------------------------------------------------------------------------
//! floating windows of the docking system: a script shows its menu bar while it is floating;
//! a dock widget of a plugin can start as floating window
void DockSelfTest::testFloating()
{
    AdsDockHost* host = m_mainWin->dockHost();

    for (int i = 0; i < 2; ++i)
    {
        m_seo->newScript();
    }

    wait();

    ScriptDockWidget* dock = originDock();

    if (!dock)
    {
        check("floating: a script window exists", false);
        return;
    }

    // the menu bar of the script window (the main window has another one)
    QMenuBar* menuBar = dock->findChild<QMenuBar*>();
    check(
        "floating: a docked script window does not show its menu bar",
        menuBar && !menuBar->actions().isEmpty() && !menuBar->isVisible() && !host->isFloating(dock));

    const QList<QToolBar*> toolBars = static_cast<QWidget*>(dock)->findChildren<QToolBar*>();
    const int dockedIconSize = toolBars.isEmpty() ? 0 : toolBars[0]->iconSize().height();
    const int largeIconSize = dock->style()->pixelMetric(QStyle::PM_ToolBarIconSize);

    host->floatDock(dock);
    wait(400);

    if (!toolBars.isEmpty() && largeIconSize > dockedIconSize)
    {
        check(
            "floating: the toolbar icons of a floating script window are large",
            toolBars[0]->iconSize().height() == largeIconSize,
            QString("docked %1 px, floating %2 px, large %3 px")
                .arg(dockedIconSize)
                .arg(toolBars[0]->iconSize().height())
                .arg(largeIconSize));
    }
    else
    {
        skip("floating (icon size)", "the style has no larger toolbar icons");
    }
    check("floating: the script window is a floating window of the docking system", host->isFloating(dock));
    check("floating: the script window is still docked for itom (no own window mode)", dock->docked());
    check(
        "floating: the floating script window is visible and shows its menu bar",
        static_cast<QWidget*>(dock)->isVisible() && menuBar && menuBar->isVisible());

    host->moveToDocumentArea(dock);
    wait(400);
    check(
        "floating: docked again, the toolbar icons are small again",
        toolBars.isEmpty() || toolBars[0]->iconSize().height() == dockedIconSize);
    check(
        "floating: docked again, the script window hides its menu bar",
        !host->isFloating(dock) && static_cast<QWidget*>(dock)->isVisible() && menuBar &&
            !menuBar->isVisible());

    // the tabs of the docking system follow the application style (e.g. a dark style)
    const QColor textColor = m_mainWin->palette().color(QPalette::WindowText);
    bool tabFound = false;
    bool tabColorOk = true;

    foreach (const QLabel* label, m_mainWin->findChildren<QLabel*>())
    {
        const QWidget* tab = label->parentWidget();

        if (tab && tab->inherits("ads::CDockWidgetTab") && tab->property("activeTab").toBool())
        {
            tabFound = true;
            tabColorOk &= (label->palette().color(QPalette::WindowText) == textColor);
        }
    }

    check(
        "style: the active tabs of the docking system have the text color of the main window",
        tabFound && tabColorOk);

    // dock widget of a plugin, whose default style is floating (see AddInManager)
    QDockWidget* pluginDock = new QDockWidget("self test floating dock");
    pluginDock->setObjectName("itomDockSelfTestFloatingDock");
    pluginDock->setWidget(new QLabel("content", pluginDock));
    pluginDock->setProperty("itomStartFloating", true);
    m_mainWin->addExternalDockWidget((int)Qt::RightDockWidgetArea, pluginDock);
    wait(400);

    ads::CDockWidget* adsDock = qobject_cast<ads::CDockWidget*>(adsDockOf(pluginDock->objectName()));
    check(
        "floating: a dock widget with the default style 'floating' starts as floating window",
        adsDock && adsDock->isInFloatingContainer() && pluginDock->isVisible());

    m_mainWin->removeExternalDockWidget(pluginDock);
    wait();
    delete pluginDock;
    wait();
}

//-------------------------------------------------------------------------------------
//! sessions of older itom versions contain script windows with several tabs. They are restored
//! with one script window (one tab of the docking system) per script.
void DockSelfTest::testOldSessionWithSeveralTabs()
{
    QStringList filenames;
    QList<ito::ScriptEditorStorage> states;

    for (int i = 0; i < 2; ++i)
    {
        const QString filename =
            QDir::temp().absoluteFilePath(QString("itom_dockselftest_oldsession%1.py").arg(i));
        QFile file(filename);

        if (!file.open(QIODevice::WriteOnly | QIODevice::Text))
        {
            skip("old session", "the temporary file could not be written");
            return;
        }

        file.write("x = 1\n");
        file.close();
        filenames << filename;

        ito::ScriptEditorStorage storage;
        storage.filename = filename;
        storage.firstVisibleLine = 0;
        states << storage;
    }

    {
        // one script window with two tabs, like it was saved by older versions. The list of
        // the recently used files is not read again (it is written from memory afterwards).
        QSettings settings(AppManagement::getSettingsFile(), QSettings::IniFormat);
        settings.beginGroup("ScriptEditorOrganizer");
        settings.remove("lastScriptWidgets");
        settings.remove("scriptWidgets");
        settings.beginWriteArray("scriptWidgets");
        settings.setArrayIndex(0);
        settings.setValue("objectName", "scriptEditorOldSession");
        settings.setValue("docked", true);
        settings.setValue("currentIndex", 0);
        settings.setValue("state", QVariant::fromValue<QList<ito::ScriptEditorStorage>>(states));
        settings.endArray();
        settings.endGroup();
        settings.sync();
    }

    m_seo->restoreScriptState();
    wait(600);

    ScriptDockWidget* d0 = dockOfFile(filenames[0]);
    ScriptDockWidget* d1 = dockOfFile(filenames[1]);

    check("old session: both scripts are restored", d0 && d1 && scriptDocks().size() == 2);

    if (d0 && d1)
    {
        check(
            "old session: every script has its own script window",
            d0 != d1 && d0->getTabCount() == 1 && d1->getTabCount() == 1);
        check(
            "old session: the first script keeps the saved name of the window",
            d0->objectName() == "scriptEditorOldSession");

        ads::CDockWidget* a0 = qobject_cast<ads::CDockWidget*>(adsDockOf(d0->objectName()));
        ads::CDockWidget* a1 = qobject_cast<ads::CDockWidget*>(adsDockOf(d1->objectName()));
        check(
            "old session: both scripts are tabs of one group",
            a0 && a1 && a0->dockAreaWidget() && a0->dockAreaWidget() == a1->dockAreaWidget());
    }

    // leave an empty session
    cleanup();
    m_seo->saveScriptState();

    foreach (const QString& filename, filenames)
    {
        QFile::remove(filename);
    }
}

//-------------------------------------------------------------------------------------
//! the toolboxes can be hidden and shown by their actions of the view menu
void DockSelfTest::testToolViewActions()
{
    const QList<QAction*> actions = m_mainWin->dockHost()->toolViewActions();
    check("view actions: the toolboxes have view actions", !actions.isEmpty());

    QAction* action = nullptr;
    ads::CDockWidget* adsDock = nullptr;

    // a toolbox, that is currently visible
    foreach (QWidget* w, QApplication::allWidgets())
    {
        ads::CDockWidget* d = qobject_cast<ads::CDockWidget*>(w);

        if (d && actions.contains(d->toggleViewAction()) && !d->isClosed() && d->isVisible())
        {
            adsDock = d;
            action = d->toggleViewAction();
            break;
        }
    }

    if (!action)
    {
        check("view actions: a visible toolbox exists", false);
        return;
    }

    AbstractDockWidget* toolbox = nullptr;

    foreach (QWidget* w, QApplication::allWidgets())
    {
        AbstractDockWidget* d = qobject_cast<AbstractDockWidget*>(w);

        if (d && d->objectName() == adsDock->objectName())
        {
            toolbox = d;
        }
    }

    check("view actions: the action of a visible toolbox is checked", action->isChecked());
    action->trigger();
    wait();
    check(
        "view actions: the action hides the toolbox",
        adsDock->isClosed() && !action->isChecked() && toolbox &&
            !static_cast<QWidget*>(toolbox)->isVisible());

    action->trigger();
    wait();
    check(
        "view actions: the action shows the toolbox again",
        !adsDock->isClosed() && action->isChecked() && toolbox &&
            static_cast<QWidget*>(toolbox)->isVisible());
}

//-------------------------------------------------------------------------------------
//! 'reset layout' shows hidden toolboxes again and puts all scripts into one tab group
void DockSelfTest::testResetLayout()
{
    for (int i = 0; i < 3; ++i)
    {
        m_seo->newScript();
    }

    wait();

    ScriptDockWidget* origin = originDock();
    ScriptDockWidget* left = moveNextDock(Qt::LeftDockWidgetArea, nullptr);
    ScriptDockWidget* bottom = moveNextDock(Qt::BottomDockWidgetArea, nullptr);
    const QList<QAction*> actions = m_mainWin->dockHost()->toolViewActions();
    QAction* action = nullptr;

    foreach (QAction* a, actions)
    {
        if (a->isChecked())
        {
            action = a;
            break;
        }
    }

    if (!origin || !left || !bottom || !action)
    {
        check("reset layout: preparation", false);
        return;
    }

    action->trigger(); // hide one toolbox
    wait();
    check("reset layout: a toolbox is hidden before", !action->isChecked());

    ads::CDockWidget* a0 = qobject_cast<ads::CDockWidget*>(adsDockOf(origin->objectName()));
    ads::CDockWidget* a1 = qobject_cast<ads::CDockWidget*>(adsDockOf(left->objectName()));
    ads::CDockWidget* a2 = qobject_cast<ads::CDockWidget*>(adsDockOf(bottom->objectName()));

    check(
        "reset layout: the scripts are in different tab groups before",
        a0 && a1 && a2 && a0->dockAreaWidget() != a1->dockAreaWidget() &&
            a0->dockAreaWidget() != a2->dockAreaWidget() &&
            a1->dockAreaWidget() != a2->dockAreaWidget());

    QMetaObject::invokeMethod(m_mainWin, "mnuResetLayout");
    wait(400);

    check("reset layout: the hidden toolbox is visible again", action->isChecked());

    check(
        "reset layout: all scripts are still open",
        a0 && a1 && a2 && !a0->isClosed() && !a1->isClosed() && !a2->isClosed() &&
            scriptDocks().size() == 3);
    check(
        "reset layout: all scripts are tabs of one group",
        a0 && a1 && a2 && a0->dockAreaWidget() && a0->dockAreaWidget() == a1->dockAreaWidget() &&
            a1->dockAreaWidget() == a2->dockAreaWidget());
}

//-------------------------------------------------------------------------------------
//! first run of the session test: opens three scripts, arranges them and closes itom
void DockSelfTest::runSession1()
{
    QSettings data(sessionDataFile(), QSettings::IniFormat);
    data.clear();

    for (int i = 0; i < 3; ++i)
    {
        QFile file(sessionScriptFile(i));

        if (file.open(QIODevice::WriteOnly | QIODevice::Text))
        {
            file.write("x = 1\n");
            file.close();
        }

        m_seo->openScript(sessionScriptFile(i), nullptr);
        wait(300);
    }

    ScriptDockWidget* d0 = dockOfFile(sessionScriptFile(0));
    ScriptDockWidget* d1 = dockOfFile(sessionScriptFile(1));
    ScriptDockWidget* d2 = dockOfFile(sessionScriptFile(2));
    check(
        "session 1: three scripts are open in three script windows",
        d0 && d1 && d2 && d0 != d1 && d1 != d2 && scriptDocks().size() == 3);

    if (d0 && d1 && d2)
    {
        AdsDockHost* host = m_mainWin->dockHost();
        host->moveToArea(d1, Qt::LeftDockWidgetArea);
        host->split(d0, d2, Qt::BottomDockWidgetArea);
        wait(400);

        const QList<ScriptDockWidget*> docks = QList<ScriptDockWidget*>() << d0 << d1 << d2;

        for (int i = 0; i < 3; ++i)
        {
            check(
                QString("session 1: script %1 is visible").arg(i),
                static_cast<QWidget*>(docks[i])->isVisible());
            data.setValue(QString("rect%1").arg(i), globalRect(docks[i]));
        }

        check(
            "session 1: the scripts are at different positions",
            globalRect(d0) != globalRect(d1) && globalRect(d0) != globalRect(d2));
    }

    // itom is closed like by a user. The question 'Do you really want to exit?' is disabled
    // for this and set to its old value again by the second run.
    QSettings settings(AppManagement::getSettingsFile(), QSettings::IniFormat);
    settings.beginGroup("MainWindow");
    data.setValue("askBeforeClose", settings.value("askBeforeClose", true));
    settings.setValue("askBeforeClose", false);
    settings.endGroup();
    settings.sync();

    data.setValue("failed", m_failed);
    data.sync();

    report(-1);
    m_mainWin->close();
}

//-------------------------------------------------------------------------------------
//! second run of the session test: the scripts of the first run are open at the same positions
void DockSelfTest::runSession2()
{
    QSettings data(sessionDataFile(), QSettings::IniFormat);

    if (!data.contains("failed"))
    {
        check("session 2: the first run (selftest=dockSession1) has been executed before", false);
        return;
    }

    {
        QSettings settings(AppManagement::getSettingsFile(), QSettings::IniFormat);
        settings.beginGroup("MainWindow");
        settings.setValue("askBeforeClose", data.value("askBeforeClose", true));
        settings.endGroup();
    }

    check("session 2: the first run had no failed cases", data.value("failed").toInt() == 0);
    check(
        "session 2: three script windows are restored",
        scriptDocks().size() == 3,
        QString("%1 windows").arg(scriptDocks().size()));

    for (int i = 0; i < 3; ++i)
    {
        ScriptDockWidget* dock = dockOfFile(sessionScriptFile(i));
        const QRect expected = data.value(QString("rect%1").arg(i)).toRect();

        if (!dock)
        {
            check(QString("session 2: script %1 is open").arg(i), false);
            continue;
        }

        const QRect r = globalRect(dock);
        check(
            QString("session 2: script %1 is in its own window at its old position").arg(i),
            dock->getTabCount() == 1 && static_cast<QWidget*>(dock)->isVisible() &&
                qAbs(r.left() - expected.left()) <= 6 && qAbs(r.top() - expected.top()) <= 6 &&
                qAbs(r.width() - expected.width()) <= 6 &&
                qAbs(r.height() - expected.height()) <= 6,
            QString("%1,%2 %3x%4 instead of %5,%6 %7x%8")
                .arg(r.left())
                .arg(r.top())
                .arg(r.width())
                .arg(r.height())
                .arg(expected.left())
                .arg(expected.top())
                .arg(expected.width())
                .arg(expected.height()));
    }

    // leave an empty session
    cleanup();
    m_seo->saveScriptState();
    QFile::remove(sessionDataFile());

    for (int i = 0; i < 3; ++i)
    {
        QFile::remove(sessionScriptFile(i));
    }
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

    check(
        "newScript: every script has its own script window",
        docks.size() == 6,
        QString("%1 windows").arg(docks.size()));

    ScriptDockWidget* origin = originDock();
    check("newScript: a script window is visible", origin && static_cast<QWidget*>(origin)->isVisible());

    if (origin)
    {
        const QTabBar* tabBar = origin->findChild<QTabBar*>();
        check(
            "newScript: the own tab bar of a script window with one script is hidden",
            tabBar && !tabBar->isVisible());
    }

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
        const int countBefore = scriptDocks().size();
        ScriptDockWidget* dock = moveNextDock(c.area, nullptr);
        const QString name = QString("move script to the %1 side").arg(c.name);

        if (!dock || scriptDocks().size() != countBefore)
        {
            check(name + ": the script window is moved", false);
            continue;
        }

        check(
            name + ": the new script window is docked and visible",
            dock->docked() && static_cast<QWidget*>(dock)->isVisible());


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

    ScriptDockWidget* dock = moveNextDock(Qt::RightDockWidgetArea, target);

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

    // floating windows are done by the docking system only
    check("undock: the request is ignored, the script window is still docked", dock->docked());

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

    check(
        "dock again: the script window is still hosted by the docking system",
        m_mainWin->dockHost() && m_mainWin->dockHost()->contains(dock));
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

    AdsDockHost* host = m_mainWin->dockHost();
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

    // plugins use this signal (ito::AddInBase::dockWidgetVisibilityChanged)
    QList<bool> visibilityChanges;
    connect(dock, &QDockWidget::visibilityChanged, this, [&visibilityChanges](bool visible) {
        visibilityChanges << visible;
    });

    dock->hide();
    wait();
    check("external dock widget: it can be hidden", !dock->isVisible());
    check(
        "external dock widget: visibilityChanged(false) is emitted, if it is hidden",
        !visibilityChanges.isEmpty() && visibilityChanges.last() == false);

    check("external dock widget: its view action is unchecked then", viewAction && !viewAction->isChecked());

    if (viewAction)
    {
        viewAction->trigger(); // show it again by the view action
        wait();
        check("external dock widget: the view action shows it again", dock->isVisible());
        check(
            "external dock widget: visibilityChanged(true) is emitted, if it is shown",
            !visibilityChanges.isEmpty() && visibilityChanges.last() == true);
    }

    disconnect(dock, &QDockWidget::visibilityChanged, this, nullptr);
    m_mainWin->removeExternalDockWidget(dock);
    wait();

    check("external dock widget: it is not hosted any more after its removal", host && !host->containsPlain(dock));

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
    ScriptDockWidget* right = left ? moveNextDock(Qt::RightDockWidgetArea, left) : nullptr;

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

    cleanup();
    QFile::remove(filename);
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

    ScriptDockWidget* dock = dockOfFile(filename);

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

        // the popup list of a narrow box is as wide as its longest entry
        bool popupTested = false;

        foreach (QComboBox* combo, dock->findChildren<QComboBox*>())
        {
            if (combo->count() == 0 || !combo->isVisible() || !combo->isEnabled())
            {
                continue;
            }

            combo->resize(60, combo->height());
            const int contentWidth = combo->view()->sizeHintForColumn(0);
            combo->showPopup();
            wait(200);
            const int popupWidth = combo->view()->minimumWidth();
            combo->hidePopup();
            wait(100);
            check(
                "minimum width: the popup list of a narrow box shows the full names",
                contentWidth > 60 && popupWidth >= contentWidth,
                QString("box 60 px, names %1 px, popup %2 px").arg(contentWidth).arg(popupWidth));
            popupTested = true;
            break;
        }

        if (!popupTested)
        {
            skip("minimum width (popup list)", "no class or method box with entries is visible");
        }
    }

    cleanup();
    QFile::remove(filename);
}

//-------------------------------------------------------------------------------------
//! a new script window shares the space equally with the existing ones
void DockSelfTest::testEqualSizes()
{
    for (int i = 0; i < 4; ++i)
    {
        m_seo->newScript();
    }

    wait();

    ScriptDockWidget* origin = originDock();
    ScriptDockWidget* right1 = moveNextDock(Qt::RightDockWidgetArea, origin);

    if (!origin || !right1)
    {
        check("equal sizes: preparation", false);
        return;
    }

    check(
        "equal sizes: two script windows side by side have the same width",
        qAbs(globalRect(origin).width() - globalRect(right1).width()) <= 4,
        QString("%1 and %2 px").arg(globalRect(origin).width()).arg(globalRect(right1).width()));

    ScriptDockWidget* right2 = moveNextDock(Qt::RightDockWidgetArea, right1);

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

    ScriptDockWidget* below = moveNextDock(Qt::BottomDockWidgetArea, origin);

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
}

//-------------------------------------------------------------------------------------
//! the saved layout of the docking system can be restored
void DockSelfTest::testLayoutRoundTrip()
{
    AdsDockHost* host = m_mainWin->dockHost();

    for (int i = 0; i < 3; ++i)
    {
        m_seo->newScript();
    }

    wait();

    ScriptDockWidget* origin = originDock();
    ScriptDockWidget* left = moveNextDock(Qt::LeftDockWidgetArea, nullptr);
    ScriptDockWidget* bottom = moveNextDock(Qt::BottomDockWidgetArea, nullptr);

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
}

} // end namespace ito
