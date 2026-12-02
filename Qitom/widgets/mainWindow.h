/* ********************************************************************
    itom software
    URL: http://www.uni-stuttgart.de/ito
    Copyright (C) 2023, Institut für Technische Optik (ITO),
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

#include "workspaceDockWidget.h"
#include "callStackDockWidget.h"
#include "scriptDockWidget.h"
#include "consoleWidget.h"
#include "AIManagerWidget.h"
#include "fileSystemDockWidget.h"
#include "breakPointDockWidget.h"
#include "bookmarkDockWidget.h"
#include "helpDockWidget.h"
#include "lastCommandDockWidget.h"
//#include "pythonMessageDockWidget.h"
#include "userManagement.h"

#include <qtableview.h>
#include <qprocess.h>
#include <qsplitter.h>

#include "../organizer/helpSystem.h"

#include <qsharedpointer.h>


namespace ito {

class WidgetInfoBox; //forward declaration
class AdsDockHost; //forward declaration

#ifdef ITOM_USEHELPVIEWER
class HelpViewer; //forward declaration
#endif

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    MainWindow();
    ~MainWindow();

	ito::RetVal addCentralWidget(QWidget *widget);
    FileSystemDockWidget* m_fileSystemDock;

    void scriptEditorOrganizerAvailable();

    //! keeps the current layout of all docked toolboxes and script editors for the next session
    /*!
        Has to be called while all script editors are still open, since they are closed
        before the main window is destroyed. The kept layout is written to the settings
        file in the destructor of the main window.
    */
    void keepLayoutStateForNextSession();

    //! discards a layout kept by keepLayoutStateForNextSession, e.g. if closing itom was cancelled
    void discardKeptLayoutState();

protected:
    void closeEvent(QCloseEvent *event);
    void resizeEvent(QResizeEvent * event);
    void moveEvent (QMoveEvent * event);

    inline bool pythonBusy() const { return m_pythonBusy; }                    /*!<  returns if python is busy (true) */
    inline bool pythonDebugMode() const { return m_pythonDebugMode; }          /*!<  returns if python is in debug mode (true) */
    inline bool pythonInWaitingMode() const { return m_pythonInWaitingMode; }  /*!<  returns if python is in waiting mode (true) \sa m_pythonInWaitingMode */

private:
    void createActions();
    void createMenus();
    void createToolBars();
    void createStatusBar();
    void updateMenus();
    void updatePythonActions();

    void getMenuHandlesRecursively(const QMenu *parent, QSharedPointer<QVector<size_t> > menuHandles);
    QAction* searchActionRecursively(const size_t menuHandle, const QMenu *parent);

    ConsoleWidget *m_console;

    QVBoxLayout *m_contentLayout;
	QSplitter *m_contentSplitter;

    BreakPointDockWidget  *m_breakPointDock;
    BookmarkDockWidget    *m_bookmarkDock;
    LastCommandDockWidget *m_lastCommandDock;
    HelpDockWidget        *m_helpDock;
    WorkspaceDockWidget   *m_globalWorkspaceDock;
    WorkspaceDockWidget   *m_localWorkspaceDock;
    CallStackDockWidget   *m_callStackDock;


    AIManagerWidget* m_pAIManagerWidget;

    QMap<QString, QToolBar*> m_userDefinedToolBars;
    QList<QToolBar*> m_sharedScriptToolBars; /*!< toolbars of the main window that show the toolbar actions of the current script */
    QMap<QString, QMenu* > m_userDefinedRootMenus;
    unsigned int m_userDefinedActionCounter;

    QAction *m_appFileNew;
    QAction *m_appFileOpen;
    QAction *m_aboutQt;
    QAction *m_aboutQitom;
    QAction* m_copyLog;

    QMap<QString, QAction*> m_actions;

    QMenu *m_pMenuFigure;
    QMenu *m_pShowOpenFigure;
    QMenu *m_pMenuHelp;
    QMenu *m_pMenuFile;
    QMenu *m_plastFilesMenu;
    QMenu *m_pMenuPython;
    QMenu *m_pMenuReloadModule;
    QMenu *m_pMenuView;

    HelpSystem *m_pHelpSystem;

    //!< label for showing current directory in status bar
    QLabel *m_pStatusLblCurrentDir;

    //!< label for showing the busy status of python (hidden, if python is currently not working) in the status bar
	QLabel *m_pStatusLblPythonBusy;

    //!< label for showing basic information about the script, that has currently the focus, in the status bar
    QLabel *m_pStatusLblScriptInfo;

#ifdef ITOM_USEHELPVIEWER
    QPointer<HelpViewer> m_helpViewer;
#endif

    QRect m_geometryNormalState;

    bool m_pythonBusy;                  /*!<  if true, python is busy right now */
    bool m_pythonDebugMode;             /*!<  if true, python is in debug mode right now */
    bool m_pythonInWaitingMode;         /*!<  if true, python is in debug mode but waiting for next user command (e.g. the debugger waits at a breakpoint) */
    bool m_isFullscreen;

    QMap<QString, QPointer<WidgetInfoBox> > m_infoBoxWidgets;

    //! version of the saved dock / toolbar layout (QMainWindow::saveState).
    /*!
        Increase this number, if built-in dock widgets or toolbars are added, removed or
        renamed. Saved layouts with another version are then ignored and the default
        layout is used, instead of restoring an outdated and possibly scrambled layout.
    */
    static const int LayoutStateVersion = 1;

    QByteArray m_defaultLayoutState; /*!< layout after the creation of all built-in docks, used to reset the layout */
    QByteArray m_keptLayoutState;    /*!< layout kept for the next session, see keepLayoutStateForNextSession */

    void addToolDock(Qt::DockWidgetArea area, AbstractDockWidget* dock);
    void tabifyToolDocks(AbstractDockWidget* first, AbstractDockWidget* second);

    AdsDockHost* m_dockHost = nullptr; /*!< docking system of the main window (Qt Advanced Docking System) */
    QByteArray m_keptAdsState;         /*!< like m_keptLayoutState for the layout of the docking system */
    QByteArray m_defaultAdsState;      /*!< like m_defaultLayoutState for the layout of the docking system */

public:
    //! docking system of the main window
    inline AdsDockHost* dockHost() const { return m_dockHost; }

    //! restores the layout of the docking system of the last session. Call this after the
    //! script editors of the last session have been loaded.
    void restoreDockLayout();

private:

signals:
    void mainWindowCloseRequest(bool considerPythonBusy);  /*!<  signal emitted if user would like to close the main window and therefore the entire application */
    void pythonDebugCommand(tPythonDbgCmd cmd); /*!<  will be received by PythonThread, directly */
    void pythonSetAutoReloadSettings(bool enabled, bool checkFile, bool checkCmd, bool checkFct);

public slots:
    void addAbstractDock(AbstractDockWidget* dockWidget, Qt::DockWidgetArea area = Qt::TopDockWidgetArea);
    void sharedToolBarSourceChanged(ito::AbstractDockWidget* dock);

    //! adds or removes a dock widget, that is not an AbstractDockWidget (dock widget of a plugin or
    //! of a user interface, that is created by python). The area is a Qt::DockWidgetArea. These
    //! slots are also invoked by name from the AddInManager library.
    void addExternalDockWidget(int area, QDockWidget* dockWidget);
    void removeExternalDockWidget(QDockWidget* dockWidget);
    void removeAbstractDock(AbstractDockWidget* dockWidget);

    void pythonStateChanged(tPythonTransitions pyTransition);

    void setStatusText(QString message, int timeout);

    ito::RetVal addToolbarButton(const QString &toolbarName, const QString &buttonName, const QString &buttonIconFilename, const QString &pythonCode, QSharedPointer<size_t> buttonHandle, ItomSharedSemaphore *waitCond = NULL);
    ito::RetVal removeToolbarButton(const QString &toolbarName, const QString &buttonName, QSharedPointer<QVector<size_t> > buttonHandles, bool showMessage = true, ItomSharedSemaphore *waitCond = nullptr);
    ito::RetVal removeToolbarButton(const size_t buttonHandle, bool showMessage = true, ItomSharedSemaphore *waitCond = nullptr);

    ito::RetVal addMenuElement(int typeID, const QString &key, const QString &name, const QString &code, const QString &buttonIconFilename, QSharedPointer<size_t> menuHandle, bool showMessage = true, ItomSharedSemaphore *waitCond = NULL);
    ito::RetVal removeMenuElement(const QString &key, QSharedPointer<QVector<size_t> > removedMenuHandles, bool showMessage = true, ItomSharedSemaphore *waitCond = NULL);
    ito::RetVal removeMenuElement(const size_t menuHandle, QSharedPointer<QVector<size_t> > removedMenuHandles, bool showMessage = true, ItomSharedSemaphore *waitCond = NULL);

	ito::RetVal dumpToolbarsAndButtons(QSharedPointer<QString> pythonCodeString, ItomSharedSemaphore *waitCond = NULL);

    void pythonRunSelection(QString selectionText);

    void setCursor(const Qt::CursorShape cursor);
    void resetCursor();

    void currentDirectoryChanged();

    void showInfoMessageLine( QString text, QString winKey = "" );

    void showAssistant(const QString& collectionFile = "", const QString& showUrl = "");

	void setCentralWidgetsSizes(const QVector<int> &sizes);

private slots:
    void mnuAboutQitom();
    void mnuCopyLog();
    void mnuExitApplication();

    void mnuNewScript();
    void mnuOpenFile();
    void mnuShowAssistant();
    void mnuShowScriptReference();
    void mnuShowDesigner();
    void mnuShowProperties();
    void mnuShowUserManagement();
    void mnuToggleExecPyCodeByDebugger(bool checked);
    void mnuCloseAllPlots();
    void mnuShowAllPlots();
    void mnuMinimizeAllPlots();
    void mnuResetLayout();

    void mnuScriptStop();
    void mnuScriptContinue();
    void mnuScriptStep();
    void mnuScriptStepOver();
    void mnuScriptStepOut();
    void mnuPyReloadModules();
    void mnuShowLoadedPlugins();
    void mnuPyPipManager();
	void mnuPyTimerManager();

    void mnuPyAutoReloadTriggered(bool checked);

    void helpAssistantError ( QProcess::ProcessError error );
    void designerError ( QProcess::ProcessError error );

    void userDefinedActionTriggered(const QString &pythonCode);

    void pythonAutoReloadChanged(bool enabled, bool checkFile, bool checkCmd, bool checkFct);

    void menuLastFilesAboutToShow();
    void lastFileOpen(const QString &path);
    void openScript(const QString &filename);

    void mnuViewAboutToShow();
    void mnuFigureAboutToShow();
    void raiseFigureByHandle(int handle);

    void scriptStatusBarInformationChanged(
        const QPointer<ScriptDockWidget> sourceDockWidget,
        const QString& encoding,
        int line,
        int column);

};

} //end namespace ito
