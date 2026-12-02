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

#include <qbytearray.h>
#include <qhash.h>
#include <qlist.h>
#include <qobject.h>
#include <qpointer.h>

class QAction;
class QDockWidget;
class QWidget;

namespace ads {
class CDockAreaWidget;
class CDockManager;
class CDockWidget;
} // namespace ads

namespace ito {

class AbstractDockWidget;

//! Docking system of the main window, based on the Qt Advanced Docking System (ADS).
/*!
    This class owns one ads::CDockManager, that is the content of the main window. It is the
    only place of itom, that uses classes of ADS:

    - the console is the fixed central widget (setCentralWidget),
    - built-in toolboxes, dock widgets of plugins and of user interfaces are 'tools' at the
      sides of the dock manager,
    - script editors and figures are 'documents'. New documents are tabs above the console.

    Every docked AbstractDockWidget, that is added to this host, is the content of one ADS
    dock widget (see AbstractDockWidget::setDockContainer). ADS is responsible for moving,
    splitting, tabbing and floating these dock widgets and for saving the layout.

    Figures keep the undocked state of AbstractDockWidget (floatingWindow): an undocked figure
    is a normal window and its ADS dock widget is closed (hidden) meanwhile.
*/
class AdsDockHost : public QObject
{
    Q_OBJECT

public:
    explicit AdsDockHost(QWidget* parent = nullptr);
    ~AdsDockHost();

    //! the widget of the dock manager. Put it into a layout or splitter.
    QWidget* widget() const;

    //! kind of a dock
    enum DockKind
    {
        Document, /*!< e.g. a script window. New documents are tabs next to the other documents. A document is closed by its close button. */
        Tool      /*!< a toolbox at the sides of the dock manager. A tool is only hidden by its close button and is listed in toolViewActions. */
    };

    //! sets the fixed widget in the center of the dock manager (e.g. the console). It has no
    //! title bar and cannot be moved or closed. Call this before the first dock is added.
    void setCentralWidget(QWidget* widget, const QString& objectName);

    //! adds a dock.
    /*!
        Document: if the area is the top area (default of new script windows), the dock is added
        as tab to the other documents (or above the central widget), else at this side of the
        central widget.

        Tool: the dock is added to the given side of the dock manager, below (or right of) the
        tool, that has been added to this side before.
    */
    /*!
        \param hostHandlesFloating if false, the dock keeps its own undocked window mode (figures)
    */
    void addDock(
        AbstractDockWidget* dock,
        Qt::DockWidgetArea area,
        DockKind kind = Document,
        bool hostHandlesFloating = true);

    //! adds a dock widget, that is not an AbstractDockWidget (e.g. the dock widget of a plugin or
    //! of a user interface, that is created by python), as tool to the given side. If its dynamic
    //! property "itomStartFloating" is true, it is added as floating window instead.
    void addPlainDock(QDockWidget* dock, Qt::DockWidgetArea area);
    void removePlainDock(QDockWidget* dock);
    bool containsPlain(const QDockWidget* dock) const;

    //! sets the width of the tool columns left and right of the central widget in pixels
    void setSideWidths(int pixels);

    //! the actions to show or hide the tools (in the order of their creation)
    QList<QAction*> toolViewActions() const;

    //! moves an existing document to the place of a new document (see addDock, top area)
    void moveToDocumentArea(AbstractDockWidget* dock);

    //! moves all docked documents to the place of a new document (used to reset the layout)
    void moveAllToDocumentArea();

    //! detaches the dock: it becomes a floating window of the docking system
    void floatDock(AbstractDockWidget* dock);

    //! enables the drop preview for files, that are dragged over this dock (e.g. a script)
    /*!
        While files are dragged over the dock (e.g. from the file system toolbox), a preview
        shows where the dropped files will be placed: as new tab of this dock (center) or
        next to it (left, right, top or bottom quarter of the dock). The dock itself has to
        accept the drop and to open the files. The docks, that are added during the drop,
        are moved to the previewed position afterwards.
    */
    void setFileDropPreview(AbstractDockWidget* dock, bool enabled);

    //! the toolbars of this dock are shown as shared toolbars of the main window
    /*!
        The own toolbars of such a dock are hidden, while it is docked in the main window.
        The signal sharedToolBarSourceChanged tells, which of these docks is the current
        one. Its toolbar actions have to be shown in toolbars of the main window then.
        A dock in a floating window of the docking system shows its own toolbars.
    */
    void setSharedToolBars(AbstractDockWidget* dock, bool enabled);

    //! current dock with shared toolbars (see setSharedToolBars) or nullptr
    AbstractDockWidget* sharedToolBarSource() const;

    //! true, if the dock is part of a floating window of the docking system
    bool isFloating(const AbstractDockWidget* dock) const;
    void removeDock(AbstractDockWidget* dock);
    bool contains(const AbstractDockWidget* dock) const;

    //! moves an existing dock to an outer area of the dock manager
    void moveToArea(AbstractDockWidget* dock, Qt::DockWidgetArea area);

    //! moves an existing dock next to target (at the given side of target)
    void split(AbstractDockWidget* target, AbstractDockWidget* dock, Qt::DockWidgetArea side);

    //! moves an existing dock as tab into the dock area of target
    void tabify(AbstractDockWidget* target, AbstractDockWidget* dock);

    QByteArray saveState() const;
    bool restoreState(const QByteArray& state);

signals:
    //! the current dock with shared toolbars or one of its toolbars changed (dock can be nullptr)
    void sharedToolBarSourceChanged(ito::AbstractDockWidget* dock);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct Entry
    {
        ads::CDockWidget* adsDock = nullptr;
        QWidget* holder = nullptr;
        DockKind kind = Document;
        bool floatingByHost = true; //!< false: the dock has its own undocked window mode
        bool fileDropPreview = false; //!< see setFileDropPreview
        bool sharedToolBars = false; //!< see setSharedToolBars
    };

    friend class AdsFileDragFilter;
    bool fileDragEvent(QObject* receiver, QEvent* event);
    void hideFileDropPreview();

    static QString themeStyleSheet(QWidget* reference);
    void placeDocument(ads::CDockWidget* adsDock, Qt::DockWidgetArea area);
    void placeTool(ads::CDockWidget* adsDock, Qt::DockWidgetArea area);
    ads::CDockAreaWidget* documentTabArea(const ads::CDockWidget* exclude) const;

    ads::CDockWidget* adsDockOf(const AbstractDockWidget* dock) const;
    void updateTitle(AbstractDockWidget* dock);
    void equalizeSplitterOf(ads::CDockWidget* adsDock);
    void forgetDock(AbstractDockWidget* dock, bool dockIsAlive);
    void applySideWidths();
    void forgetPlainDock(QDockWidget* dock, bool dockIsAlive);
    void syncViews();
    void syncMenuBars();
    void updateManagerVisibility();

    QPointer<ads::CDockManager> m_manager;
    QHash<AbstractDockWidget*, Entry> m_entries;
    QHash<QDockWidget*, Entry> m_plainEntries;                //!< dock widgets, that are no AbstractDockWidget
    QList<QDockWidget*> m_plainOrder;
    QList<AbstractDockWidget*> m_order;                       //!< docks in the order of their creation
    QPointer<ads::CDockWidget> m_centralDock;                 //!< dock of the central widget or nullptr
    QHash<int, QPointer<ads::CDockWidget>> m_lastToolOfSide;  //!< last tool, that has been added to a side (Qt::DockWidgetArea)
    bool m_updating;
    QPointer<QWidget> m_dropPreview;          //!< preview of the position of dropped files
    AbstractDockWidget* m_lastActivated = nullptr; //!< dock, that has been activated at last (only valid if contained in m_entries)
    AbstractDockWidget* m_sharedSource = nullptr; //!< see sharedToolBarSource (only valid if contained in m_entries)
    bool m_sharedSourceDirty = false; //!< m_sharedSource has been removed, the new one is not announced yet
    AbstractDockWidget* m_dropTarget = nullptr; //!< dock below the dragged files (only valid if contained in m_entries)
    Qt::DockWidgetArea m_dropSide = Qt::NoDockWidgetArea; //!< side of m_dropTarget or NoDockWidgetArea for a new tab
    int m_pendingSideWidth = 0; //!< width of the tool columns, that has to be applied (0: nothing to do)
};

} // end namespace ito
