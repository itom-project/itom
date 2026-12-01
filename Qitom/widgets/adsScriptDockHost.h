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
#include <qobject.h>
#include <qpointer.h>

class QWidget;

namespace ads {
class CDockManager;
class CDockWidget;
} // namespace ads

namespace ito {

class AbstractDockWidget;

//! Hosts dock widgets of itom in the Qt Advanced Docking System (ADS).
/*!
    This class is only compiled, if itom is built with BUILD_WITH_ADS. It owns one
    ads::CDockManager, that is shown in the central area of the main window. Every docked
    AbstractDockWidget, that is added to this host, is the content of one ADS dock widget.
    ADS is then responsible for moving, splitting, tabbing and floating these widgets.

    The undocked state of AbstractDockWidget (floatingWindow) is not changed: an undocked
    widget is a normal window and its ADS dock widget is closed (hidden) meanwhile.
*/
class AdsScriptDockHost : public QObject
{
    Q_OBJECT

public:
    explicit AdsScriptDockHost(QWidget* parent = nullptr);
    ~AdsScriptDockHost();

    //! the widget of the dock manager. Put it into a layout or splitter.
    QWidget* widget() const;

    //! adds a dock. If the area is the top area (default of new script windows), the dock is
    //! added as tab to the existing docks, else to the given outer area.
    void addDock(AbstractDockWidget* dock, Qt::DockWidgetArea area);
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

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct Entry
    {
        ads::CDockWidget* adsDock = nullptr;
        QWidget* holder = nullptr;
    };

    ads::CDockWidget* adsDockOf(const AbstractDockWidget* dock) const;
    void updateTitle(AbstractDockWidget* dock);
    void equalizeSplitterOf(ads::CDockWidget* adsDock);
    void syncViews();
    void updateManagerVisibility();

    QPointer<ads::CDockManager> m_manager;
    QHash<AbstractDockWidget*, Entry> m_entries;
    bool m_updating;
};

} // end namespace ito
