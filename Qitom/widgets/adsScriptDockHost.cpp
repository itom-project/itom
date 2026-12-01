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

#include "adsScriptDockHost.h"

#include "abstractDockWidget.h"

#include <DockAreaWidget.h>
#include <DockManager.h>
#include <DockSplitter.h>
#include <DockWidget.h>

#include <qdockwidget.h>
#include <qevent.h>
#include <qlayout.h>

namespace ito {

static const int AdsStateVersion = 1;

//-------------------------------------------------------------------------------------
static ads::DockWidgetArea toAdsArea(Qt::DockWidgetArea area)
{
    switch (area)
    {
    case Qt::LeftDockWidgetArea:
        return ads::LeftDockWidgetArea;
    case Qt::RightDockWidgetArea:
        return ads::RightDockWidgetArea;
    case Qt::BottomDockWidgetArea:
        return ads::BottomDockWidgetArea;
    case Qt::TopDockWidgetArea:
    default:
        return ads::TopDockWidgetArea;
    }
}

//-------------------------------------------------------------------------------------
//! title of the tab: the window title, where the placeholder [*] is replaced by the modified state
static QString tabTitle(const QDockWidget* dock)
{
    // a dock can provide a short title for its tab (e.g. the filename of a script)
    const QString shortTitle = dock->property("dockTabTitle").toString();

    if (!shortTitle.isEmpty())
    {
        return shortTitle;
    }

    QString title = dock->windowTitle();
    title.replace("[*]", dock->isWindowModified() ? "*" : "");
    return title;
}

//-------------------------------------------------------------------------------------
AdsScriptDockHost::AdsScriptDockHost(QWidget* parent /*= nullptr*/) :
    QObject(parent), m_updating(false)
{
    // the configuration has to be set before the dock manager is created
    ads::CDockManager::setConfigFlag(ads::CDockManager::OpaqueSplitterResize, true);
    ads::CDockManager::setConfigFlag(ads::CDockManager::FocusHighlighting, true);
    ads::CDockManager::setConfigFlag(ads::CDockManager::AlwaysShowTabs, true);
    ads::CDockManager::setConfigFlag(ads::CDockManager::FloatingContainerHasWidgetTitle, true);
    // a new dock shares the space equally with the existing docks of the same splitter
    ads::CDockManager::setConfigFlag(ads::CDockManager::EqualSplitOnInsertion, true);

    m_manager = new ads::CDockManager(parent);
    m_manager->setObjectName("itomAdsScriptDockManager");
    m_manager->hide(); // shown with the first docked widget
}

//-------------------------------------------------------------------------------------
AdsScriptDockHost::~AdsScriptDockHost()
{
}

//-------------------------------------------------------------------------------------
QWidget* AdsScriptDockHost::widget() const
{
    return m_manager;
}

//-------------------------------------------------------------------------------------
bool AdsScriptDockHost::contains(const AbstractDockWidget* dock) const
{
    return m_entries.contains(const_cast<AbstractDockWidget*>(dock));
}

//-------------------------------------------------------------------------------------
ads::CDockWidget* AdsScriptDockHost::adsDockOf(const AbstractDockWidget* dock) const
{
    return m_entries.value(const_cast<AbstractDockWidget*>(dock)).adsDock;
}

//-------------------------------------------------------------------------------------
void AdsScriptDockHost::addDock(AbstractDockWidget* dock, Qt::DockWidgetArea area)
{
    if (!dock || !m_manager || m_entries.contains(dock))
    {
        return;
    }

    QDockWidget* qdock = dock; // use the base class methods (they are hidden in AbstractDockWidget)

    Entry entry;
    entry.holder = new QWidget();
    QVBoxLayout* layout = new QVBoxLayout(entry.holder);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    entry.adsDock = new ads::CDockWidget(m_manager, tabTitle(qdock));
    entry.adsDock->setObjectName(dock->objectName());
    entry.adsDock->setIcon(qdock->windowIcon());
    entry.adsDock->setWidget(entry.holder, ads::CDockWidget::ForceNoScrollArea);
    // the minimum size of the content (tool bars, editor) has to be respected by the dock areas
    entry.adsDock->setMinimumSizeHintMode(ads::CDockWidget::MinimumSizeHintFromContent);
    entry.adsDock->setFeature(ads::CDockWidget::CustomCloseHandling, true);
    entry.adsDock->setFeature(ads::CDockWidget::DockWidgetFocusable, true);

    // an existing dock area, where the new dock can be added as tab
    ads::CDockAreaWidget* tabArea = nullptr;

    if (area == Qt::TopDockWidgetArea || area == Qt::NoDockWidgetArea)
    {
        ads::CDockWidget* focused = m_manager->focusedDockWidget();

        if (focused && !focused->isClosed() && !focused->isFloating())
        {
            tabArea = focused->dockAreaWidget();
        }

        if (!tabArea && m_manager->openedDockAreas().size() > 0)
        {
            tabArea = m_manager->openedDockAreas().first();
        }
    }

    if (tabArea)
    {
        m_manager->addDockWidget(ads::CenterDockWidgetArea, entry.adsDock, tabArea);
    }
    else
    {
        m_manager->addDockWidget(toAdsArea(area), entry.adsDock);
        equalizeSplitterOf(entry.adsDock);
    }

    m_entries[dock] = entry;

    ads::CDockWidget* adsDock = entry.adsDock;

    // the close button of ADS has to ask for saving modified scripts...
    connect(adsDock, &ads::CDockWidget::closeRequested, dock, [dock]() {
        QMetaObject::invokeMethod(dock, "close", Qt::QueuedConnection);
    });

    connect(qdock, &QWidget::windowTitleChanged, this, [this, dock]() { updateTitle(dock); });

    connect(dock, &AbstractDockWidget::dockStateChanged, this, [this]() { syncViews(); });

    connect(dock, &QObject::destroyed, this, [this, dock]() { removeDock(dock); });

    dock->installEventFilter(this);
    dock->setDockContainer(entry.holder);
    syncViews();
}

//-------------------------------------------------------------------------------------
void AdsScriptDockHost::removeDock(AbstractDockWidget* dock)
{
    if (!m_entries.contains(dock))
    {
        return;
    }

    const Entry entry = m_entries.take(dock);

    if (m_manager && entry.adsDock)
    {
        // the dock might already be in its destructor. Then, only the pointer value is used.
        if (entry.holder && entry.holder->layout())
        {
            const int idx = entry.holder->layout()->indexOf(static_cast<QWidget*>(dock));

            if (idx >= 0)
            {
                // the content must not be deleted together with the ADS dock widget
                delete entry.holder->layout()->takeAt(idx);
                static_cast<QWidget*>(dock)->setParent(nullptr);
                dock->removeEventFilter(this);
                dock->disconnect(this);
                dock->disconnect(entry.adsDock);
            }
        }

        entry.adsDock->disconnect();
        m_manager->removeDockWidget(entry.adsDock);
        entry.adsDock->deleteLater();
    }

    updateManagerVisibility();
}

//-------------------------------------------------------------------------------------
void AdsScriptDockHost::moveToArea(AbstractDockWidget* dock, Qt::DockWidgetArea area)
{
    ads::CDockWidget* adsDock = adsDockOf(dock);

    if (adsDock && m_manager)
    {
        m_manager->addDockWidget(toAdsArea(area), adsDock);
        equalizeSplitterOf(adsDock);
        syncViews();
    }
}

//-------------------------------------------------------------------------------------
//! distributes the space of the splitter, that contains the given dock, equally to its widgets.
/*!
    ADS does this for a dock, that is inserted next to another dock (EqualSplitOnInsertion),
    but not for a dock, that is added to an outer area of the dock manager.
*/
void AdsScriptDockHost::equalizeSplitterOf(ads::CDockWidget* adsDock)
{
    ads::CDockAreaWidget* area = adsDock ? adsDock->dockAreaWidget() : nullptr;
    QSplitter* splitter = area ? area->parentSplitter() : nullptr;

    if (!splitter)
    {
        return;
    }

    int visibleCount = 0;

    for (int i = 0; i < splitter->count(); ++i)
    {
        if (!splitter->widget(i)->isHidden())
        {
            visibleCount++;
        }
    }

    if (visibleCount < 2)
    {
        return;
    }

    const int total =
        (splitter->orientation() == Qt::Horizontal) ? splitter->width() : splitter->height();
    QList<int> sizes;

    for (int i = 0; i < splitter->count(); ++i)
    {
        sizes << (splitter->widget(i)->isHidden() ? 0 : total / visibleCount);
    }

    splitter->setSizes(sizes);
}

//-------------------------------------------------------------------------------------
void AdsScriptDockHost::split(
    AbstractDockWidget* target, AbstractDockWidget* dock, Qt::DockWidgetArea side)
{
    ads::CDockWidget* adsDock = adsDockOf(dock);
    ads::CDockWidget* adsTarget = adsDockOf(target);

    if (!adsDock || !m_manager)
    {
        return;
    }

    if (adsTarget && adsTarget != adsDock && adsTarget->dockAreaWidget())
    {
        m_manager->addDockWidget(toAdsArea(side), adsDock, adsTarget->dockAreaWidget());
        syncViews();
    }
    else
    {
        moveToArea(dock, side);
    }
}

//-------------------------------------------------------------------------------------
void AdsScriptDockHost::tabify(AbstractDockWidget* target, AbstractDockWidget* dock)
{
    ads::CDockWidget* adsDock = adsDockOf(dock);
    ads::CDockWidget* adsTarget = adsDockOf(target);

    if (adsDock && adsTarget && adsTarget != adsDock && adsTarget->dockAreaWidget() && m_manager)
    {
        m_manager->addDockWidget(
            ads::CenterDockWidgetArea, adsDock, adsTarget->dockAreaWidget());
        syncViews();
    }
}

//-------------------------------------------------------------------------------------
void AdsScriptDockHost::updateTitle(AbstractDockWidget* dock)
{
    ads::CDockWidget* adsDock = adsDockOf(dock);

    if (adsDock)
    {
        adsDock->setWindowTitle(tabTitle(dock));
        adsDock->setTabToolTip(dock->property("dockTabToolTip").toString());
    }
}

//-------------------------------------------------------------------------------------
//! the ADS dock widget of a docked widget is open, the one of an undocked widget is closed
void AdsScriptDockHost::syncViews()
{
    if (m_updating)
    {
        return;
    }

    m_updating = true;

    for (auto it = m_entries.constBegin(); it != m_entries.constEnd(); ++it)
    {
        const bool open = it.key()->docked() && !static_cast<QWidget*>(it.key())->isHidden();

        if (it.value().adsDock->isClosed() == open)
        {
            it.value().adsDock->toggleView(open);
        }
    }

    m_updating = false;
    updateManagerVisibility();
}

//-------------------------------------------------------------------------------------
void AdsScriptDockHost::updateManagerVisibility()
{
    if (!m_manager)
    {
        return;
    }

    bool anyDocked = false;

    for (auto it = m_entries.constBegin(); it != m_entries.constEnd(); ++it)
    {
        if (!it.value().adsDock->isClosed() && !it.value().adsDock->isFloating())
        {
            anyDocked = true;
            break;
        }
    }

    m_manager->setVisible(anyDocked);
}

//-------------------------------------------------------------------------------------
bool AdsScriptDockHost::eventFilter(QObject* watched, QEvent* event)
{
    if (!m_updating)
    {
        switch (event->type())
        {
        case QEvent::ShowToParent:
        case QEvent::HideToParent:
            // the docked widget has been shown or hidden explicitly (e.g. by an action)
            syncViews();
            break;
        case QEvent::ModifiedChange:
        case QEvent::DynamicPropertyChange:
            updateTitle(static_cast<AbstractDockWidget*>(watched));
            break;
        case QEvent::ZOrderChange: {
            // raise() of the docked widget: show its tab
            AbstractDockWidget* dock = static_cast<AbstractDockWidget*>(watched);
            ads::CDockWidget* adsDock = adsDockOf(dock);

            if (adsDock && dock->docked() && !adsDock->isClosed())
            {
                m_updating = true;
                adsDock->setAsCurrentTab();
                m_updating = false;
            }
        }
        break;
        default:
            break;
        }
    }

    return QObject::eventFilter(watched, event);
}

//-------------------------------------------------------------------------------------
QByteArray AdsScriptDockHost::saveState() const
{
    return m_manager ? m_manager->saveState(AdsStateVersion) : QByteArray();
}

//-------------------------------------------------------------------------------------
bool AdsScriptDockHost::restoreState(const QByteArray& state)
{
    if (!m_manager || state.isEmpty())
    {
        return false;
    }

    m_updating = true;
    const bool ok = m_manager->restoreState(state, AdsStateVersion);
    m_updating = false;

    // docks, that are not part of the state, are closed by ADS: show them again
    syncViews();
    return ok;
}

} // end namespace ito
