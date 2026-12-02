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

#include "adsDockHost.h"

#include "abstractDockWidget.h"

#include <DockAreaWidget.h>
#include <DockManager.h>
#include <DockSplitter.h>
#include <DockWidget.h>

#include <qaction.h>
#include <qapplication.h>
#include <qdockwidget.h>
#include <qevent.h>
#include <qlayout.h>
#include <qmimedata.h>
#include <qpainter.h>
#include <qurl.h>

namespace ito {

// increase this number, if the kind of docks, that are hosted, changes (old layouts are ignored then)
static const int AdsStateVersion = 2;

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
//! translucent rectangle, that shows where dropped files will be placed
/*!
    This is a child widget of the window below the mouse and it is transparent for mouse
    events. Therefore the widget below still receives the drag and drop events.
*/
class AdsFileDropPreview : public QWidget
{
public:
    explicit AdsFileDropPreview(QWidget* parent) : QWidget(parent)
    {
        setObjectName("itomAdsFileDropPreview");
        setAttribute(Qt::WA_TransparentForMouseEvents);
        setAttribute(Qt::WA_NoSystemBackground);
        setFocusPolicy(Qt::NoFocus);
    }

protected:
    void paintEvent(QPaintEvent* /*event*/) override
    {
        QColor color = palette().color(QPalette::Highlight);
        const int windowLightness = palette().color(QPalette::Window).lightness();

        if (qAbs(color.lightness() - windowLightness) < 80)
        {
            // the highlight color of some styles is hardly visible on the background
            color = windowLightness < 128 ? QColor(61, 174, 233) : QColor(0, 90, 180);
        }

        QPainter painter(this);
        painter.setPen(QPen(color, 2));
        color.setAlpha(80);
        painter.setBrush(color);
        painter.drawRect(rect().adjusted(1, 1, -1, -1));
    }
};

//-------------------------------------------------------------------------------------
//! event filter of the application, that passes drag and drop events to the dock host
class AdsFileDragFilter : public QObject
{
public:
    explicit AdsFileDragFilter(AdsDockHost* host) : QObject(host), m_host(host)
    {
    }

protected:
    bool eventFilter(QObject* watched, QEvent* event) override
    {
        switch (event->type())
        {
        case QEvent::DragMove:
        case QEvent::DragLeave:
        case QEvent::Drop:
            return m_host->fileDragEvent(watched, event);
        default:
            return false;
        }
    }

private:
    AdsDockHost* m_host;
};

//-------------------------------------------------------------------------------------
AdsDockHost::AdsDockHost(QWidget* parent /*= nullptr*/) :
    QObject(parent), m_updating(false)
{
    // the configuration has to be set before the dock manager is created
    ads::CDockManager::setConfigFlag(ads::CDockManager::OpaqueSplitterResize, true);
    ads::CDockManager::setConfigFlag(ads::CDockManager::FocusHighlighting, true);
    ads::CDockManager::setConfigFlag(ads::CDockManager::FloatingContainerHasWidgetTitle, true);
    // like the dock widgets of the main window: the title of the current dock is shown in the
    // title bar above its content. The tabs are below the content and are only visible, if a
    // dock area contains more than one dock.
    ads::CDockManager::setConfigFlag(ads::CDockManager::TabsAtBottom, true);
    // a new dock shares the space equally with the existing docks of the same splitter
    ads::CDockManager::setConfigFlag(ads::CDockManager::EqualSplitOnInsertion, true);

    m_manager = new ads::CDockManager(parent);
    m_manager->setObjectName("itomAdsDockManager");

    // The default style sheet of ADS takes the colors of its backgrounds and splitter handles
    // from the palette. They do not follow the style sheets of itom (e.g. the dark styles) and
    // are quite dominant then. Therefore, the backgrounds are transparent (the background of
    // the main window is visible) and the splitter handles are thin.
    m_manager->setStyleSheet(
        m_manager->styleSheet() +
        "\nads--CDockContainerWidget { background: transparent; }"
        "\nads--CDockContainerWidget > QSplitter { padding: 0; }"
        "\nads--CDockAreaWidget { background: transparent; }"
        "\nads--CDockWidget { background: transparent; border: none; }"
        "\nads--CDockContainerWidget ads--CDockSplitter::handle { background: transparent; }"
        "\nads--CDockContainerWidget ads--CDockSplitter::handle:horizontal { width: 3px; }"
        "\nads--CDockContainerWidget ads--CDockSplitter::handle:vertical { height: 3px; }" +
        themeStyleSheet(parent));
    m_manager->installEventFilter(this);

    // a group of docks is detached or docked again by the mouse (see syncMenuBars)
    connect(m_manager, &ads::CDockManager::floatingWidgetCreated, this, [this]() {
        QMetaObject::invokeMethod(this, [this]() { syncMenuBars(); }, Qt::QueuedConnection);
    });
    connect(
        m_manager,
        &ads::CDockManager::focusedDockWidgetChanged,
        this,
        [this](ads::CDockWidget* /*old*/, ads::CDockWidget* now) {
            for (auto it = m_entries.constBegin(); it != m_entries.constEnd(); ++it)
            {
                if (it.value().adsDock == now)
                {
                    m_lastActivated = it.key();
                    break;
                }
            }

            QMetaObject::invokeMethod(this, [this]() { syncMenuBars(); }, Qt::QueuedConnection);
        });
    m_manager->hide(); // shown with the first docked widget

    // drop preview for dragged files (see setFileDropPreview)
    qApp->installEventFilter(new AdsFileDragFilter(this));
}

//-------------------------------------------------------------------------------------
//! mixes two colors (ratio 0: color a, ratio 1: color b) and returns the name #rrggbb
static QString mixedColor(const QColor& a, const QColor& b, qreal ratio)
{
    return QColor(
               qRound(a.red() + (b.red() - a.red()) * ratio),
               qRound(a.green() + (b.green() - a.green()) * ratio),
               qRound(a.blue() + (b.blue() - a.blue()) * ratio))
        .name();
}

//-------------------------------------------------------------------------------------
//! returns style sheet rules for the tabs of the docking system, that fit to the current
//! application style of itom
/*!
    The default style sheet of ADS takes its colors from the application palette. A style
    sheet of itom (e.g. modernDark) does not change this palette, such that the tabs would be
    drawn bright in a dark style. Therefore, the colors are taken from the palette of the
    given, polished reference widget: Qt sets its window and text colors to the colors of
    the application style sheet.

    \param reference is a widget that is styled by the application style (the main window)
*/
/*static*/ QString AdsDockHost::themeStyleSheet(QWidget* reference)
{
    QPalette pal = QApplication::palette();

    if (reference)
    {
        reference->ensurePolished();
        pal = reference->palette();
    }

    const QColor window = pal.color(QPalette::Window);
    const QColor text = pal.color(QPalette::WindowText);
    const QColor highlight = pal.color(QPalette::Highlight);
    const bool dark = window.lightness() < 128;
    const QString iconSuffix = dark ? "_dark" : "";

    QString css =
        "\nads--CDockWidgetTab { background: transparent; border-style: solid;"
        " border-color: transparent transparent transparent transparent;"
        " border-width: 0 0 2px 0; padding: 0 2px; }"
        "\nads--CDockWidgetTab QLabel { color: %1; }"
        "\nads--CDockWidgetTab[activeTab=\"true\"] { background: %2; }"
        "\nads--CDockWidgetTab[activeTab=\"true\"] QLabel { color: %3; }"
        "\nads--CDockWidgetTab[focused=\"true\"] { border-color: transparent transparent %4"
        " transparent; }"
        "\n#tabCloseButton { qproperty-icon: url(:/ads/images/close-button%5.svg),"
        " url(:/ads/images/close-button-disabled%5.svg) disabled; }"
        "\n#tabCloseButton:hover { border: 1px solid %6; background: %6; }"
        "\n#tabsMenuButton { qproperty-icon: url(:/ads/images/tabs-menu-button%5.svg); }"
        "\n#dockAreaCloseButton { qproperty-icon: url(:/ads/images/close-button%5.svg),"
        " url(:/ads/images/close-button-disabled%5.svg) disabled; }"
        "\n#detachGroupButton { qproperty-icon: url(:/ads/images/detach-button%5.svg),"
        " url(:/ads/images/detach-button-disabled%5.svg) disabled; }"
        "\nads--CFloatingWidgetTitleBar { background: %2; }"
        "\nads--CFloatingWidgetTitleBar QLabel { color: %3; }";

    return css
        .arg(mixedColor(text, window, 0.35)) // inactive tabs: less contrast
        .arg(mixedColor(window, text, 0.14)) // active tab: slightly raised
        .arg(text.name())
        .arg(highlight.name())
        .arg(iconSuffix)
        .arg(mixedColor(window, text, 0.28));
}

//-------------------------------------------------------------------------------------
AdsDockHost::~AdsDockHost()
{
}

//-------------------------------------------------------------------------------------
QWidget* AdsDockHost::widget() const
{
    return m_manager;
}

//-------------------------------------------------------------------------------------
bool AdsDockHost::contains(const AbstractDockWidget* dock) const
{
    return m_entries.contains(const_cast<AbstractDockWidget*>(dock));
}

//-------------------------------------------------------------------------------------
ads::CDockWidget* AdsDockHost::adsDockOf(const AbstractDockWidget* dock) const
{
    return m_entries.value(const_cast<AbstractDockWidget*>(dock)).adsDock;
}

//-------------------------------------------------------------------------------------
void AdsDockHost::setCentralWidget(QWidget* widget, const QString& objectName)
{
    if (!m_manager || !widget || m_centralDock)
    {
        return;
    }

    m_centralDock = new ads::CDockWidget(m_manager, objectName);
    m_centralDock->setObjectName(objectName);
    m_centralDock->setWidget(widget, ads::CDockWidget::ForceNoScrollArea);
    m_centralDock->setFeature(ads::CDockWidget::NoTab, true);
    ads::CDockAreaWidget* centralArea = m_manager->setCentralWidget(m_centralDock);

    if (centralArea)
    {
        // no title bar with buttons above the central widget
        centralArea->setDockAreaFlag(ads::CDockAreaWidget::HideSingleWidgetTitleBar, true);
    }

    m_manager->show();
}

//-------------------------------------------------------------------------------------
//! the dock area of the documents, where a new document is added as tab
ads::CDockAreaWidget* AdsDockHost::documentTabArea(const ads::CDockWidget* exclude) const
{
    ads::CDockAreaWidget* area = nullptr;
    const ads::CDockWidget* focused = m_manager->focusedDockWidget();

    foreach (AbstractDockWidget* dock, m_order)
    {
        const Entry entry = m_entries.value(dock);

        if (entry.kind != Document || !entry.adsDock || entry.adsDock == exclude ||
            entry.adsDock->isClosed() || entry.adsDock->isFloating() ||
            !entry.adsDock->dockAreaWidget())
        {
            continue;
        }

        if (entry.adsDock == focused)
        {
            return entry.adsDock->dockAreaWidget(); // the area of the active document
        }

        if (!area)
        {
            area = entry.adsDock->dockAreaWidget();
        }
    }

    return area;
}

//-------------------------------------------------------------------------------------
void AdsDockHost::placeDocument(ads::CDockWidget* adsDock, Qt::DockWidgetArea area)
{
    ads::CDockAreaWidget* centralArea = m_centralDock ? m_centralDock->dockAreaWidget() : nullptr;

    if (area == Qt::TopDockWidgetArea || area == Qt::NoDockWidgetArea)
    {
        ads::CDockAreaWidget* tabArea = documentTabArea(adsDock);

        if (tabArea)
        {
            m_manager->addDockWidget(ads::CenterDockWidgetArea, adsDock, tabArea);
            return;
        }
    }

    if (centralArea)
    {
        // at the given side of the central widget (the first document is above it)
        m_manager->addDockWidget(toAdsArea(area), adsDock, centralArea);
    }
    else
    {
        m_manager->addDockWidget(toAdsArea(area), adsDock);
        equalizeSplitterOf(adsDock);
    }
}

//-------------------------------------------------------------------------------------
void AdsDockHost::placeTool(ads::CDockWidget* adsDock, Qt::DockWidgetArea area)
{
    ads::CDockWidget* last = m_lastToolOfSide.value(area);

    if (last && last != adsDock && last->dockAreaWidget() && !last->isFloating())
    {
        // like the docking areas of a main window: tools of the left and right side are placed
        // one below the other, tools of the top and bottom side are placed side by side.
        const bool vertical = (area == Qt::LeftDockWidgetArea || area == Qt::RightDockWidgetArea);
        m_manager->addDockWidget(
            vertical ? ads::BottomDockWidgetArea : ads::RightDockWidgetArea,
            adsDock,
            last->dockAreaWidget());
    }
    else
    {
        m_manager->addDockWidget(toAdsArea(area), adsDock);
    }

    m_lastToolOfSide[area] = adsDock;
}

//-------------------------------------------------------------------------------------
//! sets the width of the tool columns left and right of the central widget in pixels.
/*!
    The sizes of a splitter are pixel values. Therefore, the width is applied, as soon as the dock
    manager is visible and wide enough. A layout, that is restored afterwards, wins.
*/
void AdsDockHost::setSideWidths(int pixels)
{
    m_pendingSideWidth = pixels;
    applySideWidths();
}

//-------------------------------------------------------------------------------------
void AdsDockHost::applySideWidths()
{
    if (m_pendingSideWidth <= 0 || !m_manager || !m_manager->isVisible())
    {
        return;
    }

    // the outermost splitter, that contains the central widget
    ads::CDockAreaWidget* centralArea = m_centralDock ? m_centralDock->dockAreaWidget() : nullptr;
    QSplitter* root = centralArea ? centralArea->parentSplitter() : nullptr;

    while (root && qobject_cast<QSplitter*>(root->parentWidget()))
    {
        root = qobject_cast<QSplitter*>(root->parentWidget());
    }

    if (!root || root->orientation() != Qt::Horizontal || root->count() < 2)
    {
        m_pendingSideWidth = 0;
        return;
    }

    const int sideCount = root->count() - 1;

    if (root->width() < sideCount * m_pendingSideWidth + 200)
    {
        return; // not yet wide enough, try again with the next resize event
    }

    QList<int> sizes;
    int centerIndex = -1;

    for (int i = 0; i < root->count(); ++i)
    {
        if (root->widget(i) == centralArea || root->widget(i)->isAncestorOf(centralArea))
        {
            centerIndex = i;
        }

        sizes << m_pendingSideWidth;
    }

    if (centerIndex >= 0)
    {
        sizes[centerIndex] = root->width() - sideCount * m_pendingSideWidth;
        root->setSizes(sizes);
    }

    m_pendingSideWidth = 0;
}

//-------------------------------------------------------------------------------------
QList<QAction*> AdsDockHost::toolViewActions() const
{
    QList<QAction*> actions;

    foreach (AbstractDockWidget* dock, m_order)
    {
        const Entry entry = m_entries.value(dock);

        if (entry.kind == Tool && entry.adsDock)
        {
            // the action of the docking system: it is also checked, if the tool is a tab in
            // the background (the action of the QDockWidget is unchecked then)
            actions << entry.adsDock->toggleViewAction();
        }
    }

    foreach (QDockWidget* dock, m_plainOrder)
    {
        const Entry entry = m_plainEntries.value(dock);

        if (entry.adsDock)
        {
            actions << entry.adsDock->toggleViewAction();
        }
    }

    return actions;
}

//-------------------------------------------------------------------------------------
void AdsDockHost::moveToDocumentArea(AbstractDockWidget* dock)
{
    ads::CDockWidget* adsDock = adsDockOf(dock);

    if (adsDock && m_manager)
    {
        placeDocument(adsDock, Qt::TopDockWidgetArea);
        syncViews();
    }
}

//-------------------------------------------------------------------------------------
void AdsDockHost::moveAllToDocumentArea()
{
    if (!m_manager)
    {
        return;
    }

    foreach (AbstractDockWidget* dock, m_order)
    {
        const Entry entry = m_entries.value(dock);

        if (entry.kind == Document && entry.adsDock && dock->docked())
        {
            placeDocument(entry.adsDock, Qt::TopDockWidgetArea);
        }
    }

    syncViews();
}

//-------------------------------------------------------------------------------------
void AdsDockHost::addDock(
    AbstractDockWidget* dock,
    Qt::DockWidgetArea area,
    DockKind kind /*= Document*/,
    bool hostHandlesFloating /*= true*/)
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
    entry.adsDock->setWidget(entry.holder, ads::CDockWidget::ForceNoScrollArea);
    // the minimum size of the content (tool bars, editor) has to be respected by the dock areas
    entry.adsDock->setMinimumSizeHintMode(ads::CDockWidget::MinimumSizeHintFromContent);
    entry.adsDock->setFeature(ads::CDockWidget::CustomCloseHandling, true);
    entry.adsDock->setFeature(ads::CDockWidget::DockWidgetFocusable, true);

    entry.kind = kind;
    entry.floatingByHost = hostHandlesFloating;

    if (kind == Document)
    {
        placeDocument(entry.adsDock, area);
    }
    else
    {
        placeTool(entry.adsDock, area);
    }

    m_order << dock;
    m_entries[dock] = entry;

    ads::CDockWidget* adsDock = entry.adsDock;

    if (kind == Document)
    {
        // the close button of ADS has to ask for saving modified scripts...
        connect(adsDock, &ads::CDockWidget::closeRequested, dock, [dock]() {
            QMetaObject::invokeMethod(dock, "close", Qt::QueuedConnection);
        });
    }
    else
    {
        // a tool is only hidden. It can be shown again by its view action.
        connect(adsDock, &ads::CDockWidget::closeRequested, dock, [dock]() {
            static_cast<QWidget*>(dock)->hide();
        });

        // the tool is shown or hidden by the view action of the docking system: the dock
        // widget of itom has to know this (else syncViews would revert it)
        connect(adsDock, &ads::CDockWidget::viewToggled, this, [this, dock](bool open) {
            if (!m_updating && m_entries.contains(dock) && dock->docked())
            {
                m_updating = true;
                static_cast<QWidget*>(dock)->setVisible(open);
                m_updating = false;
            }
        });
    }

    connect(qdock, &QWidget::windowTitleChanged, this, [this, dock]() { updateTitle(dock); });

    connect(dock, &AbstractDockWidget::dockStateChanged, this, [this]() { syncViews(); });

    // raiseAndActivate of the dock: show its tab
    connect(dock, &AbstractDockWidget::activationRequested, this, [this, dock]() {
        ads::CDockWidget* a = adsDockOf(dock);
        m_lastActivated = dock;
        QMetaObject::invokeMethod(this, [this]() { syncMenuBars(); }, Qt::QueuedConnection);

        if (a && !m_updating)
        {
            syncViews();

            if (!a->isClosed())
            {
                m_updating = true;
                a->setAsCurrentTab();
                m_updating = false;
            }
        }
    });

    // in destroyed, the dock is not a widget any more: only forget it and remove its ADS dock
    connect(dock, &QObject::destroyed, this, [this, dock]() { forgetDock(dock, false); });

    // a toolbar of the current dock with shared toolbars has been shown or hidden
    connect(dock, &AbstractDockWidget::toolBarsChanged, this, [this, dock]() {
        if (dock == m_sharedSource)
        {
            emit sharedToolBarSourceChanged(m_sharedSource);
        }
    });

    // a dock is the only dock of a floating window or not any more
    connect(adsDock, &ads::CDockWidget::topLevelChanged, this, [this]() { syncMenuBars(); });

    dock->installEventFilter(this);
    dock->setDockContainer(entry.holder, hostHandlesFloating);
    syncViews();
}

//-------------------------------------------------------------------------------------
void AdsDockHost::floatDock(AbstractDockWidget* dock)
{
    ads::CDockWidget* adsDock = adsDockOf(dock);

    if (adsDock && !adsDock->isClosed() && !adsDock->isInFloatingContainer())
    {
        adsDock->setFloating();
        syncViews();
    }
}

//-------------------------------------------------------------------------------------
bool AdsDockHost::isFloating(const AbstractDockWidget* dock) const
{
    const ads::CDockWidget* adsDock = adsDockOf(dock);
    return adsDock && !adsDock->isClosed() && adsDock->isInFloatingContainer();
}

//-------------------------------------------------------------------------------------
//! A floating window of the docking system has no menu bar. Therefore, documents, that are
//! floated by the docking system (script windows), show their own menu bar while they are
//! part of a floating window. It is hidden again, if they are docked into the main window.
void AdsDockHost::syncMenuBars()
{
    for (auto it = m_entries.constBegin(); it != m_entries.constEnd(); ++it)
    {
        const Entry& entry = it.value();

        if (entry.kind == Document && entry.floatingByHost && entry.adsDock)
        {
            it.key()->setDockedMenuBarVisible(
                !entry.adsDock->isClosed() && entry.adsDock->isInFloatingContainer());
        }
    }

    // shared toolbars: a dock in the main window hides its own toolbars. The current dock
    // is the dock that has been activated at last. If it is not available any more, the
    // previous one is kept or another dock is taken (preferably the visible tab of a group).
    auto isCandidate = [this](AbstractDockWidget* dock) {
        if (!m_entries.contains(dock))
        {
            return false;
        }

        const Entry& entry = m_entries[dock];
        return entry.sharedToolBars && entry.adsDock && !entry.adsDock->isClosed() &&
            !entry.adsDock->isInFloatingContainer() && dock->docked();
    };

    AbstractDockWidget* source = nullptr;
    AbstractDockWidget* fallback = nullptr;

    if (isCandidate(m_lastActivated))
    {
        source = m_lastActivated;
    }
    else if (isCandidate(m_sharedSource))
    {
        source = m_sharedSource;
    }

    foreach (AbstractDockWidget* dock, m_order)
    {
        const Entry& entry = m_entries[dock];

        if (!entry.sharedToolBars || !entry.adsDock)
        {
            continue;
        }

        const bool candidate = isCandidate(dock);
        dock->setDockedToolBarsVisible(!candidate);

        if (candidate && (!fallback || entry.adsDock->isCurrentTab()))
        {
            fallback = dock;
        }
    }

    if (!source)
    {
        source = fallback;
    }

    if (source != m_sharedSource || m_sharedSourceDirty)
    {
        m_sharedSource = source;
        m_sharedSourceDirty = false;
        emit sharedToolBarSourceChanged(source);
    }
}

//-------------------------------------------------------------------------------------
void AdsDockHost::setSharedToolBars(AbstractDockWidget* dock, bool enabled)
{
    auto it = m_entries.find(dock);

    if (it != m_entries.end() && it->sharedToolBars != enabled)
    {
        it->sharedToolBars = enabled;

        if (!enabled)
        {
            dock->setDockedToolBarsVisible(true);
        }

        syncMenuBars();
    }
}

//-------------------------------------------------------------------------------------
AbstractDockWidget* AdsDockHost::sharedToolBarSource() const
{
    return m_entries.contains(m_sharedSource) ? m_sharedSource : nullptr;
}

//-------------------------------------------------------------------------------------
bool AdsDockHost::containsPlain(const QDockWidget* dock) const
{
    return m_plainEntries.contains(const_cast<QDockWidget*>(dock));
}

//-------------------------------------------------------------------------------------
void AdsDockHost::addPlainDock(QDockWidget* dock, Qt::DockWidgetArea area)
{
    if (!dock || !m_manager || m_plainEntries.contains(dock))
    {
        return;
    }

    static int counter = 0;

    if (dock->objectName().isEmpty())
    {
        // ADS needs a unique object name
        dock->setObjectName(QString("itomExternalDockWidget%1").arg(++counter));
    }

    const bool hidden = dock->isHidden() && dock->parentWidget();

    Entry entry;
    entry.kind = Tool;
    entry.holder = new QWidget();
    QVBoxLayout* layout = new QVBoxLayout(entry.holder);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    entry.adsDock = new ads::CDockWidget(m_manager, dock->windowTitle());
    entry.adsDock->setObjectName(dock->objectName());
    entry.adsDock->setWidget(entry.holder, ads::CDockWidget::ForceNoScrollArea);
    entry.adsDock->setMinimumSizeHintMode(ads::CDockWidget::MinimumSizeHintFromContent);
    entry.adsDock->setFeature(ads::CDockWidget::CustomCloseHandling, true);

    if (dock->property("itomStartFloating").toBool())
    {
        // e.g. the dock widget of a plugin, whose default style is floating
        m_manager->addDockWidgetFloating(entry.adsDock);
    }
    else
    {
        placeTool(entry.adsDock, area);
    }

    // the dock widget itself is the content. Its title bar and docking features are not used.
    dock->setParent(entry.holder);
    layout->addWidget(dock);
    dock->setFeatures(QDockWidget::NoDockWidgetFeatures);
    dock->setTitleBarWidget(new QWidget(dock));

    m_plainEntries[dock] = entry;
    m_plainOrder << dock;

    ads::CDockWidget* adsDock = entry.adsDock;

    connect(adsDock, &ads::CDockWidget::closeRequested, dock, [dock]() { dock->hide(); });

    connect(adsDock, &ads::CDockWidget::viewToggled, this, [this, dock](bool open) {
        if (!m_updating && m_plainEntries.contains(dock))
        {
            m_updating = true;
            dock->setVisible(open);
            m_updating = false;
        }
    });

    connect(dock, &QWidget::windowTitleChanged, adsDock, [adsDock](const QString& title) {
        adsDock->setWindowTitle(title);
    });

    connect(dock, &QObject::destroyed, this, [this, dock]() { forgetPlainDock(dock, false); });

    dock->installEventFilter(this);

    m_updating = true;
    dock->setVisible(!hidden);
    adsDock->toggleView(!hidden);
    m_updating = false;
}

//-------------------------------------------------------------------------------------
void AdsDockHost::removePlainDock(QDockWidget* dock)
{
    forgetPlainDock(dock, true);
}

//-------------------------------------------------------------------------------------
void AdsDockHost::forgetPlainDock(QDockWidget* dock, bool dockIsAlive)
{
    if (!m_plainEntries.contains(dock))
    {
        return;
    }

    const Entry entry = m_plainEntries.take(dock);
    m_plainOrder.removeAll(dock);

    if (dockIsAlive)
    {
        dock->removeEventFilter(this);
        dock->disconnect(this);

        if (entry.adsDock)
        {
            entry.adsDock->disconnect(dock);
            dock->disconnect(entry.adsDock);
        }

        if (entry.holder && entry.holder->layout())
        {
            const int idx = entry.holder->layout()->indexOf(dock);

            if (idx >= 0)
            {
                // the content must not be deleted together with the ADS dock widget
                delete entry.holder->layout()->takeAt(idx);
                dock->setParent(nullptr);
            }
        }
    }

    if (m_manager && entry.adsDock)
    {
        entry.adsDock->disconnect();
        m_manager->removeDockWidget(entry.adsDock);
        entry.adsDock->deleteLater();
    }
}

//-------------------------------------------------------------------------------------
void AdsDockHost::removeDock(AbstractDockWidget* dock)
{
    forgetDock(dock, true);
}

//-------------------------------------------------------------------------------------
//! removes the ADS dock widget of the given dock.
/*!
    \param dockIsAlive must be false, if this is called while dock is destroyed. Then, dock is
        only used as key and none of its methods is called.
*/
void AdsDockHost::forgetDock(AbstractDockWidget* dock, bool dockIsAlive)
{
    if (!m_entries.contains(dock))
    {
        return;
    }

    const Entry entry = m_entries.take(dock);
    m_order.removeAll(dock);

    if (m_lastActivated == dock)
    {
        m_lastActivated = nullptr;
    }

    if (m_sharedSource == dock)
    {
        // the next current dock is announced by syncMenuBars
        m_sharedSource = nullptr;
        m_sharedSourceDirty = true;
        QMetaObject::invokeMethod(this, [this]() { syncMenuBars(); }, Qt::QueuedConnection);
    }

    if (dockIsAlive)
    {
        // the content must not be deleted together with the ADS dock widget
        dock->removeEventFilter(this);
        dock->disconnect(this);

        if (entry.adsDock)
        {
            entry.adsDock->disconnect(dock);
        }

        if (entry.holder && entry.holder->layout())
        {
            const int idx = entry.holder->layout()->indexOf(static_cast<QWidget*>(dock));

            if (idx >= 0)
            {
                delete entry.holder->layout()->takeAt(idx);
                static_cast<QWidget*>(dock)->setParent(nullptr);
            }
        }
    }

    if (m_manager && entry.adsDock)
    {
        entry.adsDock->disconnect();
        m_manager->removeDockWidget(entry.adsDock);
        entry.adsDock->deleteLater();
    }

    updateManagerVisibility();
}

//-------------------------------------------------------------------------------------
void AdsDockHost::moveToArea(AbstractDockWidget* dock, Qt::DockWidgetArea area)
{
    ads::CDockWidget* adsDock = adsDockOf(dock);

    if (adsDock && m_manager)
    {
        ads::CDockAreaWidget* centralArea =
            m_centralDock ? m_centralDock->dockAreaWidget() : nullptr;

        if (m_entries.value(dock).kind == Tool)
        {
            m_manager->addDockWidget(toAdsArea(area), adsDock);
        }
        else if (centralArea)
        {
            // at the given side of the central widget
            m_manager->addDockWidget(toAdsArea(area), adsDock, centralArea);
        }
        else
        {
            m_manager->addDockWidget(toAdsArea(area), adsDock);
            equalizeSplitterOf(adsDock);
        }

        syncViews();
    }
}

//-------------------------------------------------------------------------------------
//! distributes the space of the splitter, that contains the given dock, equally to its widgets.
/*!
    ADS does this for a dock, that is inserted next to another dock (EqualSplitOnInsertion),
    but not for a dock, that is added to an outer area of the dock manager.
*/
void AdsDockHost::equalizeSplitterOf(ads::CDockWidget* adsDock)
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
void AdsDockHost::setFileDropPreview(AbstractDockWidget* dock, bool enabled)
{
    auto it = m_entries.find(dock);

    if (it != m_entries.end())
    {
        it->fileDropPreview = enabled;
    }
}

//-------------------------------------------------------------------------------------
void AdsDockHost::hideFileDropPreview()
{
    if (m_dropPreview)
    {
        m_dropPreview->hide();
    }

    m_dropTarget = nullptr;
    m_dropSide = Qt::NoDockWidgetArea;
}

//-------------------------------------------------------------------------------------
//! handles the drag and drop events of the application for the drop preview of files
/*!
    The events are never consumed: the widget below the mouse decides if it accepts the
    files and it opens them. A drag move event is only sent to a widget that accepted the
    drag before.

    \return always false
*/
bool AdsDockHost::fileDragEvent(QObject* receiver, QEvent* event)
{
    QWidget* widget = qobject_cast<QWidget*>(receiver);

    if (!widget || !m_manager)
    {
        // e.g. the same event for the QWindow of the widget
        return false;
    }

    if (event->type() == QEvent::DragLeave)
    {
        hideFileDropPreview();
        return false;
    }

    if (event->type() == QEvent::Drop)
    {
        AbstractDockWidget* target = m_dropTarget;
        const Qt::DockWidgetArea side = m_dropSide;
        const bool active = m_dropPreview && m_dropPreview->isVisible();
        hideFileDropPreview();

        if (active && side != Qt::NoDockWidgetArea && m_entries.contains(target))
        {
            // the receiver opens the files in its drop event (new tabs next to the target).
            // Afterwards, the new docks are moved to the side of the target.
            // A file, that is already open, is not opened again, but its dock is activated.
            // This dock is moved to the side of the target then.
            const QList<AbstractDockWidget*> docksBefore = m_order;
            m_lastActivated = nullptr;

            QMetaObject::invokeMethod(
                this,
                [this, target, side, docksBefore]() {
                    if (!m_entries.contains(target))
                    {
                        return;
                    }

                    AbstractDockWidget* first = nullptr;

                    foreach (AbstractDockWidget* dock, m_order)
                    {
                        if (docksBefore.contains(dock) || m_entries.value(dock).kind != Document)
                        {
                            continue;
                        }

                        if (!first)
                        {
                            first = dock;
                            split(target, dock, side);
                        }
                        else
                        {
                            tabify(first, dock);
                        }
                    }

                    if (!first && m_lastActivated != target && m_entries.contains(m_lastActivated) &&
                        m_entries.value(m_lastActivated).kind == Document)
                    {
                        first = m_lastActivated;
                        split(target, first, side);
                    }

                    if (first)
                    {
                        equalizeSplitterOf(adsDockOf(first));
                    }
                },
                Qt::QueuedConnection);
        }

        return false;
    }

    // drag move
    const QDragMoveEvent* moveEvent = static_cast<QDragMoveEvent*>(event);
    const QMimeData* mimeData = moveEvent->mimeData();
    bool localFiles = mimeData && mimeData->hasUrls() && !mimeData->urls().isEmpty();

    if (localFiles)
    {
        foreach (const QUrl& url, mimeData->urls())
        {
            localFiles &= url.isLocalFile();
        }
    }

    AbstractDockWidget* target = nullptr;

    if (localFiles)
    {
        for (QWidget* w = widget; w && !target; w = w->parentWidget())
        {
            AbstractDockWidget* dock = qobject_cast<AbstractDockWidget*>(w);

            if (dock && m_entries.contains(dock))
            {
                if (!m_entries.value(dock).fileDropPreview)
                {
                    break;
                }

                target = dock;
            }
        }
    }

    ads::CDockWidget* adsDock = target ? adsDockOf(target) : nullptr;
    ads::CDockAreaWidget* area = adsDock ? adsDock->dockAreaWidget() : nullptr;

    if (!area)
    {
        hideFileDropPreview();
        return false;
    }

    // the outer quarters of the dock area split it, the center adds a tab
    const QPoint pos = area->mapFromGlobal(widget->mapToGlobal(moveEvent->position().toPoint()));
    const qreal x = area->width() > 0 ? qreal(pos.x()) / area->width() : 0.5;
    const qreal y = area->height() > 0 ? qreal(pos.y()) / area->height() : 0.5;
    const qreal distances[] = {x, 1.0 - x, y, 1.0 - y};
    const Qt::DockWidgetArea sides[] = {
        Qt::LeftDockWidgetArea,
        Qt::RightDockWidgetArea,
        Qt::TopDockWidgetArea,
        Qt::BottomDockWidgetArea};
    Qt::DockWidgetArea side = Qt::NoDockWidgetArea;
    qreal minDistance = 0.25;
    QRect rect = area->rect();

    for (int i = 0; i < 4; ++i)
    {
        if (distances[i] < minDistance)
        {
            minDistance = distances[i];
            side = sides[i];
        }
    }

    switch (side)
    {
    case Qt::LeftDockWidgetArea:
        rect.setWidth(rect.width() / 2);
        break;
    case Qt::RightDockWidgetArea:
        rect.setLeft(rect.left() + rect.width() / 2);
        break;
    case Qt::TopDockWidgetArea:
        rect.setHeight(rect.height() / 2);
        break;
    case Qt::BottomDockWidgetArea:
        rect.setTop(rect.top() + rect.height() / 2);
        break;
    default:
        break;
    }

    QWidget* window = area->window();

    if (!m_dropPreview)
    {
        m_dropPreview = new AdsFileDropPreview(window);
    }
    else if (m_dropPreview->parentWidget() != window)
    {
        m_dropPreview->setParent(window); // e.g. a floating window of the docking system
    }

    m_dropPreview->setGeometry(QRect(area->mapTo(window, rect.topLeft()), rect.size()));
    m_dropPreview->show();
    m_dropPreview->raise();
    m_dropTarget = target;
    m_dropSide = side;

    return false;
}

//-------------------------------------------------------------------------------------
void AdsDockHost::split(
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
void AdsDockHost::tabify(AbstractDockWidget* target, AbstractDockWidget* dock)
{
    ads::CDockWidget* adsDock = adsDockOf(dock);
    ads::CDockWidget* adsTarget = adsDockOf(target);

    if (adsDock && adsTarget && adsTarget != adsDock && adsTarget->dockAreaWidget() && m_manager)
    {
        ads::CDockWidget* currentBefore = adsTarget->dockAreaWidget()->currentDockWidget();
        m_manager->addDockWidget(
            ads::CenterDockWidgetArea, adsDock, adsTarget->dockAreaWidget());

        if (m_entries.value(dock).kind == Tool && currentBefore)
        {
            // like QMainWindow::tabifyDockWidget: the visible tab of the tools does not change
            currentBefore->setAsCurrentTab();
        }

        syncViews();
    }
}

//-------------------------------------------------------------------------------------
void AdsDockHost::updateTitle(AbstractDockWidget* dock)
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
void AdsDockHost::syncViews()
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
    syncMenuBars();
}

//-------------------------------------------------------------------------------------
void AdsDockHost::updateManagerVisibility()
{
    if (!m_manager)
    {
        return;
    }

    if (m_centralDock)
    {
        m_manager->setVisible(true); // the central widget is always visible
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
bool AdsDockHost::eventFilter(QObject* watched, QEvent* event)
{
    if (watched == m_manager)
    {
        if (m_pendingSideWidth > 0 &&
            (event->type() == QEvent::Resize || event->type() == QEvent::Show))
        {
            // queued: the splitters have their new size after this event
            QMetaObject::invokeMethod(this, [this]() { applySideWidths(); }, Qt::QueuedConnection);
        }

        return QObject::eventFilter(watched, event);
    }

    if (!m_plainEntries.isEmpty())
    {
        QDockWidget* plainDock = qobject_cast<QDockWidget*>(watched);

        if (plainDock && m_plainEntries.contains(plainDock))
        {
            if (!m_updating &&
                (event->type() == QEvent::ShowToParent || event->type() == QEvent::HideToParent))
            {
                // shown or hidden by its owner (e.g. the plugin or its view action)
                m_updating = true;
                m_plainEntries.value(plainDock).adsDock->toggleView(!plainDock->isHidden());
                m_updating = false;
            }

            return QObject::eventFilter(watched, event);
        }
    }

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
QByteArray AdsDockHost::saveState() const
{
    return m_manager ? m_manager->saveState(AdsStateVersion) : QByteArray();
}

//-------------------------------------------------------------------------------------
bool AdsDockHost::restoreState(const QByteArray& state)
{
    if (!m_manager || state.isEmpty())
    {
        return false;
    }

    m_updating = true;
    const bool ok = m_manager->restoreState(state, AdsStateVersion);

    if (ok)
    {
        m_pendingSideWidth = 0; // the sizes are part of the layout

        // the visibility of the tools is part of the layout
        for (auto it = m_entries.constBegin(); it != m_entries.constEnd(); ++it)
        {
            if (it.value().kind == Tool && it.key()->docked())
            {
                static_cast<QWidget*>(it.key())->setVisible(!it.value().adsDock->isClosed());
            }
        }
    }

    m_updating = false;

    // docks, that are not part of the state, are closed by ADS: show them again
    syncViews();
    return ok;
}

} // end namespace ito
