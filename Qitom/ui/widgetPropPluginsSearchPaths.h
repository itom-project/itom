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

#ifndef WIDGETPROPPLUGINSSEARCHPATHS_H
#define WIDGETPROPPLUGINSSEARCHPATHS_H

#include "abstractPropertyPageWidget.h"

#include <qlistwidget.h>
#include <qwidget.h>

#include "ui_widgetPropPluginsSearchPaths.h"

namespace ito
{

class WidgetPropPluginsSearchPaths : public AbstractPropertyPageWidget
{
    Q_OBJECT

public:
    WidgetPropPluginsSearchPaths(QWidget* parent = nullptr);
    ~WidgetPropPluginsSearchPaths();

    void readSettings();
    void writeSettings();

private:
    void updateButtons();
    void moveCurrentItem(int offset);

    Ui::WidgetPropPluginsSearchPaths ui;
    int m_numFixedPaths; //!< number of gray items: itom folder and folders of the build

private slots:
    void on_listWidget_currentItemChanged(QListWidgetItem* current, QListWidgetItem* previous);
    void on_btnAdd_clicked();
    void on_btnRemove_clicked();
    void on_btnMoveUp_clicked();
    void on_btnMoveDown_clicked();
};

} // end namespace ito

#endif
