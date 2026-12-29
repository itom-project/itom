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

#include "widgetPropPluginsSearchPaths.h"

#include "../helper/pluginSearchPaths.h"

#include <qcoreapplication.h>
#include <qdir.h>
#include <qfiledialog.h>
#include <qmessagebox.h>

namespace ito
{

//-------------------------------------------------------------------------------------
WidgetPropPluginsSearchPaths::WidgetPropPluginsSearchPaths(QWidget* parent) :
    AbstractPropertyPageWidget(parent), m_numFixedPaths(0)
{
    ui.setupUi(this);

    // the order is changed by the buttons only: the fixed (gray) folders are always the first ones
    ui.listWidget->setDragDropMode(QAbstractItemView::NoDragDrop);
    updateButtons();
}

//-------------------------------------------------------------------------------------
WidgetPropPluginsSearchPaths::~WidgetPropPluginsSearchPaths()
{
}

//-------------------------------------------------------------------------------------
void WidgetPropPluginsSearchPaths::readSettings()
{
    ui.listWidget->clear();

    const QStringList fixedPaths =
        QStringList(QCoreApplication::applicationDirPath()) + PluginSearchPaths::buildPaths();
    m_numFixedPaths = fixedPaths.size();

    foreach (const QString& path, fixedPaths)
    {
        QListWidgetItem* item = new QListWidgetItem(QDir::toNativeSeparators(path), ui.listWidget);
        item->setFlags(Qt::NoItemFlags);
    }

    foreach (const QString& path, PluginSearchPaths::readSettings())
    {
        ui.listWidget->addItem(QDir::toNativeSeparators(path));
    }

    updateButtons();
}

//-------------------------------------------------------------------------------------
void WidgetPropPluginsSearchPaths::writeSettings()
{
    QStringList paths;

    for (int i = m_numFixedPaths; i < ui.listWidget->count(); ++i)
    {
        paths.append(QDir::fromNativeSeparators(ui.listWidget->item(i)->text()));
    }

    PluginSearchPaths::writeSettings(paths);
}

//-------------------------------------------------------------------------------------
void WidgetPropPluginsSearchPaths::updateButtons()
{
    const int row = ui.listWidget->currentRow();
    ui.btnRemove->setEnabled(row >= m_numFixedPaths);
    ui.btnMoveUp->setEnabled(row > m_numFixedPaths);
    ui.btnMoveDown->setEnabled(row >= m_numFixedPaths && row < ui.listWidget->count() - 1);
}

//-------------------------------------------------------------------------------------
void WidgetPropPluginsSearchPaths::moveCurrentItem(int offset)
{
    const int row = ui.listWidget->currentRow();
    QListWidgetItem* item = ui.listWidget->takeItem(row);
    ui.listWidget->insertItem(row + offset, item);
    ui.listWidget->setCurrentItem(item);
    updateButtons();
}

//-------------------------------------------------------------------------------------
void WidgetPropPluginsSearchPaths::on_listWidget_currentItemChanged(
    QListWidgetItem* /*current*/, QListWidgetItem* /*previous*/)
{
    updateButtons();
}

//-------------------------------------------------------------------------------------
void WidgetPropPluginsSearchPaths::on_btnAdd_clicked()
{
    QString path = QFileDialog::getExistingDirectory(this, tr("Add Plugin Search Path"));

    if (path.isEmpty())
    {
        return;
    }

    QDir dir(path);

    if (!dir.exists("plugins") && !dir.exists("designer"))
    {
        QMessageBox::warning(
            this,
            tr("Add Plugin Search Path"),
            tr("The folder '%1' contains neither a sub-folder 'plugins' nor a sub-folder "
               "'designer'. No plugins can be loaded from this folder.")
                .arg(QDir::toNativeSeparators(path)));
        return;
    }

    path = QDir::toNativeSeparators(path);

    if (ui.listWidget->findItems(path, Qt::MatchFixedString).isEmpty())
    {
        ui.listWidget->addItem(path);
        ui.listWidget->setCurrentRow(ui.listWidget->count() - 1);
    }

    updateButtons();
}

//-------------------------------------------------------------------------------------
void WidgetPropPluginsSearchPaths::on_btnRemove_clicked()
{
    delete ui.listWidget->takeItem(ui.listWidget->currentRow());
    updateButtons();
}

//-------------------------------------------------------------------------------------
void WidgetPropPluginsSearchPaths::on_btnMoveUp_clicked()
{
    moveCurrentItem(-1);
}

//-------------------------------------------------------------------------------------
void WidgetPropPluginsSearchPaths::on_btnMoveDown_clicked()
{
    moveCurrentItem(1);
}

} // end namespace ito
