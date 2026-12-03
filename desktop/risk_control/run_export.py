"""Desktop file actions for CSTR simulation records."""
import json

from PySide6.QtCore import QIODevice, QSaveFile, Qt
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QMessageBox

from .layout import action_button


def open_record_button(page, module, *, branch=None):
    def choose_file():
        path, _ = QFileDialog.getOpenFileName(page, "导入历史记录", "", "实验记录 (*.json);;所有文件 (*)")
        if path:
            from .record_browser import RecordBrowser
            viewer = RecordBrowser(page, initial_branch=branch() if branch else None)
            viewer.open_file(path, module)

    return action_button("导入历史记录", choose_file)


def add_record_actions(page, module, command, export, *, branch=None):
    """Keep record import above the three run actions in the configuration card."""
    page.parameters.addWidget(open_record_button(page, module, branch=branch), 0, Qt.AlignLeft)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    end = action_button("结束", lambda: command("end"))
    reset = action_button("复位", lambda: command("reset"))
    save = action_button("导出记录", export)
    for button in (end, reset, save):
        row.addWidget(button, 1)
    page.parameters.addLayout(row)
    return end, reset, save


def save_selected_run(page, session, run, module):
    path, _ = QFileDialog.getSaveFileName(
        page, "导出记录", f"cstr-{module}-{run}.json", "JSON (*.json)")
    if not path:
        return
    try:
        report = session.export(run)
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")
        target = QSaveFile(path)
        if not target.open(QIODevice.WriteOnly) or target.write(payload) != len(payload) or not target.commit():
            raise OSError(target.errorString())
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        QMessageBox.warning(page, "导出失败", str(exc))
