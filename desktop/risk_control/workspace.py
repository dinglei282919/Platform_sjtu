"""Route desktop risk-control pages and manage their shared service."""
from PySide6.QtWidgets import QStackedWidget, QVBoxLayout, QWidget

from platform_core.risk_control import (CCSC_TITLE, DNN_CONTROL_TITLE, DNN_TRAINING_TITLE,
                                       FDI_TITLE, NAVIGATION, REPLAY_TITLE, SCSC_TITLE)
from platform_core.risk_control.service import ControlService
from platform_core.task_manager import TaskManager

from .controls import control_page_style
from .dnn_mpc_page import DnnMpcPage
from .integrated_page import IntegratedPage


class RiskWorkspace(QWidget):
    def __init__(self, service=None):
        super().__init__()
        self.setObjectName("cstrWorkspace")
        self.setStyleSheet(control_page_style("cstrWorkspace"))
        self.manager = None if service else TaskManager()
        self.service = service or ControlService(self.manager)
        shell = QVBoxLayout(self)
        shell.setContentsMargins(16, 16, 16, 16)
        self.pages = QStackedWidget()
        shell.addWidget(self.pages)
        self.dnn_mpc_page = DnnMpcPage(self.service)
        self.integrated_page = IntegratedPage(getattr(self.service, "integrated", None))
        self.pages.addWidget(self.integrated_page)
        self.pages.addWidget(self.dnn_mpc_page)
        self.healing_pages = {}
        self.fdi_page = None
        self.replay_page = None
        self.current_page = NAVIGATION[0]

    def select_page(self, name):
        if name in (DNN_TRAINING_TITLE, DNN_CONTROL_TITLE):
            page = self.dnn_mpc_page
            if name == DNN_CONTROL_TITLE:
                page.open_control()
            else:
                page.setCurrentIndex(0)
        elif name in (SCSC_TITLE, CCSC_TITLE):
            method = "scsc" if name == SCSC_TITLE else "ccsc"
            if method not in self.healing_pages:
                from .healing_page import HealingPage
                self.healing_pages[method] = HealingPage(self.service.healing, method)
                self.pages.addWidget(self.healing_pages[method])
            page = self.healing_pages[method]
        elif name == FDI_TITLE:
            if self.fdi_page is None:
                from .fdi_page import FdiPage
                self.fdi_page = FdiPage(self.service.fdi)
                self.pages.addWidget(self.fdi_page)
            page = self.fdi_page
        elif name == REPLAY_TITLE:
            if self.replay_page is None:
                from .replay_page import ReplayPage
                self.replay_page = ReplayPage(self.service.replay)
                self.pages.addWidget(self.replay_page)
            page = self.replay_page
        else:
            name, page = NAVIGATION[0], self.integrated_page
        self.current_page = name
        self.pages.setCurrentWidget(page)

    def shutdown(self):
        self.integrated_page.shutdown()
        for page in (self.dnn_mpc_page, *self.healing_pages.values(), self.fdi_page, self.replay_page):
            if page is not None:
                page.stop_display()
        self.service.close()
        if self.manager:
            self.manager.shutdown()
