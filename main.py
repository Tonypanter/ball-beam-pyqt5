import os
import sys
import numpy as np
import control as ctrl

from PyQt5 import uic
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QBoxLayout,
    QSizePolicy,
    QMessageBox,
    QLabel,
)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Circle

from controller_design import (
    BallBeamParams,
    ControllerRequest,
    design_controller,
)

from additional_controllers import (
    AdditionalControllerRequest,
    design_additional_controller,
)

def clear_layout(layout):
    """Obriši sve widgete iz layouta. Koristi se za matplotlib canvase."""
    while layout.count():
        item = layout.takeAt(0)

        widget = item.widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()

        child_layout = item.layout()
        if child_layout is not None:
            clear_layout(child_layout)


def detach_layout_items(layout):
    """Makni iteme iz layouta, ali ne briši widgete. Koristi se za resultsPanel."""
    while layout.count():
        item = layout.takeAt(0)

        widget = item.widget()
        if widget is not None:
            widget.setParent(None)

        child_layout = item.layout()
        if child_layout is not None:
            detach_layout_items(child_layout)


def create_plot_canvas(parent_widget):
    figure = Figure(figsize=(5, 3), dpi=100)
    canvas = FigureCanvas(figure)

    canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    canvas.updateGeometry()

    layout = parent_widget.layout()

    if layout is None:
        layout = QVBoxLayout(parent_widget)
    else:
        clear_layout(layout)

    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(canvas)

    ax = figure.add_subplot(111)

    return figure, canvas, ax


def get_poles(system):
    if hasattr(ctrl, "poles"):
        return ctrl.poles(system)

    return ctrl.pole(system)


def get_zeros(system):
    if hasattr(ctrl, "zeros"):
        return ctrl.zeros(system)

    return ctrl.zero(system)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self._initializing = True
        self._updating_gui = False
        self._simulation_has_run = False

        self._k_input_unlocked = False
        self._manual_k_override = False

        current_dir = os.path.dirname(os.path.abspath(__file__))
        ui_path = os.path.join(current_dir, "main.ui")

        uic.loadUi(ui_path, self)

        self.validate_ui_objects()

        self.mainSplitter.setStretchFactor(0, 2)
        self.mainSplitter.setStretchFactor(1, 3)
        self.mainSplitter.setSizes([300, 500])

        self.anim_fig, self.anim_canvas, self.anim_ax = create_plot_canvas(
            self.animationWidget
        )

        self.closed_fig, self.closed_canvas, self.closed_ax = create_plot_canvas(
            self.closedLoopPlotWidget
        )

        self.open_fig, self.open_canvas, self.open_ax = create_plot_canvas(
            self.openLoopPlotWidget
        )

        self.pz_fig, self.pz_canvas, self.pz_ax = create_plot_canvas(
            self.pzMapPlotWidget
        )

        self.control_fig, self.control_canvas, self.control_ax = create_plot_canvas(
            self.controlSignalPlotWidget
        )

        self.animation_timer = QTimer(self)
        self.animation_timer.setInterval(30)
        self.animation_timer.timeout.connect(self.update_animation)

        self.anim_t = None
        self.anim_y = None
        self.anim_u = None
        self.anim_index = 0
        self.anim_step = 1
        self.anim_u_scale = 1.0

        self.configure_inputs()
        self.configure_tabs()
        self.configure_results_panel()
        self.draw_empty_plots()

        self.connect_input_signals()
        self.update_input_states()

        self._initializing = False

        # Pri pokretanju se NE pokreće simulacija i NE kreće animacija.
        # Parametri su učitani, ali korisnik mora pritisnuti Start Simulation.
        self.draw_static_animation()

        if self.inputs_are_ready_for_simulation():
            self.update_results_panel_ready()
        else:
            self.update_results_panel_waiting()

    def validate_ui_objects(self):
        required_names = [
            "mainSplitter",
            "animationWidget",
            "closedLoopPlotWidget",
            "openLoopPlotWidget",
            "pzMapPlotWidget",
            "controlSignalPlotWidget",
            "m_input",
            "R_input",
            "d_input",
            "L_input",
            "J_input",
            "Ts_input",
            "Mp_input",
            "rRef_input",
            "controllerComboBox",
            "startButton",
        ]

        missing = []

        for name in required_names:
            if not hasattr(self, name):
                missing.append(name)

        if missing:
            missing_text = "\n".join(missing)

            raise AttributeError(
                "U main.ui nedostaju ovi objectName nazivi:\n\n"
                f"{missing_text}\n\n"
                "Provjeri Object Inspector u Qt Designeru."
            )

    def configure_inputs(self):
        self.m_input.setDecimals(4)
        self.m_input.setRange(0.0, 10.0)
        self.m_input.setSingleStep(0.01)
        self.m_input.setValue(0.11)
        self.m_input.setSuffix(" kg")

        self.R_input.setDecimals(4)
        self.R_input.setRange(0.0, 1.0)
        self.R_input.setSingleStep(0.001)
        self.R_input.setValue(0.015)
        self.R_input.setSuffix(" m")

        self.d_input.setDecimals(4)
        self.d_input.setRange(0.0, 1.0)
        self.d_input.setSingleStep(0.001)
        self.d_input.setValue(0.03)
        self.d_input.setSuffix(" m")

        self.L_input.setDecimals(3)
        self.L_input.setRange(0.0, 10.0)
        self.L_input.setSingleStep(0.1)
        self.L_input.setValue(1.0)
        self.L_input.setSuffix(" m")

        self.J_input.setDecimals(10)
        self.J_input.setRange(0.0, 1.0)
        self.J_input.setSingleStep(1e-6)
        self.J_input.setValue(9.99e-6)
        self.J_input.setSuffix(" kg.m²")

        self.Ts_input.setDecimals(2)
        self.Ts_input.setRange(0.0, 30.0)
        self.Ts_input.setSingleStep(0.1)
        self.Ts_input.setValue(3.0)
        self.Ts_input.setSuffix(" s")

        self.Mp_input.setDecimals(2)
        self.Mp_input.setRange(0.0, 100.0)
        self.Mp_input.setSingleStep(0.5)
        self.Mp_input.setValue(5.0)
        self.Mp_input.setSuffix(" %")

        self.rRef_input.setDecimals(3)
        self.rRef_input.setRange(-10.0, 10.0)
        self.rRef_input.setSingleStep(0.05)
        self.rRef_input.setValue(0.25)
        self.rRef_input.setSuffix(" m")
        self.rRef_input.setToolTip(
            "Željeni položaj kuglice u metrima, mjereno od sredine grede."
        )

        # ----------------------------------------------------
        # K_input je opcionalan
        # ----------------------------------------------------
        if hasattr(self, "K_input"):
            self.K_input.setDecimals(3)
            self.K_input.setRange(0.0, 100000.0)
            self.K_input.setSingleStep(0.1)
            self.K_input.setValue(0.0)
            self.K_input.setEnabled(False)
            self.K_input.setToolTip(
                "K će biti dostupan za ručno podešavanje nakon prve simulacije."
                )
            
        if hasattr(self, "Kp_input"):
            self.Kp_input.setDecimals(4)
            self.Kp_input.setRange(0.0, 1000000.0)
            self.Kp_input.setSingleStep(0.1)
            self.Kp_input.setValue(1.0)
            self.Kp_input.setEnabled(False)

        if hasattr(self, "Ki_input"):
            self.Ki_input.setDecimals(4)
            self.Ki_input.setRange(0.0, 1000000.0)
            self.Ki_input.setSingleStep(0.1)
            self.Ki_input.setValue(0.0)
            self.Ki_input.setEnabled(False)

        if hasattr(self, "Kd_input"):
            self.Kd_input.setDecimals(4)
            self.Kd_input.setRange(0.0, 1000000.0)
            self.Kd_input.setSingleStep(0.1)
            self.Kd_input.setValue(0.0)
            self.Kd_input.setEnabled(False)
        # ----------------------------------------------------
        # Izbor regulatora - za sada samo PT2
        # ----------------------------------------------------
        self.controllerComboBox.clear()
        self.controllerComboBox.addItems([
            "PT2 Analytic",
            "P",
            "PD",
            "PID",
            ])
        self.controllerComboBox.setCurrentText("PT2 Analytic")

        self.startButton.setText("Start Simulation")

        self.update_input_states()

    def configure_tabs(self):
        if hasattr(self, "tabWidget"):
            if self.tabWidget.count() >= 1:
                self.tabWidget.setTabText(0, "Closed-loop response")
            if self.tabWidget.count() >= 2:
                self.tabWidget.setTabText(1, "Open-loop response")
            if self.tabWidget.count() >= 3:
                self.tabWidget.setTabText(2, "Pole-zero map")
            if self.tabWidget.count() >= 4:
                self.tabWidget.setTabText(3, "Control signal u(t)")

    def configure_results_panel(self):
        """
        Uredi resultsPanel ispod animacije.

        Očekivani objectName-ovi u main.ui:
        - resultsPanel
        - criteriaSummaryLabel
        - measuredResultsLabel
        - controllerParamsLabel
        - statusLabel

        Ako neki label ne postoji u main.ui, kod ga napravi automatski.
        """
        if not hasattr(self, "resultsPanel"):
            return

        if hasattr(self.resultsPanel, "setTitle"):
            self.resultsPanel.setTitle("Simulation Results")

        self.resultsPanel.setMinimumHeight(150)
        self.resultsPanel.setMaximumHeight(230)

        self.criteriaSummaryLabel = self.get_or_create_result_label(
            "criteriaSummaryLabel"
        )
        self.measuredResultsLabel = self.get_or_create_result_label(
            "measuredResultsLabel"
        )
        self.controllerParamsLabel = self.get_or_create_result_label(
            "controllerParamsLabel"
        )
        self.statusLabel = self.get_or_create_result_label("statusLabel")

        layout = self.resultsPanel.layout()

        if layout is None:
            layout = QHBoxLayout(self.resultsPanel)
        else:
            detach_layout_items(layout)

        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(10)

        for label in [
            self.criteriaSummaryLabel,
            self.measuredResultsLabel,
            self.controllerParamsLabel,
        ]:
            label.setParent(self.resultsPanel)
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            label.setMinimumWidth(180)
            label.setStyleSheet(
                "QLabel {"
                "background-color: #ffffff;"
                "border: 1px solid #d0d0d0;"
                "border-radius: 5px;"
                "padding: 6px;"
                "font-size: 12px;"
                "}"
            )

        self.statusLabel.setParent(self.resultsPanel)
        self.statusLabel.setWordWrap(True)
        self.statusLabel.setAlignment(Qt.AlignCenter)
        self.statusLabel.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.statusLabel.setMinimumWidth(130)
        self.statusLabel.setMaximumWidth(170)

        result_labels = [
            (self.criteriaSummaryLabel, 2),
            (self.measuredResultsLabel, 2),
            (self.controllerParamsLabel, 2),
            (self.statusLabel, 1),
        ]

        if isinstance(layout, QGridLayout):
            for column, (label, stretch) in enumerate(result_labels):
                layout.addWidget(label, 0, column)
                layout.setColumnStretch(column, stretch)
        elif isinstance(layout, QBoxLayout):
            for label, stretch in result_labels:
                layout.addWidget(label, stretch)
        else:
            for label, _stretch in result_labels:
                layout.addWidget(label)

        self.update_results_panel_waiting()

    def get_or_create_result_label(self, object_name):
        label = getattr(self, object_name, None)

        if label is None:
            label = QLabel(self.resultsPanel)
            label.setObjectName(object_name)
            setattr(self, object_name, label)

        return label

    def connect_input_signals(self):
        parameter_inputs = [
            self.m_input,
            self.R_input,
            self.d_input,
            self.L_input,
            self.J_input,
            self.Ts_input,
            self.Mp_input,
            self.rRef_input,
        ]
        for optional_input_name in ["Kp_input", "Ki_input", "Kd_input"]:
            if hasattr(self, optional_input_name):
                parameter_inputs.append(getattr(self, optional_input_name))

        # Promjena ulaza više ne pokreće simulaciju automatski.
        # Simulacija se pokreće samo pritiskom na Start Simulation.
        for input_widget in parameter_inputs:
            input_widget.valueChanged.connect(
                lambda _value, widget=input_widget: self.on_input_changed(widget)
            )

        self.controllerComboBox.currentTextChanged.connect(self.on_controller_changed)

        if hasattr(self, "K_input"):
            self.K_input.valueChanged.connect(self.on_k_changed)

        self.startButton.clicked.connect(self.run_simulation)

    def on_input_changed(self, changed_widget=None):
        if self._initializing:
            return

        if self._updating_gui:
            return

        # r_ref ne mijenja projektirani regulator, samo amplitudu/reference simulacije.
        reference_changed = changed_widget is self.rRef_input

        if not reference_changed:
            self._manual_k_override = False
            self._k_input_unlocked = False

            if hasattr(self, "K_input"):
                self._updating_gui = True
                old_signal_state = self.K_input.blockSignals(True)

                try:
                    self.K_input.setEnabled(False)
                    self.K_input.setToolTip(
                        "Promijenjeni su parametri sustava. "
                        "Pritisni Start Simulation za novi automatski izračun K."
                    )
                finally:
                    self.K_input.blockSignals(old_signal_state)
                    self._updating_gui = False

        self.mark_simulation_as_not_started()
    def get_selected_controller_method(self):
        return self.controllerComboBox.currentText()

    def update_input_states(self):
        method = self.get_selected_controller_method()

        # PT2: koristi K_input nakon prve simulacije.
        if hasattr(self, "K_input"):
            if method == "PT2 Analytic":
                self.K_input.setEnabled(self._k_input_unlocked)
                self.K_input.setToolTip(
                    "Nakon prve simulacije možeš ručno promijeniti K."
                )
            else:
                self.K_input.setEnabled(False)
                self.K_input.setToolTip(
                    "K_input se koristi samo za PT2 Analytic metodu."
                )

        # P regulator: koristi samo Kp.
        if hasattr(self, "Kp_input"):
            self.Kp_input.setEnabled(method in ["P", "PD", "PID"])

        # Ki se koristi samo za PID.
        if hasattr(self, "Ki_input"):
            self.Ki_input.setEnabled(method == "PID")

        # Kd se koristi za PD i PID.
        if hasattr(self, "Kd_input"):
            self.Kd_input.setEnabled(method in ["PD", "PID"])

    def set_default_controller_gains(self, method):
        if self._initializing:
            return

        self._updating_gui = True

        try:
            if method == "P":
                if hasattr(self, "Kp_input"):
                    self.Kp_input.setValue(1.0)
                if hasattr(self, "Ki_input"):
                    self.Ki_input.setValue(0.0)
                if hasattr(self, "Kd_input"):
                    self.Kd_input.setValue(0.0)

            elif method == "PD":
                if hasattr(self, "Kp_input"):
                    self.Kp_input.setValue(1.0)
                if hasattr(self, "Ki_input"):
                    self.Ki_input.setValue(0.0)
                if hasattr(self, "Kd_input"):
                    self.Kd_input.setValue(1.0)

            elif method == "PID":
                if hasattr(self, "Kp_input"):
                    self.Kp_input.setValue(5.0)
                if hasattr(self, "Ki_input"):
                    self.Ki_input.setValue(0.1)
                if hasattr(self, "Kd_input"):
                    self.Kd_input.setValue(5.0)

        finally:
            self._updating_gui = False

    def on_controller_changed(self, *args):
        if self._initializing:
            return

        selected_method = self.get_selected_controller_method()

        self._manual_k_override = False

        if selected_method != "PT2 Analytic":
            self._k_input_unlocked = False
            self.set_default_controller_gains(selected_method)

        self.update_input_states()
        self.mark_simulation_as_not_started()

    def on_k_changed(self, *args):
        if self._initializing:
            return

        if self._updating_gui:
            return

        if not self._k_input_unlocked:
            return

        self._manual_k_override = True
        self.mark_simulation_as_not_started()

        self.set_status_label("Manual K\nPress Start", ok=None)

    def mark_simulation_as_not_started(self):
        self._simulation_has_run = False
        self.animation_timer.stop()
        self.draw_static_animation()
        self.draw_empty_plots()

        if self.inputs_are_ready_for_simulation():
            self.update_results_panel_ready()
        else:
            self.update_results_panel_waiting()

    def get_input_validation_message(self):
        invalid_items = []

        checks = [
            ("m", self.m_input.value(), "kg"),
            ("R", self.R_input.value(), "m"),
            ("d", self.d_input.value(), "m"),
            ("L", self.L_input.value(), "m"),
            ("J", self.J_input.value(), "kg.m²"),
            ("Ts", self.Ts_input.value(), "s"),
        ]

        for name, value, unit in checks:
            if float(value) <= 0.0:
                invalid_items.append(f"{name} > 0 {unit}")

        Mp_percent = float(self.Mp_input.value())

        if Mp_percent <= 0.0 or Mp_percent >= 100.0:
            invalid_items.append("0% < Mp < 100%")

        r_ref = float(self.rRef_input.value())
        L_value = float(self.L_input.value())

        if L_value > 0.0 and abs(r_ref) > L_value / 2.0:
            invalid_items.append(
                "Referenca r_ref mora biti unutar grede: "
                f"od {-L_value / 2.0:.3f} m do {L_value / 2.0:.3f} m"
            )

        if self._manual_k_override and hasattr(self, "K_input"):
            K_manual = float(self.K_input.value())

            if K_manual <= 0.0:
                invalid_items.append("K > 0")

        method = self.get_selected_controller_method()

        if method in ["P", "PD", "PID"]:
            if not hasattr(self, "Kp_input"):
                invalid_items.append("Kp_input nedostaje u GUI-ju")
            elif float(self.Kp_input.value()) <= 0.0:
                invalid_items.append("Kp > 0")

        if method == "PID":
            if not hasattr(self, "Ki_input"):
                invalid_items.append("Ki_input nedostaje u GUI-ju")
            elif float(self.Ki_input.value()) < 0.0:
                invalid_items.append("Ki >= 0")

        if method in ["PD", "PID"]:
            if not hasattr(self, "Kd_input"):
                invalid_items.append("Kd_input nedostaje u GUI-ju")
            elif float(self.Kd_input.value()) < 0.0:
                invalid_items.append("Kd >= 0")

        return "" if not invalid_items else "Potrebno postaviti: " + ", ".join(invalid_items)

    def inputs_are_ready_for_simulation(self):
        return self.get_input_validation_message() == ""

    def read_ball_beam_params(self):
        return BallBeamParams(
            m=float(self.m_input.value()),
            R=float(self.R_input.value()),
            d=float(self.d_input.value()),
            L=float(self.L_input.value()),
            J=float(self.J_input.value()),
            g=9.81,
        )

    def read_manual_k(self):
        if hasattr(self, "K_input"):
            return float(self.K_input.value())

        return 1.0

    def update_results_panel_waiting(self):
        self.set_optional_label_text(
            "criteriaSummaryLabel",
            "Criteria\nTs: -\nMp: -\nr_ref: -",
        )
        self.set_optional_label_text(
            "measuredResultsLabel",
            "Measured\nK: -\nSettling time: -\nOvershoot: -\ne_ss: -",
        )
        self.set_optional_label_text(
            "controllerParamsLabel",
            "Calculated parameters\nζ: -\nωn: -\nz: -\nk: -",
        )
        self.set_status_label("Not started", ok=None)

    def update_results_panel_ready(self):
        Ts_target = float(self.Ts_input.value())
        Mp_percent = float(self.Mp_input.value())
        r_ref = float(self.rRef_input.value())

        self.set_optional_label_text(
            "criteriaSummaryLabel",
            "Criteria\n"
            f"Ts < {Ts_target:.2f} s\n"
            f"Mp < {Mp_percent:.2f}%\n"
            f"r_ref = {r_ref:.3f} m",
        )
        self.set_optional_label_text(
            "measuredResultsLabel",
            "Measured\nK: -\nSettling time: -\nOvershoot: -\ne_ss: -",
        )
        self.set_optional_label_text(
            "controllerParamsLabel",
            "Calculated parameters\nζ: -\nωn: -\nz: -\nk: -",
        )
        self.set_status_label("Ready\nPress Start", ok=None)

    def update_results_panel_invalid(self, validation_message):
        self.set_optional_label_text(
            "criteriaSummaryLabel",
            "Criteria\nInvalid input",
        )
        self.set_optional_label_text(
            "measuredResultsLabel",
            "Measured\n-",
        )
        self.set_optional_label_text(
            "controllerParamsLabel",
            validation_message,
        )
        self.set_status_label("Invalid input", ok=False)

    def update_results_panel_error(self, error):
        self.set_optional_label_text(
            "criteriaSummaryLabel",
            "Criteria\nSimulation error",
        )
        self.set_optional_label_text(
            "measuredResultsLabel",
            "Measured\n-",
        )
        self.set_optional_label_text(
            "controllerParamsLabel",
            f"Error\n{error}",
        )
        self.set_status_label("Error", ok=False)

    def update_results_panel_success(
        self,
        params,
        result,
        Ts_target,
        Mp_target,
        Mp_real,
        Ts_real,
        criteria_ok,
        r_ref,
        y_final,
        manual_k_used=False
    ):
        if np.isfinite(Ts_real):
            Ts_text = f"{Ts_real:.2f} s"
        else:
            Ts_text = "nije se smirio"

        e_ss = r_ref - y_final
        method = str(result.method).strip()

        # ----------------------------------------------------
        # Criteria panel
        # ----------------------------------------------------
        self.set_optional_label_text(
            "criteriaSummaryLabel",
            "Criteria\n"
            f"Ts < {Ts_target:.2f} s\n"
            f"Mp < {Mp_target * 100:.2f}%\n"
            f"r_ref = {r_ref:.3f} m\n\n"
            "Plant\n"
            f"k = {result.k:.4f}",
        )

        # ----------------------------------------------------
        # Measured panel
        # Ovo su stvarno izmjereni rezultati simulacije.
        # Zato ih prikazujemo za sve regulatore jednako.
        # ----------------------------------------------------
        self.set_optional_label_text(
            "measuredResultsLabel",
            "Measured\n"
            f"Settling time = {Ts_text}\n"
            f"Overshoot = {Mp_real * 100:.2f}%\n"
            f"e_ss = {e_ss:.4g} m",
        )

        # ----------------------------------------------------
        # Controller parameters panel
        # Ovdje prikaz ovisi o odabranom regulatoru.
        # ----------------------------------------------------
        if method == "P":
            Kp = float(self.Kp_input.value()) if hasattr(self, "Kp_input") else float(result.K)

            controller_text = (
                "Controller parameters\n"
                "Method = P\n"
                f"Kp = {Kp:.4f}"
            )

        elif method == "PD":
            Kp = float(self.Kp_input.value()) if hasattr(self, "Kp_input") else float(result.K)
            Kd = float(self.Kd_input.value()) if hasattr(self, "Kd_input") else 0.0

            controller_text = (
                "Controller parameters\n"
                "Method = PD\n"
                f"Kp = {Kp:.4f}\n"
                f"Kd = {Kd:.4f}\n"
                "N = 100"
            )

        elif method == "PID":
            Kp = float(self.Kp_input.value()) if hasattr(self, "Kp_input") else float(result.K)
            Ki = float(self.Ki_input.value()) if hasattr(self, "Ki_input") else 0.0
            Kd = float(self.Kd_input.value()) if hasattr(self, "Kd_input") else 0.0

            controller_text = (
                "Controller parameters\n"
                "Method = PID\n"
                f"Kp = {Kp:.4f}\n"
                f"Ki = {Ki:.4f}\n"
                f"Kd = {Kd:.4f}\n"
                "N = 100"
            )

        else:
            if manual_k_used:
                method_text = "PT2 Analytic + manual K"
            else:
                method_text = "PT2 Analytic"

            extra_lines = []
            result_info = getattr(result, "info", {}) or {}

            if "gamma_deg" in result_info:
                extra_lines.append(f"γ = {result_info['gamma_deg']:.2f}°")

            if "w_star" in result_info:
                extra_lines.append(f"ω* = {result_info['w_star']:.3f} rad/s")

            if "phase_star_deg" in result_info:
                extra_lines.append(f"phase* = {result_info['phase_star_deg']:.2f}°")

            extra_text = ""
            if extra_lines:
                extra_text = "\n" + "\n".join(extra_lines)

            controller_text = (
                "Calculated parameters\n"
                f"Method = {method_text}\n"
                f"ζ = {result.zeta:.3f}\n"
                f"ωn = {result.wn:.3f} rad/s\n"
                f"z = {result.z:.3f}\n"
                f"K = {result.K:.3f}"
                f"{extra_text}"
            )

        self.set_optional_label_text(
            "controllerParamsLabel",
            controller_text,
        )

        self.set_status_label(
            "Criteria Met" if criteria_ok else "Criteria NOT Met",
            criteria_ok,
        )

    def set_optional_label_text(self, object_name, text):
        label = getattr(self, object_name, None)

        if label is not None:
            label.setText(text)

    def set_status_label(self, text, ok=None):
        label = getattr(self, "statusLabel", None)

        if label is None:
            return

        if ok is True:
            symbol = "✔"
            color = "#2e7d32"
            background = "#e8f5e9"
        elif ok is False:
            symbol = "✘"
            color = "#c62828"
            background = "#ffebee"
        else:
            symbol = "●"
            color = "#666666"
            background = "#f5f5f5"

        label.setText(
            f"<div style='font-size: 28px; font-weight: bold; color: {color};'>"
            f"{symbol}</div>"
            f"<div style='font-size: 12px; font-weight: bold; color: {color};'>"
            f"{text}</div>"
        )
        label.setStyleSheet(
            "QLabel {"
            f"background-color: {background};"
            f"color: {color};"
            "border: 1px solid #cfcfcf;"
            "border-radius: 5px;"
            "padding: 6px;"
            "}"
        )

    def draw_empty_plots(self):
        self.draw_empty_plot(
            self.closed_ax,
            self.closed_fig,
            self.closed_canvas,
            "Closed-loop Step Response",
            "Time [s]",
            "Ball position r [m]",
        )
        self.draw_empty_plot(
            self.open_ax,
            self.open_fig,
            self.open_canvas,
            "Open-loop Response",
            "Time [s]",
            "Ball position r [m]",
        )
        self.draw_empty_plot(
            self.pz_ax,
            self.pz_fig,
            self.pz_canvas,
            "Pole-Zero Map",
            "Real axis",
            "Imaginary axis",
        )
        self.draw_empty_plot(
            self.control_ax,
            self.control_fig,
            self.control_canvas,
            "Control Signal u(t)",
            "Time [s]",
            "u(t)",
        )

    def draw_empty_plot(self, ax, figure, canvas, title, xlabel, ylabel):
        ax.clear()
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.text(
            0.5,
            0.5,
            "Press Start Simulation",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        figure.tight_layout()
        canvas.draw()

    def run_simulation(self):
        validation_message = self.get_input_validation_message()

        if validation_message:
            self.animation_timer.stop()
            self.draw_static_animation()
            self.draw_empty_plots()
            self.update_results_panel_invalid(validation_message)
            return

        try:
            Ts_target = float(self.Ts_input.value())

            Mp_percent = float(self.Mp_input.value())
            Mp_target = Mp_percent / 100.0

            if Mp_target <= 0.0 or Mp_target >= 1.0:
                raise ValueError(
                    "Overshoot mora biti između 0% i 100%. Primjer: 5 za 5%."
                )

            params = self.read_ball_beam_params()

            selected_method = self.get_selected_controller_method().strip()
            use_manual_k = False

            if selected_method == "PT2 Analytic":
                use_manual_k = (
                    self._k_input_unlocked
                    and self._manual_k_override
                    and hasattr(self, "K_input")
                )

                if use_manual_k:
                    controller_method = "Manual K"
                    K_manual = float(self.K_input.value())
                else:
                    controller_method = "PT2 Analytic"
                    K_manual = 0.0

                request = ControllerRequest(
                    method=controller_method,
                    Ts=Ts_target,
                    Mp=Mp_target,
                    K_manual=K_manual,
                    N=100.0,
                    use_prefilter=True,
                )

                result = design_controller(params, request)

            elif selected_method in ["P", "PD", "PID"]:
                request = AdditionalControllerRequest(
                    method=selected_method,
                    Kp=float(self.Kp_input.value()) if hasattr(self, "Kp_input") else 0.0,
                    Ki=float(self.Ki_input.value()) if hasattr(self, "Ki_input") else 0.0,
                    Kd=float(self.Kd_input.value()) if hasattr(self, "Kd_input") else 0.0,
                    N=100.0,
                    use_prefilter=False,
                )

                result = design_additional_controller(params, request)

            else:
                raise ValueError(f"Nepoznat regulator: {selected_method}")

            P = result.P
            K = result.K

            if hasattr(self, "K_input"):
                self._updating_gui = True
                old_signal_state = self.K_input.blockSignals(True)

                try:
                    if selected_method == "PT2 Analytic":
                        self.K_input.setValue(float(result.K))
                        self.K_input.setEnabled(True)
                        self.K_input.setToolTip(
                            "Možeš ručno promijeniti K i zatim ponovno pritisnuti Start Simulation."
                        )
                        self._k_input_unlocked = True
                    else:
                        self.K_input.setEnabled(False)
                        self.K_input.setToolTip(
                            "K_input se koristi samo za PT2 Analytic metodu."
                        )
                        self._k_input_unlocked = False
                finally:
                    self.K_input.blockSignals(old_signal_state)
                    self._updating_gui = False

            closed_loop = result.closed_loop
            closed_loop_raw = result.closed_loop_raw
            U = result.U

            t_end = max(6.0, 3.0 * Ts_target)
            t = np.linspace(0.0, t_end, 2000)

            r_ref = float(self.rRef_input.value())

            t_cl, y_cl = ctrl.step_response(r_ref * closed_loop, T=t)
            t_ol, y_ol = ctrl.step_response(P, T=t)
            t_u, u = ctrl.step_response(r_ref * U, T=t)

            t_cl = np.asarray(t_cl).squeeze()
            y_cl = np.asarray(y_cl).squeeze()

            t_ol = np.asarray(t_ol).squeeze()
            y_ol = np.asarray(y_ol).squeeze()

            t_u = np.asarray(t_u).squeeze()
            u = np.asarray(u).squeeze()

            response_ok, response_message = self.response_is_valid(y_cl, u)

            if not response_ok:
                self.animation_timer.stop()
                self.draw_empty_plots()
                self.update_results_panel_error(response_message)
                return

            Mp_real, Ts_real = self.check_criteria(t_cl, y_cl)

            criteria_ok = (
                np.isfinite(Ts_real)
                and Mp_real <= Mp_target
                and Ts_real <= Ts_target
            )

            self.plot_closed_loop(
                t_cl,
                y_cl,
                Ts_target,
                Mp_target,
                Mp_real,
                Ts_real,
                r_ref,
            )

            self.plot_open_loop(t_ol, y_ol, result.k)
            self.plot_pz_map(closed_loop_raw)
            self.plot_control_signal(t_u, u)

            y_final = float(y_cl[-1])

            self.update_results_panel_success(
                params=params,
                result=result,
                Ts_target=Ts_target,
                Mp_target=Mp_target,
                Mp_real=Mp_real,
                Ts_real=Ts_real,
                criteria_ok=criteria_ok,
                r_ref=r_ref,
                y_final=y_final,
                manual_k_used=use_manual_k,
            )

            self._simulation_has_run = True
            self.start_animation(t_cl, y_cl, u)

        except Exception as error:
            self.animation_timer.stop()
            self.update_results_panel_error(error)
            print("Greška:", error)

    def check_criteria(self, t, y):
        y_final = y[-1]

        if abs(y_final) < 1e-12:
            return np.inf, np.inf

        y_peak = np.max(y)

        Mp_real = max(0.0, (y_peak - y_final) / abs(y_final))

        tolerance = 0.02 * abs(y_final)

        outside_indices = np.where(np.abs(y - y_final) > tolerance)[0]

        if len(outside_indices) == 0:
            Ts_real = 0.0
        else:
            last_outside = outside_indices[-1]

            if last_outside >= len(t) - 1:
                Ts_real = np.inf
            else:
                Ts_real = t[last_outside + 1]

        return Mp_real, Ts_real

    def response_is_valid(self, y, u):
        if not np.all(np.isfinite(y)):
            return False, "Closed-loop response contains NaN or infinite values."

        if not np.all(np.isfinite(u)):
            return False, "Control signal contains NaN or infinite values."

        max_y = np.nanmax(np.abs(y))
        max_u = np.nanmax(np.abs(u))

        if max_y > 100.0:
            return False, (
                "Closed-loop response is too large. "
                "Try smaller controller gains."
            )

        if max_u > 1e6:
            return False, (
                "Control signal is too large. "
                "Try smaller controller gains."
            )

        return True, ""

    def plot_closed_loop(self, t, y, Ts_target, Mp_target, Mp_real, Ts_real, r_ref):
        ax = self.closed_ax
        ax.clear()

        ax.plot(t, y, linewidth=2, label="Closed-loop response")
        ax.axhline(r_ref, linestyle="--", linewidth=1, label="Reference")

        y_final = y[-1]

        ax.axhline(y_final, linestyle=":", linewidth=1, label="Final value")
        ax.axhline(1.02 * y_final, linestyle=":", linewidth=1, label="2% band")
        ax.axhline(0.98 * y_final, linestyle=":", linewidth=1)

        ax.set_title(
            f"Closed-loop Step Response | Ts < {Ts_target:.2f} s, "
            f"Mp < {Mp_target * 100:.1f}%"
        )
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Ball position r [m]")
        ax.grid(True)
        ax.legend()

        self.closed_fig.tight_layout()
        self.closed_canvas.draw()

    def plot_open_loop(self, t, y, k):
        ax = self.open_ax
        ax.clear()

        ax.plot(t, y, linewidth=2)

        ax.set_title(f"Open-loop Step Response of Plant P(s) = k / s², k = {k:.4f}")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Ball position r [m]")
        ax.grid(True)

        self.open_fig.tight_layout()
        self.open_canvas.draw()

    def plot_pz_map(self, system):
        ax = self.pz_ax
        ax.clear()

        poles = np.asarray(get_poles(system))
        zeros = np.asarray(get_zeros(system))

        if len(poles) > 0:
            ax.plot(
                np.real(poles),
                np.imag(poles),
                "x",
                markersize=10,
                label="Poles",
            )

        if len(zeros) > 0:
            ax.plot(
                np.real(zeros),
                np.imag(zeros),
                "o",
                markersize=8,
                fillstyle="none",
                label="Zeros",
            )

        ax.axhline(0, linewidth=1)
        ax.axvline(0, linewidth=1)

        ax.set_title("Closed-loop Pole-Zero Map")
        ax.set_xlabel("Real axis")
        ax.set_ylabel("Imaginary axis")
        ax.grid(True)

        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend()

        self.pz_fig.tight_layout()
        self.pz_canvas.draw()

    def plot_control_signal(self, t, u):
        ax = self.control_ax
        ax.clear()

        ax.plot(t, u, linewidth=2)

        ax.set_title("Control Signal u(t)")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("u(t)")
        ax.grid(True)

        self.control_fig.tight_layout()
        self.control_canvas.draw()

    def draw_static_animation(self):
        self.draw_animation_frame(r=0.0, u=0.0)

    def start_animation(self, t, y, u):
        self.animation_timer.stop()

        self.anim_t = np.asarray(t).squeeze()
        self.anim_y = np.asarray(y).squeeze()
        self.anim_u = np.asarray(u).squeeze()

        self.anim_index = 0
        self.anim_step = max(1, len(self.anim_t) // 250)

        max_u = np.nanmax(np.abs(self.anim_u))

        if np.isfinite(max_u) and max_u > 1e-9:
            self.anim_u_scale = max_u
        else:
            self.anim_u_scale = 1.0

        self.animation_timer.start()

    def update_animation(self):
        if self.anim_y is None or self.anim_u is None:
            return

        if self.anim_index >= len(self.anim_y):
            self.anim_index = len(self.anim_y) - 1
            self.animation_timer.stop()

        r = float(self.anim_y[self.anim_index])

        if self.anim_index < len(self.anim_u):
            u = float(self.anim_u[self.anim_index])
        else:
            u = 0.0

        self.draw_animation_frame(r, u)

        self.anim_index += self.anim_step

    def draw_animation_frame(self, r, u):
        ax = self.anim_ax
        ax.clear()

        physical_beam_length = float(self.L_input.value())

        if physical_beam_length > 0.0:
            beam_length = physical_beam_length
        else:
            beam_length = 1.0

        visual_scale = max(1.0, beam_length)
        r_display = np.clip(r, -beam_length / 2.0, beam_length / 2.0)

        if not np.isfinite(u):
            u = 0.0

        if not np.isfinite(self.anim_u_scale) or self.anim_u_scale <= 1e-9:
            self.anim_u_scale = 1.0

        max_angle = 0.25
        theta = max_angle * np.tanh(u / self.anim_u_scale)

        c = np.cos(theta)
        s = np.sin(theta)

        def rotate_points(x_values, y_values):
            x_values = np.asarray(x_values)
            y_values = np.asarray(y_values)

            x_rot = x_values * c - y_values * s
            y_rot = x_values * s + y_values * c

            return x_rot, y_rot

        beam_thickness = 0.045 * visual_scale
        ball_radius = 0.075 * visual_scale

        x_left = -beam_length / 2.0
        x_right = beam_length / 2.0

        ground_y = -0.35 * visual_scale
        base_half_width = 0.60 * visual_scale
        support_half_width = 0.10 * visual_scale

        ax.plot(
            [-base_half_width, base_half_width],
            [ground_y, ground_y],
            linewidth=5,
            color="#4f81bd",
            solid_capstyle="butt",
            zorder=1,
        )

        support = Polygon(
            [
                [0.0, -0.01 * visual_scale],
                [-support_half_width, ground_y],
                [support_half_width, ground_y],
            ],
            closed=True,
            facecolor="#c9c2aa",
            edgecolor="#555555",
            linewidth=1.5,
            zorder=2,
        )
        ax.add_patch(support)

        pivot = Circle(
            (0.0, 0.0),
            0.018 * visual_scale,
            facecolor="#555555",
            edgecolor="#222222",
            linewidth=1.0,
            zorder=5,
        )
        ax.add_patch(pivot)

        beam_x_local = np.array([x_left, x_right, x_right, x_left])
        beam_y_local = np.array(
            [
                -beam_thickness / 2.0,
                -beam_thickness / 2.0,
                beam_thickness / 2.0,
                beam_thickness / 2.0,
            ]
        )

        beam_x_rot, beam_y_rot = rotate_points(beam_x_local, beam_y_local)

        beam = Polygon(
            np.column_stack([beam_x_rot, beam_y_rot]),
            closed=True,
            facecolor="#b9b39d",
            edgecolor="#222222",
            linewidth=1.5,
            zorder=3,
        )
        ax.add_patch(beam)

        top_x_rot, top_y_rot = rotate_points(
            [x_left, x_right],
            [beam_thickness / 2.0, beam_thickness / 2.0],
        )

        ax.plot(
            top_x_rot,
            top_y_rot,
            linewidth=2,
            color="#555555",
            zorder=4,
        )

        ball_local_x = r_display
        ball_local_y = beam_thickness / 2.0 + ball_radius

        ball_x_arr, ball_y_arr = rotate_points([ball_local_x], [ball_local_y])
        ball_x = float(ball_x_arr[0])
        ball_y = float(ball_y_arr[0])

        ball = Circle(
            (ball_x, ball_y),
            ball_radius,
            facecolor="#d9d9d9",
            edgecolor="#222222",
            linewidth=1.5,
            zorder=6,
        )
        ax.add_patch(ball)

        highlight = Circle(
            (
                ball_x - 0.025 * visual_scale,
                ball_y + 0.025 * visual_scale,
            ),
            0.030 * visual_scale,
            facecolor="white",
            edgecolor="none",
            alpha=0.55,
            zorder=7,
        )
        ax.add_patch(highlight)

        r_ref = float(self.rRef_input.value())
        r_ref_display = np.clip(r_ref, -beam_length / 2.0, beam_length / 2.0)

        ref_x_arr, ref_y_arr = rotate_points(
            [r_ref_display],
            [beam_thickness / 2.0 + 0.015 * visual_scale],
        )

        ax.plot(
            ref_x_arr,
            ref_y_arr,
            marker="|",
            markersize=18,
            markeredgewidth=2,
            color="#2e7d32",
            zorder=8,
        )

        if abs(theta) > 1e-4:
            arc_radius = 0.23 * visual_scale
            arc_angles = np.linspace(0.0, theta, 40)

            arc_x = arc_radius * np.cos(arc_angles)
            arc_y = arc_radius * np.sin(arc_angles)

            ax.plot(
                arc_x,
                arc_y,
                linewidth=2,
                color="#f2c14e",
                zorder=8,
            )

            if len(arc_x) >= 2:
                ax.annotate(
                    "",
                    xy=(arc_x[-1], arc_y[-1]),
                    xytext=(arc_x[-2], arc_y[-2]),
                    arrowprops=dict(
                        arrowstyle="->",
                        color="#f2c14e",
                        linewidth=2,
                    ),
                    zorder=9,
                )

            theta_text_angle = theta / 2.0
            ax.text(
                0.31 * visual_scale * np.cos(theta_text_angle),
                0.31 * visual_scale * np.sin(theta_text_angle),
                r"$\theta$",
                fontsize=16,
                fontweight="bold",
                color="#222222",
                zorder=9,
            )

        info_text = (
            f"r = {r_display:.3f} m from center    "
            f"r_ref = {float(self.rRef_input.value()):.3f} m"
        )

        ax.text(
            0.5,
            0.03,
            info_text,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
            color="#222222",
        )

        margin_x = 0.18 * visual_scale
        margin_top = 0.35 * visual_scale

        ax.set_xlim(
            -beam_length / 2.0 - margin_x,
            beam_length / 2.0 + margin_x,
        )
        ax.set_ylim(
            ground_y - 0.08 * visual_scale,
            margin_top,
        )

        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        ax.set_title("Ball & Beam Animation", fontsize=12)

        self.anim_fig.subplots_adjust(
            left=0.02,
            right=0.98,
            top=0.90,
            bottom=0.08,
        )

        self.anim_canvas.draw()


if __name__ == "__main__":
    app = QApplication(sys.argv)

    try:
        window = MainWindow()
        window.show()
        sys.exit(app.exec_())

    except Exception as error:
        QMessageBox.critical(
            None,
            "Greška pri pokretanju",
            str(error),
        )
        print("Greška pri pokretanju:", error)
        sys.exit(1)
