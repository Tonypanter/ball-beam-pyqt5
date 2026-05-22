"""
additional_controllers.py

Dodatni regulatori za Ball & Beam aplikaciju.

Ova datoteka je odvojena od main.py kako bi GUI kod ostao pregledan.
PT2 Analytic može ostati u postojećem controller_design.py, a ovdje
se nalaze ručni P, PD i PID regulatori.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np
import control as ctrl


@dataclass
class AdditionalControllerRequest:
    """Zahtjev za ručni P/PD/PID regulator."""

    method: str
    Kp: float = 0.0
    Ki: float = 0.0
    Kd: float = 0.0
    N: float = 100.0
    use_prefilter: bool = False
    prefilter_z: float | None = None


@dataclass
class AdditionalControllerResult:
    """Rezultat projektiranja/simulacije dodatnog regulatora.

    Polja su namjerno slična ControllerResult objektu iz controller_design.py
    kako bi main.py kasnije mogao koristiti gotovo istu logiku za crtanje
    odziva, mape polova/nula i upravljačkog signala.
    """

    method: str
    P: Any
    C: Any
    open_loop: Any
    closed_loop: Any
    closed_loop_raw: Any
    U: Any
    k: float

    # Za P/PD/PID ovi parametri nisu prirodno definirani kao kod PT2 metode.
    # Ostavljamo ih kao NaN kako main.py ne bi pucao ako ih pokuša prikazati.
    K: float = np.nan
    zeta: float = np.nan
    wn: float = np.nan
    z: float = np.nan

    info: Dict[str, float | str | bool] = field(default_factory=dict)


def create_ball_beam_plant(params) -> Tuple[Any, float]:
    """Kreira Ball & Beam plant P(s) = k / s^2.

    Očekuje objekt params koji ima atribute:
    m, R, d, L, J i opcionalno g.
    To odgovara BallBeamParams dataclassu iz controller_design.py.
    """

    m = float(params.m)
    R = float(params.R)
    d = float(params.d)
    L = float(params.L)
    J = float(params.J)
    g = float(getattr(params, "g", 9.81))

    if m <= 0.0:
        raise ValueError("Masa m mora biti veća od 0.")
    if R <= 0.0:
        raise ValueError("Radijus kuglice R mora biti veći od 0.")
    if d <= 0.0:
        raise ValueError("Offset poluge d mora biti veći od 0.")
    if L <= 0.0:
        raise ValueError("Duljina grede L mora biti veća od 0.")
    if J <= 0.0:
        raise ValueError("Moment tromosti J mora biti veći od 0.")

    denominator = L * (J / (R**2) + m)

    if abs(denominator) < 1e-15:
        raise ValueError("Nazivnik plant gain izraza je premalen ili jednak nuli.")

    k = (m * g * d) / denominator

    # P(s) = k / s^2
    P = ctrl.TransferFunction([k], [1.0, 0.0, 0.0])

    return P, k


def create_p_controller(Kp: float):
    """P regulator: C(s) = Kp."""

    Kp = float(Kp)

    if Kp < 0.0:
        raise ValueError("Kp mora biti veći ili jednak 0.")

    return ctrl.TransferFunction([Kp], [1.0])


def create_pd_controller(Kp: float, Kd: float, N: float = 100.0):
    """PD regulator s filtrom derivacijskog člana.

    Idealni derivacijski član Kd*s nije proper i može stvarati probleme
    pri računanju upravljačkog signala. Zato se koristi filtrirani oblik:

        C(s) = Kp + Kd * (N*s)/(s + N)

    što je ekvivalentno:

        C(s) = Kp + Kd * s/(s/N + 1)
    """

    Kp = float(Kp)
    Kd = float(Kd)
    N = float(N)

    if Kp < 0.0:
        raise ValueError("Kp mora biti veći ili jednak 0.")
    if Kd < 0.0:
        raise ValueError("Kd mora biti veći ili jednak 0.")
    if N <= 0.0:
        raise ValueError("N mora biti veći od 0.")

    s = ctrl.TransferFunction([1.0, 0.0], [1.0])
    derivative_filtered = Kd * (N * s) / (s + N)

    return Kp + derivative_filtered


def create_pid_controller(Kp: float, Ki: float, Kd: float, N: float = 100.0):
    """PID regulator s filtrom derivacijskog člana.

        C(s) = Kp + Ki/s + Kd * (N*s)/(s + N)
    """

    Kp = float(Kp)
    Ki = float(Ki)
    Kd = float(Kd)
    N = float(N)

    if Kp < 0.0:
        raise ValueError("Kp mora biti veći ili jednak 0.")
    if Ki < 0.0:
        raise ValueError("Ki mora biti veći ili jednak 0.")
    if Kd < 0.0:
        raise ValueError("Kd mora biti veći ili jednak 0.")
    if N <= 0.0:
        raise ValueError("N mora biti veći od 0.")

    s = ctrl.TransferFunction([1.0, 0.0], [1.0])

    proportional = ctrl.TransferFunction([Kp], [1.0])
    integral = Ki / s
    derivative_filtered = Kd * (N * s) / (s + N)

    return proportional + integral + derivative_filtered


def create_controller_from_request(request: AdditionalControllerRequest):
    """Kreira C(s) prema odabranoj metodi."""

    method = request.method.strip().upper()

    if method in ["P", "P CONTROLLER"]:
        return "P", create_p_controller(request.Kp)

    if method in ["PD", "PD CONTROLLER"]:
        return "PD", create_pd_controller(request.Kp, request.Kd, request.N)

    if method in ["PID", "PID CONTROLLER"]:
        return "PID", create_pid_controller(
            request.Kp,
            request.Ki,
            request.Kd,
            request.N,
        )

    raise ValueError(f"Nepoznata dodatna metoda regulatora: {request.method}")


def create_prefilter(prefilter_z: float):
    """Prvi red prefiltera F(s) = z / (s + z)."""

    z = float(prefilter_z)

    if z <= 0.0:
        raise ValueError("prefilter_z mora biti veći od 0.")

    return ctrl.TransferFunction([z], [1.0, z])


def design_additional_controller(params, request: AdditionalControllerRequest):
    """Glavna funkcija za P/PD/PID regulatore.

    Vraća AdditionalControllerResult s istim ključnim signalima koje main.py treba:
    - P: plant
    - C: regulator
    - open_loop: C(s)P(s)
    - closed_loop: feedback C(s)P(s)/(1 + C(s)P(s))
    - U: prijenos od reference do upravljačkog signala
    """

    P, k = create_ball_beam_plant(params)
    method_name, C = create_controller_from_request(request)

    open_loop = C * P
    closed_loop_raw = ctrl.feedback(open_loop, 1)

    if request.use_prefilter:
        if request.prefilter_z is None:
            raise ValueError("Za prefilter treba zadati prefilter_z.")

        F = create_prefilter(request.prefilter_z)
        closed_loop = F * closed_loop_raw
        S = ctrl.feedback(1, open_loop)
        U = C * S * F
    else:
        closed_loop = closed_loop_raw
        S = ctrl.feedback(1, open_loop)
        U = C * S

    info = {
        "controller_type": method_name,
        "Kp": float(request.Kp),
        "Ki": float(request.Ki),
        "Kd": float(request.Kd),
        "N": float(request.N),
        "use_prefilter": bool(request.use_prefilter),
    }

    # Za pregled u results panelu K prikazujemo kao Kp kod P/PD/PID metoda.
    return AdditionalControllerResult(
        method=method_name,
        P=P,
        C=C,
        open_loop=open_loop,
        closed_loop=closed_loop,
        closed_loop_raw=closed_loop_raw,
        U=U,
        k=k,
        K=float(request.Kp),
        info=info,
    )
