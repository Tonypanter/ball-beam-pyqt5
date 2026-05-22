import numpy as np
import control as ctrl

from dataclasses import dataclass, field


@dataclass
class BallBeamParams:
    m: float = 0.11
    R: float = 0.015
    d: float = 0.03
    L: float = 1.0
    J: float = 9.99e-6
    g: float = 9.81


@dataclass
class ControllerRequest:
    method: str
    Ts: float
    Mp: float
    K_manual: float = 1.0
    N: float = 100.0
    use_prefilter: bool = True


@dataclass
class ControllerResult:
    method: str

    P: object
    C: object
    F: object
    open_loop: object
    closed_loop_raw: object
    closed_loop: object
    U: object

    k: float
    K: float
    z: float
    zeta: float
    wn: float

    info: dict = field(default_factory=dict)


def create_ball_beam_plant(params: BallBeamParams):
    """
    Ball & Beam plant:

        P(s) = k / s^2
    """

    k = (params.m * params.g * params.d) / (
        params.L * (params.J / (params.R ** 2) + params.m)
    )

    P = ctrl.tf([k], [1, 0, 0])

    return P, k


def calculate_zeta_from_overshoot(Mp: float):
    """
    Mp se zadaje kao decimalni broj:
        0.05 = 5%
    """

    if Mp <= 0.0 or Mp >= 1.0:
        raise ValueError("Mp mora biti između 0 i 1. Primjer: 0.05 za 5%.")

    zeta = -np.log(Mp) / np.sqrt(np.pi ** 2 + np.log(Mp) ** 2)

    return zeta


def frequency_response_mag_phase(system, omega):
    """
    Dohvaćanje magnitude, faze i frekvencije bez crtanja grafa.
    """

    try:
        response = ctrl.frequency_response(system, omega)

        if hasattr(response, "magnitude"):
            mag = np.asarray(response.magnitude).squeeze()
            phase = np.asarray(response.phase).squeeze()
            omega_out = np.asarray(response.omega).squeeze()
        else:
            mag, phase, omega_out = response
            mag = np.asarray(mag).squeeze()
            phase = np.asarray(phase).squeeze()
            omega_out = np.asarray(omega_out).squeeze()

    except Exception:
        mag, phase, omega_out = ctrl.bode(system, omega, plot=False)
        mag = np.asarray(mag).squeeze()
        phase = np.asarray(phase).squeeze()
        omega_out = np.asarray(omega_out).squeeze()

    return mag, phase, omega_out


def assemble_controller_result(
    method_name: str,
    P,
    k: float,
    K: float,
    z: float,
    zeta: float,
    wn: float,
    N: float,
    use_prefilter: bool,
    info: dict | None = None,
):
    if info is None:
        info = {}

    s = ctrl.tf([1, 0], [1])
    one = ctrl.tf([1], [1])

    # PD regulator s filtrom
    C = K * (s + z) / (s / N + 1)

    open_loop = C * P

    # Zatvorena petlja bez prefiltera
    closed_loop_raw = ctrl.feedback(open_loop, one)

    # Prefilter reference
    if use_prefilter:
        F = ctrl.tf([z], [1, z])
    else:
        F = one

    # Zatvorena petlja s prefilterom
    closed_loop = F * closed_loop_raw

    # S(s) = 1 / (1 + C(s)P(s))
    S = ctrl.feedback(one, open_loop)

    # U(s) = C(s)S(s)F(s)
    U = C * S * F

    return ControllerResult(
        method=method_name,
        P=P,
        C=C,
        F=F,
        open_loop=open_loop,
        closed_loop_raw=closed_loop_raw,
        closed_loop=closed_loop,
        U=U,
        k=k,
        K=K,
        z=z,
        zeta=zeta,
        wn=wn,
        info=info,
    )


def design_pt2_analytic(params: BallBeamParams, request: ControllerRequest):
    P, k = create_ball_beam_plant(params)

    zeta = calculate_zeta_from_overshoot(request.Mp)
    wn = 4.0 / (zeta * request.Ts)

    z = wn / (2.0 * zeta)
    K = (2.0 * zeta * wn) / k

    info = {
        "description": "PT2 analytic design",
    }

    return assemble_controller_result(
        method_name="PT2 Analytic",
        P=P,
        k=k,
        K=K,
        z=z,
        zeta=zeta,
        wn=wn,
        N=request.N,
        use_prefilter=request.use_prefilter,
        info=info,
    )


def design_bode_ctms(params: BallBeamParams, request: ControllerRequest):
    """
    Bode metoda prema tvojoj CTMS/OAR logici.
    """

    P, k = create_ball_beam_plant(params)

    zeta = calculate_zeta_from_overshoot(request.Mp)
    wn_target = 4.0 / (zeta * request.Ts)

    gamma_deg = 65.0
    target_phase_deg = -180.0 + gamma_deg

    s = ctrl.tf([1, 0], [1])

    z = wn_target

    # Filtrirana verzija zbog simulacije u(t)
    C_base = (s + z) / (s / request.N + 1)

    L0 = C_base * P

    omega_grid = np.logspace(-2, 3, 5000)

    mag, phase, omega = frequency_response_mag_phase(L0, omega_grid)

    phase_deg = np.unwrap(phase) * 180.0 / np.pi

    idx = int(np.argmin(np.abs(phase_deg - target_phase_deg)))

    w_star = float(omega[idx])
    mag_star = float(mag[idx])
    phase_star_deg = float(phase_deg[idx])

    if not np.isfinite(mag_star) or mag_star <= 0.0:
        raise ValueError("Bode metoda nije pronašla valjanu magnitudu.")

    K = 1.0 / mag_star

    info = {
        "description": "Bode CTMS-style design",
        "gamma_deg": gamma_deg,
        "target_phase_deg": target_phase_deg,
        "w_star": w_star,
        "mag_star": mag_star,
        "phase_star_deg": phase_star_deg,
    }

    return assemble_controller_result(
        method_name="Bode CTMS",
        P=P,
        k=k,
        K=K,
        z=z,
        zeta=zeta,
        wn=wn_target,
        N=request.N,
        use_prefilter=request.use_prefilter,
        info=info,
    )


def design_manual_k(params: BallBeamParams, request: ControllerRequest):
    P, k = create_ball_beam_plant(params)

    zeta = calculate_zeta_from_overshoot(request.Mp)
    wn = 4.0 / (zeta * request.Ts)

    z = wn / (2.0 * zeta)
    K = float(request.K_manual)

    info = {
        "description": "Manual K design",
    }

    return assemble_controller_result(
        method_name="Manual K",
        P=P,
        k=k,
        K=K,
        z=z,
        zeta=zeta,
        wn=wn,
        N=request.N,
        use_prefilter=request.use_prefilter,
        info=info,
    )


def design_hurwitz(params: BallBeamParams, request: ControllerRequest):
    P, k = create_ball_beam_plant(params)

    zeta = calculate_zeta_from_overshoot(request.Mp)
    wn = 4.0 / (zeta * request.Ts)

    K = (2.0 * zeta * wn) / k
    z = wn / (2.0 * zeta)

    info = {
        "description": "Hurwitz coefficient matching",
    }

    return assemble_controller_result(
        method_name="Hurwitz",
        P=P,
        k=k,
        K=K,
        z=z,
        zeta=zeta,
        wn=wn,
        N=request.N,
        use_prefilter=request.use_prefilter,
        info=info,
    )


def design_controller(params: BallBeamParams, request: ControllerRequest):
    method = request.method.strip().lower()

    if method in ["pt2 analytic", "pt2", "analytic"]:
        return design_pt2_analytic(params, request)

    if method in ["bode", "bode ctms", "ctms bode"]:
        return design_bode_ctms(params, request)

    if method in ["manual k", "manual"]:
        return design_manual_k(params, request)

    if method in ["hurwitz"]:
        return design_hurwitz(params, request)

    raise ValueError(f"Nepoznata metoda regulatora: {request.method}")