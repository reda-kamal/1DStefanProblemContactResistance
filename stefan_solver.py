from dataclasses import dataclass
from typing import Dict, List, Tuple

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "NumPy is required to run this solver. Please install it with 'pip install numpy'."
    ) from exc

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "Matplotlib is required to generate plots. Install it with 'pip install matplotlib'."
    ) from exc


@dataclass
class Material:
    name: str
    conductivity: float  # W/(m K)
    density: float       # kg/m^3
    heat_capacity: float  # J/(kg K)
    latent_heat: float = 0.0  # J/kg, only needed for the newly formed solid
    melting_temperature: float = None  # K

    @property
    def diffusivity(self) -> float:
        return self.conductivity / (self.density * self.heat_capacity)


def solve_tridiagonal(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Solve a tri-diagonal system with the Thomas algorithm."""
    n = len(b)
    ac, bc, cc, dc = map(np.array, (a.copy(), b.copy(), c.copy(), d.copy()))
    for i in range(1, n):
        mc = ac[i] / bc[i - 1]
        bc[i] = bc[i] - mc * cc[i - 1]
        dc[i] = dc[i] - mc * dc[i - 1]
    x = np.zeros(n)
    x[-1] = dc[-1] / bc[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (dc[i] - cc[i] * x[i + 1]) / bc[i]
    return x


class StefanProblem:
    def __init__(
        self,
        substrate: Material,
        solid: Material,
        liquid: Material,
        substrate_temperature: float,
        liquid_temperature: float,
        liquid_initial_temperature: float,
        substrate_initial_temperature: float,
        contact_resistance: float,
        substrate_length: float,
        liquid_length: float,
        initial_solid_thickness: float,
        n_substrate: int = 80,
        n_solid: int = 60,
        n_liquid: int = 60,
        dt: float = 0.05,
        t_final: float = 60.0,
        target_times: List[float] = None,
    ) -> None:
        self.substrate = substrate
        self.solid = solid
        self.liquid = liquid
        self.T_left = substrate_temperature
        self.T_right = liquid_temperature
        self.T_liquid_initial = liquid_initial_temperature
        self.T_substrate_initial = substrate_initial_temperature
        self.contact_resistance = contact_resistance
        self.L_substrate = substrate_length
        self.L_liquid_total = liquid_length
        self.n_sub = n_substrate
        self.n_solid = n_solid
        self.n_liquid = n_liquid
        self.dt = dt
        self.t_final = t_final
        self.target_times = sorted(target_times or [])
        self.min_solid_thickness = max(initial_solid_thickness, 1e-6)
        self.initial_solid_thickness = max(initial_solid_thickness, self.min_solid_thickness)

    def _substrate_step(self, T_prev: np.ndarray, T_solid_surface: float, dx: float) -> np.ndarray:
        k = self.substrate.conductivity
        alpha = self.substrate.diffusivity
        r = alpha * self.dt / (dx ** 2)
        if self.contact_resistance <= 0.0:
            h_contact = 1e12  # effectively perfect contact
        else:
            h_contact = 1.0 / self.contact_resistance
        beta = h_contact * dx / k

        n = len(T_prev)
        a = np.zeros(n)
        b = np.zeros(n)
        c = np.zeros(n)
        d = np.zeros(n)

        # Dirichlet at the far left boundary
        b[0] = 1.0
        d[0] = self.T_left

        for i in range(1, n - 1):
            a[i] = -r
            b[i] = 1 + 2 * r
            c[i] = -r
            d[i] = T_prev[i]

        # Robin/contact boundary at the interface node
        a[-1] = -r
        b[-1] = 1 + r * (1 + beta)
        c[-1] = 0.0
        d[-1] = T_prev[-1] + r * beta * T_solid_surface

        return solve_tridiagonal(a, b, c, d)

    def _solid_step(self, T_prev: np.ndarray, flux_left: float, dx: float) -> Tuple[np.ndarray, float]:
        k = self.solid.conductivity
        alpha = self.solid.diffusivity
        rho_cp = self.solid.density * self.solid.heat_capacity
        r = alpha * self.dt / (dx ** 2)
        n = len(T_prev)

        a = np.zeros(n)
        b = np.zeros(n)
        c = np.zeros(n)
        d = np.zeros(n)

        # Neumann (specified flux) at x=0
        b[0] = 1 + r
        c[0] = -r
        d[0] = T_prev[0] + self.dt * flux_left / (rho_cp * dx)

        for i in range(1, n - 1):
            a[i] = -r
            b[i] = 1 + 2 * r
            c[i] = -r
            d[i] = T_prev[i]

        # Dirichlet at the phase-change interface (melting temperature)
        a[-1] = 0.0
        b[-1] = 1.0
        c[-1] = 0.0
        d[-1] = self.solid.melting_temperature

        T_new = solve_tridiagonal(a, b, c, d)
        # Heat flux evaluated from the updated temperatures
        flux = -k * (T_new[1] - T_new[0]) / dx
        return T_new, flux

    def _liquid_step(self, T_prev: np.ndarray, dx: float) -> np.ndarray:
        alpha = self.liquid.diffusivity
        r = alpha * self.dt / (dx ** 2)
        n = len(T_prev)

        a = np.zeros(n)
        b = np.zeros(n)
        c = np.zeros(n)
        d = np.zeros(n)

        # Dirichlet at the solid-liquid interface
        b[0] = 1.0
        d[0] = self.solid.melting_temperature

        for i in range(1, n - 1):
            a[i] = -r
            b[i] = 1 + 2 * r
            c[i] = -r
            d[i] = T_prev[i]

        # Dirichlet at the right boundary
        a[-1] = 0.0
        b[-1] = 1.0
        c[-1] = 0.0
        d[-1] = self.T_right

        return solve_tridiagonal(a, b, c, d)

    def solve(self) -> Dict[str, np.ndarray]:
        times = [0.0]
        q_history = []
        s_history = [self.initial_solid_thickness]
        stored_profiles: Dict[float, Dict[str, np.ndarray]] = {}

        dx_sub = self.L_substrate / (self.n_sub - 1)
        x_sub = np.linspace(-self.L_substrate, 0.0, self.n_sub)
        T_sub = np.full(self.n_sub, self.T_substrate_initial)

        s_current = self.initial_solid_thickness
        T_solid = np.full(self.n_solid, self.solid.melting_temperature)

        liquid_length = max(self.L_liquid_total - s_current, 1e-6)
        dx_liq = liquid_length / (self.n_liquid - 1)
        x_liq = np.linspace(s_current, s_current + liquid_length, self.n_liquid)
        T_liq = np.full(self.n_liquid, self.T_liquid_initial)
        T_liq[0] = self.solid.melting_temperature
        T_liq[-1] = self.T_right

        target_index = 0
        t = 0.0
        while t < self.t_final:
            T_sub_prev = T_sub.copy()
            T_solid_prev = T_solid.copy()
            T_liq_prev = T_liq.copy()
            s_prev = s_current
            liquid_length_prev = max(self.L_liquid_total - s_prev, 1e-9)
            dx_solid_prev = max(s_prev, self.min_solid_thickness) / (self.n_solid - 1)
            dx_liq_prev = max(liquid_length_prev, 1e-9) / (self.n_liquid - 1)

            # Fixed-point iteration for contact resistance coupling
            T_surface_guess = T_solid_prev[0]
            T_sub_candidate = None
            T_solid_candidate = None
            for _ in range(100):
                T_sub_candidate = self._substrate_step(T_sub_prev, T_surface_guess, dx_sub)
                T_sub_surface = T_sub_candidate[-1]
                if self.contact_resistance <= 0.0:
                    flux_contact = -self.substrate.conductivity * (
                        T_sub_candidate[-1] - T_sub_candidate[-2]
                    ) / dx_sub
                else:
                    flux_contact = (T_sub_surface - T_surface_guess) / self.contact_resistance
                T_solid_candidate, _ = self._solid_step(T_solid_prev, flux_contact, dx_solid_prev)
                T_surface_new = T_solid_candidate[0]
                if abs(T_surface_new - T_surface_guess) < 1e-6:
                    break
                T_surface_guess = 0.5 * (T_surface_guess + T_surface_new)
            else:
                T_surface_guess = T_solid_candidate[0]

            T_sub = T_sub_candidate
            T_solid = T_solid_candidate
            q_substrate = -self.substrate.conductivity * (T_sub[-1] - T_sub[-2]) / dx_sub

            T_liq = self._liquid_step(T_liq_prev, dx_liq_prev)

            grad_solid = (self.solid.melting_temperature - T_solid[-2]) / dx_solid_prev if self.n_solid > 1 else 0.0
            grad_liq = (T_liq[1] - self.solid.melting_temperature) / dx_liq_prev if self.n_liquid > 1 else 0.0
            q_solid_interface = -self.solid.conductivity * grad_solid
            q_liquid_interface = -self.liquid.conductivity * grad_liq

            ds_dt = (q_liquid_interface - q_solid_interface) / (self.solid.density * self.solid.latent_heat)
            s_current = s_prev + self.dt * ds_dt
            s_current = min(max(s_current, self.min_solid_thickness), self.L_liquid_total - 1e-6)

            liquid_length = max(self.L_liquid_total - s_current, 1e-6)

            # Interpolate temperatures onto the new meshes for the next step
            x_solid_prev = np.linspace(0.0, max(s_prev, self.min_solid_thickness), self.n_solid)
            x_solid_new = np.linspace(0.0, max(s_current, self.min_solid_thickness), self.n_solid)
            T_solid = np.interp(x_solid_new, x_solid_prev, T_solid, left=T_solid[0], right=self.solid.melting_temperature)
            T_solid[-1] = self.solid.melting_temperature

            x_liq_prev = np.linspace(0.0, max(liquid_length_prev, 1e-9), self.n_liquid)
            x_liq_new = np.linspace(0.0, liquid_length, self.n_liquid)
            T_liq = np.interp(x_liq_new, x_liq_prev, T_liq, left=self.solid.melting_temperature, right=self.T_right)
            T_liq[0] = self.solid.melting_temperature
            T_liq[-1] = self.T_right
            x_liq = s_current + x_liq_new

            t += self.dt
            times.append(t)
            q_history.append(q_substrate)
            s_history.append(s_current)

            # Store temperature profiles when crossing target times
            while target_index < len(self.target_times) and t >= self.target_times[target_index]:
                profiles = {
                    "x_substrate": x_sub.copy(),
                    "T_substrate": T_sub.copy(),
                    "x_solid": s_current * np.linspace(0.0, 1.0, self.n_solid),
                    "T_solid": T_solid.copy(),
                    "x_liquid": x_liq.copy(),
                    "T_liquid": T_liq.copy(),
                }
                stored_profiles[self.target_times[target_index]] = profiles
                target_index += 1

        return {
            "times": np.array(times),
            "heat_flux": np.array(q_history),
            "interface_position": np.array(s_history),
            "profiles": stored_profiles,
        }


def plot_temperature_profile(result: Dict[str, np.ndarray], target_time: float, title: str) -> None:
    profile = result["profiles"][target_time]
    plt.figure(figsize=(8, 5))
    plt.plot(profile["x_substrate"], profile["T_substrate"], label="Substrate")
    plt.plot(profile["x_solid"], profile["T_solid"], label="New solid")
    plt.plot(profile["x_liquid"], profile["T_liquid"], label="Liquid")
    plt.xlabel("Position (m)")
    plt.ylabel("Temperature (K)")
    plt.title(f"Temperature profile at t = {target_time:.1f} s ({title})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()


def plot_heat_flux(result: Dict[str, np.ndarray], title: str) -> None:
    times = result["times"][1:]
    q = result["heat_flux"]
    plt.figure(figsize=(8, 4))
    plt.plot(times, q)
    plt.xlabel("Time (s)")
    plt.ylabel("Heat flux at substrate (W/m$^2$)")
    plt.title(f"Heat flux history ({title})")
    plt.grid(True)
    plt.tight_layout()


def run_scenarios() -> None:
    # Scenario 1: Supercooled water solidifying on sapphire
    sapphire = Material("Sapphire", conductivity=30.0, density=3980.0, heat_capacity=750.0)
    ice = Material(
        "Ice",
        conductivity=2.2,
        density=917.0,
        heat_capacity=2050.0,
        latent_heat=3.33e5,
        melting_temperature=273.15,
    )
    supercooled_water = Material(
        "Water",
        conductivity=0.6,
        density=1000.0,
        heat_capacity=4180.0,
        melting_temperature=273.15,
    )

    problem1 = StefanProblem(
        substrate=sapphire,
        solid=ice,
        liquid=supercooled_water,
        substrate_temperature=260.0,
        liquid_temperature=273.15,
        liquid_initial_temperature=268.0,
        substrate_initial_temperature=260.0,
        contact_resistance=1e-4,
        substrate_length=0.01,
        liquid_length=0.01,
        initial_solid_thickness=1e-4,
        dt=0.05,
        t_final=60.0,
        target_times=[10.0],
    )
    result1 = problem1.solve()
    plot_temperature_profile(result1, 10.0, "Supercooled water on sapphire")
    plot_heat_flux(result1, "Supercooled water on sapphire")

    # Scenario 2: Tin solidifying on stainless steel
    stainless_steel = Material("Stainless steel", conductivity=16.0, density=8000.0, heat_capacity=500.0)
    solid_tin = Material(
        "Solid tin",
        conductivity=64.0,
        density=7310.0,
        heat_capacity=230.0,
        latent_heat=6.0e4,
        melting_temperature=505.08,
    )
    liquid_tin = Material(
        "Liquid tin",
        conductivity=31.0,
        density=6820.0,
        heat_capacity=260.0,
        melting_temperature=505.08,
    )

    problem2 = StefanProblem(
        substrate=stainless_steel,
        solid=solid_tin,
        liquid=liquid_tin,
        substrate_temperature=450.0,
        liquid_temperature=520.0,
        liquid_initial_temperature=520.0,
        substrate_initial_temperature=450.0,
        contact_resistance=5e-5,
        substrate_length=0.01,
        liquid_length=0.01,
        initial_solid_thickness=1e-4,
        dt=0.05,
        t_final=60.0,
        target_times=[10.0],
    )
    result2 = problem2.solve()
    plot_temperature_profile(result2, 10.0, "Tin on stainless steel")
    plot_heat_flux(result2, "Tin on stainless steel")

    plt.show()


if __name__ == "__main__":
    run_scenarios()
