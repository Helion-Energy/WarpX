#!/usr/bin/env python3
#
# --- Exact velocity coincidence thinning and the weight cap.
# --- One resampling of fixed particles (no push, no deposition) in a periodic
# --- box. Three species hold the same particles:
# ---   exact:    resampling_algorithm_exact
# ---   exactcap: resampling_algorithm_exact + resampling_max_weight_fraction
# ---   plaincap: plain merging + resampling_max_weight_fraction
# --- Cell A holds one velocity cluster of 40 particles, cell B eight clusters
# --- of 4, cell C a cluster of 10 (below resampling_min_ppc). Weights are
# --- log-uniform over a factor 30, so the cap splits particles.
# --- Checks, per cell and species: weight, momentum and kinetic energy are
# --- kept; the exact species keep the cell's 8 node charges (linear shape);
# --- the capped species have no particle above the cap; cell C is untouched;
# --- particle ids stay unique.

import numpy as np

from pywarpx import particle_containers, picmi

constants = picmi.constants

nc = 4
dx = 1.0e-3
min_ppc = 20
max_fraction = 1.0 / 15.0
n_theta, n_phi, delta_ur = 8, 4, 1.0e7
speed = 5.0e5  # well inside the first |u| shell
cells = {"A": (1, 1, 1), "B": (2, 1, 3), "C": (0, 3, 2)}

##########################
# particles
##########################

rng = np.random.default_rng(20261207)


def velocity_bin(ux, uy, uz):
    """WarpX's spherical velocity bin (VelocityBinCalculator)."""
    u = np.sqrt(ux**2 + uy**2 + uz**2)
    ii = ((np.arctan2(uy, ux) + np.pi) / (2 * np.pi / n_theta)).astype(int)
    jj = (np.arccos(uz / u) / (np.pi / n_phi)).astype(int)
    kk = (u / delta_ur).astype(int)
    return ii + jj * n_theta + kk * n_theta * n_phi


def cluster(cell, n, ii, jj):
    """n particles in cell, in velocity bin (ii, jj), spread 3 % in u."""
    theta = (ii + 0.5) * 2 * np.pi / n_theta - np.pi
    phi = (jj + 0.5) * np.pi / n_phi
    u0 = speed * np.array(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    )
    u = u0 + 0.03 * speed * rng.standard_normal((n, 3))
    assert np.all(velocity_bin(*u.T) == ii + jj * n_theta)
    pos = (np.array(cell) + rng.uniform(0.02, 0.98, (n, 3))) * dx
    w = 1.0e5 * np.exp(rng.uniform(0.0, np.log(30.0), n))
    return np.column_stack([pos, u, w])


parts = np.vstack(
    [cluster(cells["A"], 40, 1, 1)]
    + [cluster(cells["B"], 4, ii, 2) for ii in range(n_theta)]
    + [cluster(cells["C"], 10, 3, 1)]
)

##########################
# simulation
##########################

grid = picmi.Cartesian3DGrid(
    number_of_cells=[nc, nc, nc],
    lower_bound=[0.0, 0.0, 0.0],
    upper_bound=[nc * dx] * 3,
    lower_boundary_conditions=["periodic"] * 3,
    upper_boundary_conditions=["periodic"] * 3,
    lower_boundary_conditions_particles=["periodic"] * 3,
    upper_boundary_conditions_particles=["periodic"] * 3,
    warpx_max_grid_size=nc,
)
solver = picmi.ElectromagneticSolver(grid=grid, method="Yee", cfl=0.5)

options = {
    "exact": dict(warpx_resampling_algorithm_exact=1),
    "exactcap": dict(
        warpx_resampling_algorithm_exact=1,
        warpx_resampling_max_weight_fraction=max_fraction,
    ),
    "plaincap": dict(warpx_resampling_max_weight_fraction=max_fraction),
}
species = {
    name: picmi.Species(
        particle_type="electron",
        name=name,
        warpx_do_not_push=1,
        warpx_do_not_deposit=1,
        warpx_do_resampling=True,
        warpx_resampling_algorithm="velocity_coincidence_thinning",
        warpx_resampling_algorithm_delta_ur=delta_ur,
        warpx_resampling_algorithm_n_theta=n_theta,
        warpx_resampling_algorithm_n_phi=n_phi,
        warpx_resampling_min_ppc=min_ppc,
        warpx_resampling_trigger_intervals=1,
        **kw,
    )
    for name, kw in options.items()
}

sim = picmi.Simulation(solver=solver, max_steps=1, verbose=1, particle_shape=1)
for s in species.values():
    sim.add_species(s, layout=None)

sim.initialize_inputs()
sim.initialize_warpx()

wrappers = {
    name: particle_containers.ParticleContainerWrapper(name) for name in species
}
for w in wrappers.values():
    w.add_particles(
        x=np.ascontiguousarray(parts[:, 0]),
        y=np.ascontiguousarray(parts[:, 1]),
        z=np.ascontiguousarray(parts[:, 2]),
        ux=np.ascontiguousarray(parts[:, 3]),
        uy=np.ascontiguousarray(parts[:, 4]),
        uz=np.ascontiguousarray(parts[:, 5]),
        w=np.ascontiguousarray(parts[:, 6]),
    )


def state(name):
    """Columns x, y, z, ux, uy, uz, w, id, cpu of all particles."""
    wr = wrappers[name]
    cols = [
        wr.get_particle_x,
        wr.get_particle_y,
        wr.get_particle_z,
        wr.get_particle_ux,
        wr.get_particle_uy,
        wr.get_particle_uz,
        wr.get_particle_weight,
        wr.get_particle_id,
        wr.get_particle_cpu,
    ]
    return np.column_stack(
        [np.concatenate(f(copy_to_host=True)).astype(float) for f in cols]
    )


before = {name: state(name) for name in species}
sim.step(1)
after = {name: state(name) for name in species}

##########################
# checks
##########################


def in_cell(s, cell):
    return np.all(np.floor(s[:, :3] / dx).astype(int) == cell, axis=1)


def node_charges(s, cell):
    """Weights on the cell's 8 nodes under linear (CIC) deposition."""
    f = s[:, :3] / dx - np.array(cell)
    q = []
    for wx in (1 - f[:, 0], f[:, 0]):
        for wy in (1 - f[:, 1], f[:, 1]):
            for wz in (1 - f[:, 2], f[:, 2]):
                q.append(np.sum(s[:, 6] * wx * wy * wz))
    return np.array(q)


def kinetic(s):
    u2 = np.sum(s[:, 3:6] ** 2, axis=1)
    gamma = np.sqrt(1.0 + u2 / constants.c**2)
    return constants.m_e * u2 / (1.0 + gamma)


tol = 1e-12
for name in species:
    s0, s1 = before[name], after[name]
    print(f"{name}: {len(s0)} -> {len(s1)} particles")
    assert len(np.unique(s1[:, 7:9], axis=0)) == len(s1), "duplicate ids"
    for label, cell in cells.items():
        a, b = s0[in_cell(s0, cell)], s1[in_cell(s1, cell)]
        W = a[:, 6].sum()
        dW = abs(b[:, 6].sum() - W) / W
        dP = np.abs((b[:, 3:6] * b[:, 6:7]).sum(0) - (a[:, 3:6] * a[:, 6:7]).sum(0))
        dP = dP.max() / (a[:, 6] * np.sqrt((a[:, 3:6] ** 2).sum(1))).sum()
        K = (a[:, 6] * kinetic(a)).sum()
        dK = abs((b[:, 6] * kinetic(b)).sum() - K) / K
        dq = np.abs(node_charges(b, cell) - node_charges(a, cell)).max() / W
        print(
            f"  cell {label}: {len(a)} -> {len(b)}, max w / W"
            f" {b[:, 6].max() / W:.4f}, dW {dW:.1e}, dP {dP:.1e},"
            f" dK {dK:.1e}, node charges {dq:.1e}"
        )
        assert dW < tol and dP < tol and dK < tol, (name, label)
        if name.startswith("exact"):
            assert dq < tol, (name, label)
        if label == "C":
            order0, order1 = np.argsort(a[:, 7]), np.argsort(b[:, 7])
            assert np.array_equal(a[order0], b[order1]), (name, "cell C changed")
            continue
        assert len(np.setdiff1d(a[:, 7], b[:, 7])) > 0, (name, label, "no merge")
        if name.endswith("cap"):
            assert b[:, 6].max() <= max_fraction * W * (1 + tol), (name, label)
    if name.endswith("cap"):
        assert len(np.setdiff1d(s1[:, 7], s0[:, 7])) > 0, (name, "no split")
