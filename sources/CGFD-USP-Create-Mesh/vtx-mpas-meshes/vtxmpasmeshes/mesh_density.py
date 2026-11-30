"""
meshDensity and nominalMinDc for MPAS / MONAN meshes.

The generator writes meshDensity with mpas_tools.ocean.inject_spherical_meshDensity
(same rule as below) and only adds nominalMinDc here. write_density and
measured_spacing are for meshes without a cell-width map (other generators,
meshes built before this fix): tools/set_mesh_density.py.

What the model expects (MONAN-Model 2.0, src/core_atmosphere):
    local cell spacing  dx = config_len_disp / meshDensity**0.25
with meshDensity = 1 at the finest cells and config_len_disp = the spacing
there. If config_len_disp is not set in the namelist, the model takes it from
nominalMinDc in the mesh file ("nominal minimum dcEdge where meshDensity == 1").
dx is used to scale the horizontal diffusion (2D Smagorinsky, 4th-order
hyperdiffusion), the upper absorbing layer, the regional relaxation zone and
the scale-aware physics (convection, PBL, surface layer, cloud fraction,
orographic gravity-wave drag).

mpas_tools.jigsaw_to_netcdf writes meshDensity = 1 everywhere and no
nominalMinDc. That is right for uniform meshes only: on a variable-resolution
mesh the model would treat every cell as one of the finest.

So, for every cell with spacing h (km):
    meshDensity  = (h_min / h)**4          (1 at the finest cells)
    nominalMinDc = h_min, in the units of the file's dcEdge
                   (unit sphere for grid.nc files; MPAS init scales it by
                   sphere_radius together with dcEdge).
"""
import numpy as np
import netCDF4

EARTH_RADIUS_M = 6371229.0      # MPAS sphere_radius for the Earth


def density_from_spacing(h):
    """meshDensity from cell spacing h (any units): (min(h)/h)**4, 1 at the finest cells."""
    h = np.asarray(h, dtype=float)
    if not np.all(np.isfinite(h)) or np.any(h <= 0):
        raise ValueError('cell spacing must be finite and positive')
    return (h.min() / h) ** 4


def km_to_file_units(h_km, sphere_radius):
    """A length in km, in the units of dcEdge of a file with this sphere_radius attribute.

    sphere_radius = 1 (grid.nc from mpas_tools): unit sphere, i.e. h / Earth radius.
    sphere_radius = 6371229 (static.nc, init.nc): metres."""
    return h_km * 1000.0 * float(sphere_radius) / EARTH_RADIUS_M


def file_units_to_km(h, sphere_radius):
    return h * EARTH_RADIUS_M / (1000.0 * float(sphere_radius))


def measured_spacing(nc, smooth=True):
    """Cell spacing from the mesh itself, in the units of dcEdge.

    Spacing of a cell = mean dcEdge over its edges (distance to the neighbouring
    cell centres, as JIGSAW and mesh_checks.cell_size_km define it). With smooth,
    it is then averaged with the neighbours' values once, which removes the
    cell-to-cell scatter of a real mesh but keeps the resolution map."""
    n_edges = nc.variables['nEdgesOnCell'][:]
    eoc = nc.variables['edgesOnCell'][:] - 1
    dc = nc.variables['dcEdge'][:]
    valid = np.arange(eoc.shape[1])[None, :] < n_edges[:, None]
    valid &= eoc >= 0
    h = np.where(valid, dc[eoc.clip(0)], 0.0).sum(1) / np.maximum(valid.sum(1), 1)
    if smooth:
        coc = nc.variables['cellsOnCell'][:] - 1
        nb = valid & (coc >= 0)
        h = (h + np.where(nb, h[coc.clip(0)], 0.0).sum(1)) / (1 + nb.sum(1))
    return h


UNIFORM_SPREAD = 1.1    # measured spacing within this 95th/5th percentile ratio = uniform mesh
FINEST_PERCENTILE = 1   # measured spacing: the finest spacing is taken as this percentile


def regularise_measured(h):
    """Measured spacing ready for density_from_spacing.

    Measured spacing has outliers and scatter, unlike a requested map. A uniform mesh still scatters by a few % from cell to cell; taken literally that
    would give meshDensity ~0.8 in places and a nominalMinDc set by the single
    smallest cell. If the spread is below UNIFORM_SPREAD the mesh is treated as
    uniform: the median spacing everywhere, so meshDensity = 1 exactly."""
    h = np.asarray(h, dtype=float)
    lo, hi = np.percentile(h, [5, 95])
    if hi / lo < UNIFORM_SPREAD:
        return np.full_like(h, np.median(h)), True
    # Robust finest spacing: one odd small cell must not set nominalMinDc, which MONAN
    # also uses on its own (e.g. divergence damping is scaled by config_len_disp alone).
    return np.maximum(h, np.percentile(h, FINEST_PERCENTILE)), False


def write_nominal_min_dc(grid_file, h_min):
    """Write the scalar nominalMinDc (file units, see km_to_file_units) into grid_file, in place.

    mpas_tools.ocean.inject_spherical_meshDensity writes meshDensity but not this;
    MONAN takes config_len_disp from it when the namelist sets 0.0 (scripts_CD-CT does)."""
    with netCDF4.Dataset(grid_file, 'a') as nc:
        if 'nominalMinDc' in nc.variables:
            nmd = nc.variables['nominalMinDc']
        else:
            nmd = nc.createVariable('nominalMinDc', 'f8', ())
        nmd.assignValue(float(h_min))
        nmd.long_name = 'Nominal minimum dcEdge value where meshDensity == 1.0'


def write_density(grid_file, spacing):
    """Write meshDensity (from spacing per cell, file units) and nominalMinDc into grid_file, in place.

    Returns (old meshDensity range, new meshDensity range, nominalMinDc)."""
    spacing = np.asarray(spacing, dtype=float)
    rho = density_from_spacing(spacing)
    h_min = float(spacing.min())
    with netCDF4.Dataset(grid_file, 'a') as nc:
        n_cells = len(nc.dimensions['nCells'])
        if rho.shape != (n_cells,):
            raise ValueError(f'spacing has {rho.size} values, the mesh has {n_cells} cells')
        if 'meshDensity' in nc.variables:
            var = nc.variables['meshDensity']
            old = var[:]
            old = (float(old.min()), float(old.max()))
        else:
            var = nc.createVariable('meshDensity', 'f8', ('nCells',))
            old = None
        var[:] = rho
        var.long_name = 'Mesh density function: (finest spacing / local spacing)**4'
    write_nominal_min_dc(grid_file, h_min)
    return old, (float(rho.min()), float(rho.max())), h_min


def implied_spacing(rho, len_disp):
    """Cell spacing the model will assume: len_disp / meshDensity**0.25."""
    return len_disp / np.asarray(rho, dtype=float) ** 0.25
