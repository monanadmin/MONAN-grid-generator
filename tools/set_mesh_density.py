#!/usr/bin/env python3
"""
Set meshDensity and nominalMinDc in an existing MPAS/MONAN mesh, in place.

Meshes made by mpas_tools (and so by this generator before this fix) have
meshDensity = 1 in every cell. MONAN takes the local grid spacing as
config_len_disp / meshDensity**0.25, so on a variable-resolution mesh every
cell is treated as one of the finest: the horizontal diffusion and the
scale-aware physics are mis-scaled in the coarse part. Uniform meshes are not
affected. See sources/.../vtxmpasmeshes/mesh_density.py.

Usage (inside the monan-grid conda env):
    python3 tools/set_mesh_density.py grids/<name>.region/<name>.region.grid.nc
    python3 tools/set_mesh_density.py mesh.grid.nc --input_file my_mesh.txt
    python3 tools/set_mesh_density.py mesh.grid.nc --dry_run

Spacing used:
  - default: measured from the mesh (mean distance to the neighbouring cell
    centres, smoothed once over the neighbours) - works for any mesh, also
    those with no cell-width map;
  - --input_file: the generator's own route - its cell-width map, injected with
    mpas_tools.ocean.inject_spherical_meshDensity (exactly what create_mesh.bash
    now does), plus nominalMinDc.

Only meshDensity and nominalMinDc are rewritten; nothing else in the file
changes, and the graph/partition files stay valid. Fix the grid file BEFORE
running init_atmosphere: static.nc / init.nc copy meshDensity from it (if you
already have them, run this on them too, or re-run init_atmosphere).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'sources' / 'CGFD-USP-Create-Mesh' / 'vtx-mpas-meshes'))

import netCDF4  # noqa: E402
from vtxmpasmeshes import mesh_density as md  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description='Set meshDensity/nominalMinDc of an MPAS mesh.')
    ap.add_argument('mesh', help='MPAS mesh file (.grid.nc, .static.nc, .init.nc)')
    ap.add_argument('--input_file', help='mesh input file of this generator: use the requested '
                    'resolution map instead of the measured spacing')
    ap.add_argument('--dry_run', action='store_true', help='show what would be written; change nothing')
    args = ap.parse_args(argv)

    mesh = Path(args.mesh)
    if not mesh.is_file():
        sys.exit(f'ERROR: not found: {mesh}')

    if args.input_file:
        return from_input_file(mesh, args.input_file, args.dry_run)

    with netCDF4.Dataset(mesh) as nc:
        nc.set_auto_mask(False)
        radius = float(getattr(nc, 'sphere_radius', 1.0))
        old = nc.variables['meshDensity'][:] if 'meshDensity' in nc.variables else None
        spacing, uniform = md.regularise_measured(md.measured_spacing(nc))
        source = 'measured cell spacing' + (' (uniform mesh: median used)' if uniform else '')

    h_km = md.file_units_to_km(spacing, radius)
    rho = md.density_from_spacing(spacing)
    print(f'Mesh:          {mesh}')
    print(f'Spacing from:  {source}: {h_km.min():.4g} - {h_km.max():.4g} km')
    if old is not None:
        print(f'meshDensity:   now {old.min():.4g} - {old.max():.4g}')
    print(f'               new {rho.min():.4g} - {rho.max():.4g}')
    print(f'nominalMinDc:  {h_km.min():.4g} km  (= config_len_disp {1000 * h_km.min():.0f} m)')
    if h_km.max() == h_km.min():
        print('Note: uniform mesh - meshDensity = 1 is right; this only adds nominalMinDc.')

    if args.dry_run:
        print('\nDry run: nothing written.')
        return 0
    md.write_density(str(mesh), spacing)
    print('\nWritten. In the MONAN namelist you can now leave config_len_disp unset '
          '(it is taken from nominalMinDc), or set it to the value above.')
    return 0


def from_input_file(mesh, input_file, dry_run):
    """The generator's route: its cell-width map + mpas_tools injection + nominalMinDc."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_mesh import read_input_file
    from vtxmpasmeshes.mesh_config import resolve
    p, _ = resolve(read_input_file(input_file))
    if dry_run:
        print(f'Would inject meshDensity into {mesh} from the map of {input_file} (dry run).')
        return 0
    from vtxmpasmeshes.mesh_generator import inject_density, variable_resolution_latlonmap
    inject_density(str(mesh), variable_resolution_latlonmap(p))
    with netCDF4.Dataset(mesh) as nc:
        rho = nc.variables['meshDensity'][:]
    print(f'meshDensity now {rho.min():.4g} - {rho.max():.4g}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
