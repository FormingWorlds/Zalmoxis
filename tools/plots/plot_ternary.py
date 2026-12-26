from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
from ternary import figure
from tqdm import tqdm

# Run file via command line: python -m zalmoxis.plots.plot_ternary
# Read the environment variable for get_zalmoxis_root()
from zalmoxis import get_zalmoxis_root
from zalmoxis.config import (
    load_material_dictionaries,
    load_solidus_liquidus_functions,
    load_zalmoxis_config,
    validate_config,
)
from zalmoxis.constants import earth_mass, earth_radius
from zalmoxis.solver import main as zalmoxis_main

# Set up logging
logger = logging.getLogger(__name__)


def ternary_config(id_mass, core_frac, mantle_frac, water_frac):
    """
    Validated configuration of a cold planet of iron, MgSiO3 and water at 300 K (Seager et al.
    2007 tables, which hold no temperature). A material without mass gets no layer; the
    second layer of a planet of pure iron is iron too.
    Parameters:
        id_mass (float): Mass of the planet in Earth masses.
        core_frac, mantle_frac, water_frac (float): Mass fractions, with a sum of 1.
    Returns:
        dict: The configuration parameters for zalmoxis.solver.main, without a wall clock.
    """
    total = core_frac + mantle_frac + water_frac
    if not (core_frac > 0 and min(mantle_frac, water_frac) >= 0 and math.isclose(total, 1)):
        raise ValueError(
            f'mass fractions {core_frac}, {mantle_frac}, {water_frac}: need a core, none below 0 and a sum of 1'
        )
    config_params = load_zalmoxis_config(
        os.path.join(get_zalmoxis_root(), 'input', 'default.toml')
    )
    layers = {'core': 'Seager2007:iron'}
    if mantle_frac > 0:
        layers['mantle'] = 'Seager2007:MgSiO3'
    if water_frac > 0:
        layers['ice_layer' if 'mantle' in layers else 'mantle'] = 'Seager2007:H2O'
    layers.setdefault('mantle', layers['core'])
    config_params.update(
        planet_mass=id_mass * earth_mass,
        core_mass_fraction=core_frac,
        # with 2 layers the outer one takes all mass outside the core
        mantle_mass_fraction=mantle_frac if 'ice_layer' in layers else 0.0,
        layer_eos_config=layers,
        temperature_mode='isothermal',
        surface_temperature=300.0,
        wall_timeout=math.inf,
    )
    validate_config(config_params)
    return config_params


def solve_ternary(id_mass, core_frac, mantle_frac, water_frac):
    """Results of zalmoxis.solver.main for the planet of ternary_config."""
    config_params = ternary_config(id_mass, core_frac, mantle_frac, water_frac)
    return zalmoxis_main(
        config_params,
        material_dictionaries=load_material_dictionaries(),
        melting_curves_functions=load_solidus_liquidus_functions(
            config_params['layer_eos_config'],
            mushy_zone_factor=config_params.get('mushy_zone_factor', 1.0),
        ),
        input_dir=os.path.join(get_zalmoxis_root(), 'input'),
    )


def run_zalmoxis_for_ternary(args):
    """
    Solve one composition and log its radius when mass, density and pressure converged.
    Parameters:
        args (tuple): Planet mass [Earth masses], core, mantle and water mass fractions.
    Returns:
        tuple: Core fraction, mantle fraction, water fraction and the converged flag.
    """
    id_mass, core_frac, mantle_frac, water_frac = args
    model_results = solve_ternary(id_mass, core_frac, mantle_frac, water_frac)
    converged = model_results['converged'] and model_results['accepted_on'] == 'strict'

    # Check if model converged before proceeding
    if not converged:
        logger.warning(f'Model did not converge for core: {core_frac}, mantle: {mantle_frac}')
        return core_frac, mantle_frac, water_frac, converged

    # Extract the results from the model output
    radii = model_results['radii']
    total_time = model_results['total_time']
    planet_radius = radii[-1]

    # Log the composition and radius only if converged
    custom_log_file = os.path.join(
        get_zalmoxis_root(), 'output', f'composition_radius_log{id_mass}.txt'
    )
    with open(custom_log_file, 'a') as log:
        log.write(
            f'{core_frac:.4f}\t{mantle_frac:.4f}\t{water_frac:.4f}\t{planet_radius:.4e}\t{total_time:.4e}\n'
        )
    return core_frac, mantle_frac, water_frac, converged


def generate_composition_grid(step=0.05):
    """
    Generates a list of (core_frac, mantle_frac, water_frac) mass fractions with a sum of 1.
    Zalmoxis needs a core, so core_frac starts at ``step``.
    Parameters:
        step (float): Step size for generating fractions; 1 / step is a whole number.
    """
    n = round(1 / step)
    if n < 1 or not math.isclose(n * step, 1):
        raise ValueError(f'1 / step must be a whole number above 0, got step = {step}')
    return [
        (core / n, mantle / n, (n - core - mantle) / n)
        for core in range(1, n + 1)
        for mantle in range(n - core + 1)
    ]


def run_ternary_grid_for_mass(id_mass=None, step=0.05):
    """
    Run zalmoxis for a grid of core and mantle fractions for a given planet mass,
    showing progress with tqdm.
    Parameters:
        id_mass (float): Mass of the planet in Earth masses.
        step (float): Grid resolution for composition fractions (default 0.05).
    Returns:
        list: A list of results from the zalmoxis runs.
    """
    grid = generate_composition_grid(step=step)
    args_list = [(id_mass, *fractions) for fractions in grid]

    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(run_zalmoxis_for_ternary, args) for args in args_list]

        results = []
        for future in tqdm(
            as_completed(futures), total=len(futures), desc=f'Processing mass {id_mass}'
        ):
            result = future.result()
            results.append(result)
    logger.info(f'Completed Zalmoxis runs for {len(args_list)} composition points.')
    return results


def read_results(id_mass=None):
    """
    Reads the results from the log file and returns a list of tuples containing
    (core_fraction, mantle_fraction, water_fraction, radius, total_time).
    Parameters:
        id_mass (float): Mass of the planet in Earth masses.
    Returns:
        list: A list of tuples with the composition and radius data.
    """
    log_path = os.path.join(
        get_zalmoxis_root(), 'output', f'composition_radius_log{id_mass}.txt'
    )
    data = []
    with open(log_path, 'r') as file:
        for line in file:
            try:
                core, mantle, water, radius, total_time = map(float, line.strip().split())
                data.append((core, mantle, water, radius, total_time))
            except ValueError:
                continue  # skip malformed lines
    return data


def plot_ternary(data, id_mass):
    """
    Plot a ternary diagram of (core, mantle, water) mass fractions as percentages.
    Points are coloured by planet radius, normalised to Earth radii (R⊕).
    """

    # Normalise radii to Earth units
    radii_re = [radius / earth_radius for (_, _, _, radius, _) in data]
    rmin, rmax = min(radii_re), max(radii_re)

    # Convert fractions to percentages by multiplying by 100
    points = [(core * 100, water * 100, mantle * 100) for (core, mantle, water, _, _) in data]

    # Colours mapped
    colours = [(r - rmin) / (rmax - rmin) for r in radii_re]
    colour_mapped = [plt.cm.viridis(val) for val in colours]

    # Set scale to 100 (percent scale)
    scale = 100.0
    fig, tax = figure(scale=scale)
    tax.boundary()
    tax.gridlines(color='gray', multiple=5)  # gridlines every 10%

    tax.scatter(points, marker='o', color=colour_mapped, s=24)

    # Mark the special point with an X
    special_point = (40, 45, 15)  # Core=40%, Water=45%, Mantle=15%
    tax.scatter(
        [special_point],
        marker='x',
        color='red',
        s=100,
        linewidths=2,
        label='Special Point (40,45,15)',
    )

    # Axis labels with percent signs
    tax.left_axis_label('Mantle (%)', fontsize=12, offset=0.14)
    tax.right_axis_label('Water (%)', fontsize=12, offset=0.14)
    tax.bottom_axis_label('Core (%)', fontsize=12, offset=0.07)

    # Annotate the apices in percentage
    tax.annotate(
        '100 % Core',
        position=(100, 0, 0),
        fontsize=10,
        xytext=(+5, -25),
        textcoords='offset points',
        horizontalalignment='right',
        verticalalignment='bottom',
    )

    tax.annotate(
        '100 % Water',
        position=(0, 100, 0),
        fontsize=10,
        xytext=(-10, 15),
        textcoords='offset points',
        verticalalignment='bottom',
    )

    tax.annotate(
        '100 % Mantle',
        position=(0, 0, 100),
        fontsize=10,
        xytext=(5, -15),
        textcoords='offset points',
        verticalalignment='top',
    )

    tax.ticks(axis='lbr', multiple=10, linewidth=1, fontsize=8)  # ticks every 10%

    tax.clear_matplotlib_ticks()

    # Colour-bar (in Earth radii)
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=rmin, vmax=rmax))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=tax.get_axes(), orientation='vertical')
    cbar.set_label('Radius (R⊕)')

    plt.tight_layout()
    # plt.show()
    plt.savefig(
        os.path.join(get_zalmoxis_root(), 'output', f'ternary_diagram{id_mass}.png'), dpi=300
    )


def plot_ternary_time(data, id_mass):
    """
    Plot a ternary diagram of (core, mantle, water) mass fractions as percentages.
    Points are coloured by total time taken for the simulation.
    """

    # Extract total time values
    total_times = [total_time for (_, _, _, _, total_time) in data]
    tmin, tmax = min(total_times), max(total_times)

    # Convert fractions to percentages by multiplying by 100
    points = [(core * 100, water * 100, mantle * 100) for (core, mantle, water, _, _) in data]

    # Colours mapped
    colours = [(t - tmin) / (tmax - tmin) for t in total_times]
    colour_mapped = [plt.cm.viridis(val) for val in colours]

    # Set scale to 100 (percent scale)
    scale = 100.0
    fig, tax = figure(scale=scale)
    tax.boundary()
    tax.gridlines(color='gray', multiple=5)  # gridlines every 10%

    tax.scatter(points, marker='o', color=colour_mapped, s=24)

    # Axis labels with percent signs
    tax.left_axis_label('Mantle (%)', fontsize=12, offset=0.14)
    tax.right_axis_label('Water (%)', fontsize=12, offset=0.14)
    tax.bottom_axis_label('Core (%)', fontsize=12, offset=0.07)

    # Annotate the apices in percentage
    tax.annotate(
        '100 % Core',
        position=(100, 0, 0),
        fontsize=10,
        xytext=(+5, -25),
        textcoords='offset points',
        horizontalalignment='right',
        verticalalignment='bottom',
    )

    tax.annotate(
        '100 % Water',
        position=(0, 100, 0),
        fontsize=10,
        xytext=(-10, 15),
        textcoords='offset points',
        verticalalignment='bottom',
    )

    tax.annotate(
        '100 % Mantle',
        position=(0, 0, 100),
        fontsize=10,
        xytext=(5, -15),
        textcoords='offset points',
        verticalalignment='top',
    )

    tax.ticks(axis='lbr', multiple=10, linewidth=1, fontsize=8)  # ticks every 10%

    tax.clear_matplotlib_ticks()

    # Colour-bar (in seconds)
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=tmin, vmax=tmax))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=tax.get_axes(), orientation='vertical')
    cbar.set_label('Total Time (s)')

    plt.tight_layout()
    plt.savefig(
        os.path.join(get_zalmoxis_root(), 'output', f'ternary_diagram_time{id_mass}.png'),
        dpi=300,
    )


def wrapper_ternary(id_mass):
    """Wrapper function to run the ternary grid and plot the results.
    It deletes the composition_radius_log file if it exists, runs the ternary grid for a default planet mass,
    reads the results, and plots the ternary diagrams.
    Parameters:
        id_mass (float): Mass of the planet in Earth masses.
    """
    # Delete composition_radius_log file if it exists
    custom_log_file = os.path.join(
        get_zalmoxis_root(), 'output', f'composition_radius_log{id_mass}.txt'
    )
    if os.path.exists(custom_log_file):
        os.remove(custom_log_file)

    # Run the ternary grid for the specified planet mass
    run_ternary_grid_for_mass(id_mass)

    # Read the results and plot the ternary diagrams
    data = read_results(id_mass)
    plot_ternary(data, id_mass)
    plot_ternary_time(data, id_mass)
