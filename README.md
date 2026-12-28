[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/FormingWorlds/Zalmoxis/blob/main/LICENSE.txt)
[![Docs](https://img.shields.io/github/actions/workflow/status/FormingWorlds/Zalmoxis/docs.yml?branch=main&label=Docs)](https://proteus-framework.org/Zalmoxis/)
[![codecov](https://img.shields.io/codecov/c/github/FormingWorlds/Zalmoxis?label=coverage&logo=codecov)](https://app.codecov.io/gh/FormingWorlds/Zalmoxis)
[![Unit Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/Zalmoxis/CI.yml?branch=main&label=Unit%20Tests)](https://github.com/FormingWorlds/Zalmoxis/actions/workflows/CI.yml)
[![Integration Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/Zalmoxis/nightly.yml?branch=main&label=Integration%20Tests)](https://github.com/FormingWorlds/Zalmoxis/actions/workflows/nightly.yml)

# Zalmoxis

**Interior structure solver for rocky planets and sub-Neptunes.**

Zalmoxis computes self-consistent radial profiles of density, pressure, temperature, gravity, and phase state for differentiated planets from 0.1 to 50 Earth masses. Given a total mass, layer composition, and temperature mode, it iteratively solves the coupled hydrostatic equilibrium equations to determine the planet's radius and internal structure.

<p align="center">
  <img src=".github/example_profile_plot.png" width="85%">
</p>

## Features

- **Multiple EOS families**: [PALEOS](https://github.com/maraattia/PALEOS) unified tables (iron, MgSiO3, H2O), Chabrier H2 for sub-Neptune interiors, Wolf & Bower 2018, Seager 2007, and analytic polytropes
- **Multi-material mixing**: volume-additive harmonic mean with per-component phase-aware suppression
- **H2 miscibility**: binodal suppression models for H2-silicate and H2-H2O phase boundaries
- **H2 in a magma ocean**: dissolved and gaseous H2 of a planet with a given mass of hydrogen, as Python functions
- **Temperature modes**: adiabatic (self-consistent), isothermal, linear, or prescribed profiles
- **Parameter grids**: sweep any combination of input parameters via [TOML grid files](https://proteus-framework.org/Zalmoxis/How-to/usage.html#running-parameter-grids)

## Quick start

```bash
# Install
git clone https://github.com/FormingWorlds/Zalmoxis.git
cd Zalmoxis
pip install -e .

# Download EOS data into $FWL_DATA (linked from data/)
export FWL_DATA=/path/to/fwl_data
bash tools/setup/get_zalmoxis.sh

# Run default config (1 Earth-mass, PALEOS iron + MgSiO3)
python -m zalmoxis -c input/default.toml
```

See the [installation guide](https://proteus-framework.org/Zalmoxis/How-to/installation.html) and [usage guide](https://proteus-framework.org/Zalmoxis/How-to/usage.html) for details.

## Documentation

Full documentation: **[proteus-framework.org/Zalmoxis](https://proteus-framework.org/Zalmoxis/)**

- [Getting started](https://proteus-framework.org/Zalmoxis/getting_started.html)
- [Configuration reference](https://proteus-framework.org/Zalmoxis/How-to/configuration.html)
- [EOS physics](https://proteus-framework.org/Zalmoxis/Explanations/eos_physics.html)
- [Mixing & binodal suppression](https://proteus-framework.org/Zalmoxis/Explanations/binodal.html)
- [API reference](https://proteus-framework.org/Zalmoxis/Reference/api/)

## Part of PROTEUS

Zalmoxis is the interior structure module of the [PROTEUS](https://proteus-framework.org/PROTEUS) framework for coupled atmosphere-interior evolution of rocky planets and sub-Neptunes.

## Contributing

Contributions are welcome. Please read the [Code of Conduct](CODE_OF_CONDUCT.md) and [contributing guidelines](CONTRIBUTING.md) before opening a pull request. If you encounter issues, please [open an issue](https://github.com/FormingWorlds/Zalmoxis/issues).

## License

[Apache License 2.0](LICENSE.txt)
