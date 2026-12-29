# EOS output

Append-mode writer for the pressure and density profiles of each trial central pressure. The solver calls it only with `debug_profile_dir` set and the log level at DEBUG.

::: zalmoxis.eos.output
    options:
      inherited_members: false
      show_source: true
      members:
        - create_pressure_density_files
