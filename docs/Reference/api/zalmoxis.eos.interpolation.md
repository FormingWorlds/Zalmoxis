# EOS interpolation

Shared infrastructure for PALEOS-format tables: file readers (`load_paleos_table` for the 2-phase format, `load_paleos_unified_table` for the single-file-per-material format), the log-uniform grid builder used by both, and the inner kernels `_fast_bilinear` (O(1) bilinear lookup) and `_paleos_clamp_temperature` (per-cell temperature clamp to the table's valid range). These kernels are called millions of times per Zalmoxis solve, so they avoid `np.interp` binary searches by exploiting the log-uniform grid. The structure solve, the phase columns and the profile plot read each table once per process and hold it once: `shared_table` gives them the same entry, whose arrays are read-only views (the grids inside the SciPy interpolators stay writable), and `_ensure_unified_cache` puts a reference to it into the interpolation cache of the caller. Two readers do not use this entry: `load_paleos_all_properties` of the [EOS export](zalmoxis.eos_export.md) keeps up to 4 tables with all their columns in a cache of its own, and a direct call of `load_paleos_table` or `load_paleos_unified_table` reads the table again and returns a new copy. The entry is read again when the file behind the path changes (another resolved path, device, inode, size, or modification or change time); a structure solve checks this when it starts and keeps its tables until it ends. For a table that cannot be read, a change of the binary cache beside it counts too. A link whose file name differs from that of its target is read by itself, because the check against the registry uses the name.

The binary copy of a unified table (`x.cache-v2.pkl` beside the table `x.dat`) holds the md5 of the table it was built from and the identity of the code that built it (`cache_builder`: the loader source taken at import, or its compiled code when no source is installed, and the numpy and scipy versions), carries a sha256 of its bytes, is written to a temporary file renamed into place, is not written when the table changes while it is read or the folder cannot be written, and is used only for that table and that code. The number in the name is the format of the file, so installs with different formats can share one data folder.

::: zalmoxis.eos.interpolation
    options:
      inherited_members: false
      show_source: true
      members:
        - load_paleos_table
        - load_paleos_unified_table
        - phase_label
        - shared_table
        - table_version
        - drop_changed_tables
        - _fast_bilinear
        - fast_bilinear_batch
        - _paleos_clamp_temperature
        - _ensure_unified_cache
