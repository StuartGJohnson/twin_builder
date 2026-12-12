# Lidar reconstruction spec

Part of the twin_builder design docs: the maths spec for lidar-only processing.

The mathematical specification for direct 3D reconstruction from Unitree L2 lidar and IMU data.

- `main.tex` is the entry point. `preamble.tex` holds the packages and notation macros, and `chapters/` has one file per chapter.
- Build: `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main`. In TeXstudio, use the default build with BibTeX as the bibliography tool.
- Markers: `\assume{...}` is an assumption and `\open{...}` is an open question. Both are listed at the end of the PDF. You can grep for them.
- Status: v0.2. Every chapter is drafted. Default parameters are starting values.
