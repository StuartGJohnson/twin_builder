cmake_minimum_required(VERSION 3.26)

# The C++ extension twinlidar._core (spec sec:language-split) is added when a
# stage first needs it (custom GTSAM factors, per-point inner loops). Until then
# the package is pure Python and this project builds nothing.
project(twinlidar LANGUAGES NONE)
