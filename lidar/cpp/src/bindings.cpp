// twinlidar._core: NumPy arrays in, NumPy arrays out (sec:language-split).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "twinlidar/motion.hpp"
#include "twinlidar/point_plane.hpp"
#include "twinlidar/spline.hpp"
#include "twinlidar/voxels.hpp"

namespace py = pybind11;
using namespace pybind11::literals;

namespace {

using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Int64s = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using Bools = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using twinlidar::Mat3;
using twinlidar::RowMatX3;
using twinlidar::Vec3;
using RowMat3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument(what);
}

Eigen::Map<const RowMatX3> rows3(const Doubles& a, py::ssize_t n, const char* name) {
  require(a.ndim() == 2 && a.shape(0) == n && a.shape(1) == 3,
          std::string(name) + " must have shape (N, 3)");
  return {a.data(), a.shape(0), 3};
}

Eigen::Map<const Eigen::VectorXd> vec(const Doubles& a, py::ssize_t n, const char* name) {
  require(a.ndim() == 1 && a.shape(0) == n, std::string(name) + " must have shape (N,)");
  return {a.data(), a.shape(0)};
}

twinlidar::SplineKnots knots(std::int64_t t0_ns, std::int64_t dt_ns, const Doubles& r,
                             const Doubles& p) {
  require(r.ndim() == 3 && r.shape(1) == 3 && r.shape(2) == 3, "r must have shape (K, 3, 3)");
  const auto pos = rows3(p, r.shape(0), "p");
  require(dt_ns > 0 && r.shape(0) >= 4, "need a positive knot spacing and at least 4 knots");
  twinlidar::SplineKnots s{t0_ns, dt_ns, {}, {}};
  for (py::ssize_t k = 0; k < r.shape(0); ++k) {
    s.r.emplace_back(Eigen::Map<const RowMat3>(r.data(k, 0, 0)));
    s.p.emplace_back(pos.row(k).transpose());
  }
  return s;
}

/// Rotation and translation of a (4, 4) transform.
std::pair<Mat3, Vec3> transform(const Doubles& t) {
  require(t.ndim() == 2 && t.shape(0) == 4 && t.shape(1) == 4, "t_bl must have shape (4, 4)");
  const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> m(t.data());
  return {m.topLeftCorner<3, 3>(), m.topRightCorner<3, 1>()};
}

py::tuple place_returns(std::int64_t t0_ns, std::int64_t dt_ns, const Doubles& r, const Doubles& p,
                        const Int64s& t_ns, const Doubles& x_l, const Doubles& t_bl,
                        double delta_s) {
  const twinlidar::SplineKnots s = knots(t0_ns, dt_ns, r, p);
  require(t_ns.ndim() == 1, "t_ns must have shape (N,)");
  const py::ssize_t n = t_ns.shape(0);
  const auto x = rows3(x_l, n, "x_l");
  const auto [r_bl, p_bl] = transform(t_bl);
  Doubles xw({n, py::ssize_t{3}});
  Doubles ow({n, py::ssize_t{3}});
  Doubles uw({n, py::ssize_t{3}});
  Doubles rng(n);
  Eigen::Map<RowMatX3> mx(xw.mutable_data(), n, 3);
  Eigen::Map<RowMatX3> mo(ow.mutable_data(), n, 3);
  Eigen::Map<RowMatX3> mu(uw.mutable_data(), n, 3);
  Eigen::Map<Eigen::VectorXd> mr(rng.mutable_data(), n);
  const std::int64_t* t = t_ns.data();
  {
    const py::gil_scoped_release release;
    twinlidar::place_returns(s, t, x, r_bl, p_bl, delta_s, mx, mo, mu, mr);
  }
  return py::make_tuple(xw, ow, uw, rng);
}

Doubles plane_blocks(std::int64_t t0_ns, std::int64_t dt_ns, const Doubles& r, const Doubles& p,
                     const Int64s& t_ns, const Doubles& x_l, const Doubles& normal,
                     const Doubles& centre, const Doubles& sqrt_w, const Doubles& t_bl,
                     double delta_s, bool calibrate) {
  const twinlidar::SplineKnots s = knots(t0_ns, dt_ns, r, p);
  require(t_ns.ndim() == 1, "t_ns must have shape (N,)");
  const py::ssize_t n = t_ns.shape(0);
  const auto [r_bl, p_bl] = transform(t_bl);
  const twinlidar::PlaneTerms terms{n,
                                    t_ns.data(),
                                    rows3(x_l, n, "x_l"),
                                    rows3(normal, n, "normal"),
                                    rows3(centre, n, "centre"),
                                    vec(sqrt_w, n, "sqrt_w")};
  const py::ssize_t c1 = calibrate ? 32 : 25;
  Doubles out({static_cast<py::ssize_t>(s.r.size()), c1, c1});
  double* data = out.mutable_data();
  {
    const py::gil_scoped_release release;
    twinlidar::plane_blocks(s, terms, r_bl, p_bl, delta_s, calibrate, data);
  }
  return out;
}

py::tuple build_leaves(const Doubles& x, const Doubles& u, const Doubles& r, const Bools& use,
                       double root_m, int subdivisions, std::int64_t min_points, double kappa,
                       double min_extent_fraction, double grid_offset_m, double sigma_r_m,
                       double sigma_perp_rad) {
  require(r.ndim() == 1, "r must have shape (N,)");
  const py::ssize_t n = r.shape(0);
  const auto mx = rows3(x, n, "x");
  const auto mu = rows3(u, n, "u");
  require(use.ndim() == 1 && use.shape(0) == n, "use must have shape (N,)");
  require(root_m > 0.0 && subdivisions >= 0, "need a positive root size and subdivisions >= 0");
  const twinlidar::VoxelOptions opt{root_m, subdivisions,        min_points,
                                    kappa,  min_extent_fraction, grid_offset_m};
  Int64s leaf(n);
  std::vector<twinlidar::Leaf> leaves;
  const double* range = r.data();
  const bool* keep = use.data();
  std::int64_t* leaf_of = leaf.mutable_data();
  {
    const py::gil_scoped_release release;
    leaves =
        twinlidar::build_leaves(mx, mu, range, keep, opt, {sigma_r_m, sigma_perp_rad}, leaf_of);
  }
  const auto v = static_cast<py::ssize_t>(leaves.size());
  Doubles lo({v, py::ssize_t{3}});
  Doubles size(v);
  Doubles centre({v, py::ssize_t{3}});
  Doubles normal({v, py::ssize_t{3}});
  Doubles lam({v, py::ssize_t{3}});
  Int64s count(v);
  Doubles weight(v);
  for (py::ssize_t i = 0; i < v; ++i) {
    const twinlidar::Leaf& f = leaves[static_cast<std::size_t>(i)];
    for (py::ssize_t a = 0; a < 3; ++a) {
      lo.mutable_at(i, a) = f.lo(a);
      centre.mutable_at(i, a) = f.centre(a);
      normal.mutable_at(i, a) = f.normal(a);
      lam.mutable_at(i, a) = f.lam(a);
    }
    size.mutable_at(i) = f.size;
    count.mutable_at(i) = f.n;
    weight.mutable_at(i) = f.weight;
  }
  return py::make_tuple(lo, size, centre, normal, lam, count, weight, leaf);
}

Int64s through_counts(double root_m, double grid_offset_m, const Doubles& lo, const Doubles& size,
                      const Doubles& centre, const Doubles& normal, const Int64s& support,
                      const Doubles& o, const Doubles& u, const Doubles& r, double subcell_m,
                      double margin_floor_m, double sigma_r_m, double sigma_perp_rad) {
  require(size.ndim() == 1 && r.ndim() == 1 && support.ndim() == 1,
          "size, r and support must be one-dimensional");
  const py::ssize_t v = size.shape(0);
  const py::ssize_t n = r.shape(0);
  const twinlidar::LeafPlanes leaves{rows3(lo, v, "lo"), vec(size, v, "size"),
                                     rows3(centre, v, "centre"), rows3(normal, v, "normal")};
  const auto mo = rows3(o, n, "o");
  const auto mu = rows3(u, n, "u");
  const std::vector<std::int64_t> keys(support.data(), support.data() + support.shape(0));
  Int64s out(v);
  std::int64_t* through = out.mutable_data();
  const double* range = r.data();
  {
    const py::gil_scoped_release release;
    twinlidar::through_counts(root_m, grid_offset_m, leaves, keys, mo, mu, range, subcell_m,
                              margin_floor_m, {sigma_r_m, sigma_perp_rad}, through);
  }
  return out;
}

py::tuple cell_passes(const Int64s& key, const Int64s& start, const Doubles& x, const Doubles& o,
                      const Doubles& u, const Doubles& r, double cell_m, double grid_offset_m,
                      double near_m, double beyond_m) {
  require(key.ndim() == 1 && start.ndim() == 1 && start.shape(0) == key.shape(0) + 1,
          "start must have one entry more than key");
  require(x.ndim() == 2 && start.at(key.shape(0)) == x.shape(0), "start must end at len(x)");
  require(r.ndim() == 1 && cell_m > 0.0, "r must have shape (R,) and cell_m be positive");
  const py::ssize_t n = r.shape(0);
  const twinlidar::MotionCells cells{
      key.shape(0), key.data(), start.data(), rows3(x, x.shape(0), "x"), cell_m, grid_offset_m};
  const auto mo = rows3(o, n, "o");
  const auto mu = rows3(u, n, "u");
  const double* range = r.data();
  std::vector<twinlidar::CellPass> passes;
  {
    const py::gil_scoped_release release;
    passes = twinlidar::cell_passes(cells, mo, mu, range, near_m, beyond_m);
  }
  const auto h = static_cast<py::ssize_t>(passes.size());
  Int64s ray(h);
  Int64s cell(h);
  for (py::ssize_t i = 0; i < h; ++i) {
    ray.mutable_at(i) = passes[static_cast<std::size_t>(i)].ray;
    cell.mutable_at(i) = passes[static_cast<std::size_t>(i)].cell;
  }
  return py::make_tuple(ray, cell);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Per-point inner loops of twinlidar; the NumPy references define the behaviour.";
  m.def("place_returns", &place_returns, "t0_ns"_a, "dt_ns"_a, "r"_a, "p"_a, "t_ns"_a, "x_l"_a,
        "t_bl"_a, "delta_s"_a,
        "See twinlidar.plane_refinement.residuals.place_returns: (x_W, o_W, u_W, range).");
  m.def("plane_blocks", &plane_blocks, "t0_ns"_a, "dt_ns"_a, "r"_a, "p"_a, "t_ns"_a, "x_l"_a,
        "normal"_a, "centre"_a, "sqrt_w"_a, "t_bl"_a, "delta_s"_a, "calibrate"_a,
        "See twinlidar.plane_refinement.residuals.plane_blocks.");
  m.def("build_leaves", &build_leaves, "x"_a, "u"_a, "r"_a, "use"_a, "root_m"_a, "subdivisions"_a,
        "min_points"_a, "kappa"_a, "min_extent_fraction"_a, "grid_offset_m"_a, "sigma_r_m"_a,
        "sigma_perp_rad"_a,
        "See twinlidar.plane_refinement.voxels.build_leaves: "
        "(lo, size, centre, normal, lam, n, weight, leaf).");
  m.def("through_counts", &through_counts, "root_m"_a, "grid_offset_m"_a, "lo"_a, "size"_a,
        "centre"_a, "normal"_a, "support"_a, "o"_a, "u"_a, "r"_a, "subcell_m"_a, "margin_floor_m"_a,
        "sigma_r_m"_a, "sigma_perp_rad"_a,
        "See twinlidar.plane_refinement.freespace.free_space_votes: crossings per leaf.");
  m.def("cell_passes", &cell_passes, "key"_a, "start"_a, "x"_a, "o"_a, "u"_a, "r"_a, "cell_m"_a,
        "grid_offset_m"_a, "near_m"_a, "beyond_m"_a,
        "See twinlidar.plane_refinement.motion.cell_passes: (ray, cell).");
}
