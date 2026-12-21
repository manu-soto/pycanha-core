#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/links.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cone.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/disc.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"

// The far-field conductors of discs and cones: the face pairs of either unroll
// to annular sectors, where ESATAN-TMS's far-field problem has a closed form.

namespace {

using pycanha::conduction::FacePairLink;
using pycanha::conduction::intra_primitive_links;
using pycanha::conduction::TmmBuildOptions;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::Cone;
using pycanha::gmm::Cylinder;
using pycanha::gmm::Disc;
using pycanha::gmm::Primitive;
using pycanha::gmm::Sphere;
using pycanha::gmm::ThermalMesh;

constexpr double pi = std::numbers::pi;

[[nodiscard]] std::vector<double> even_cuts(int count) {
    std::vector<double> cuts;
    for (int index = 0; index <= count; ++index) {
        cuts.push_back(static_cast<double>(index) / static_cast<double>(count));
    }
    return cuts;
}

[[nodiscard]] ThermalMesh shell(std::vector<double> dir1,
                                std::vector<double> dir2,
                                double conductivity = 1.0,
                                double thickness = 1.0) {
    ThermalMesh mesh(std::move(dir1), std::move(dir2));
    mesh.set_side1_material(
        std::make_shared<BulkMaterial>("bulk", 1.0, 1.0, conductivity));
    mesh.set_side1_thick(thickness);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    return mesh;
}

[[nodiscard]] double link_value(const std::vector<FacePairLink>& links,
                                pycanha::MeshIndex face_pair_a,
                                pycanha::MeshIndex face_pair_b) {
    return std::accumulate(
        links.begin(), links.end(), 0.0,
        [&](double total, const FacePairLink& link) {
            const bool matches = (link.face_pair_a == face_pair_a &&
                                  link.face_pair_b == face_pair_b) ||
                                 (link.face_pair_a == face_pair_b &&
                                  link.face_pair_b == face_pair_a);
            return matches ? total + link.conductance : total;
        });
}

[[nodiscard]] Primitive disc(double inner, double outer, double angle) {
    return Disc({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {outer, 0.0, 0.0}, inner,
                outer, 0.0, angle);
}

struct DeckConductor {
    pycanha::MeshIndex face_pair_a;
    pycanha::MeshIndex face_pair_b;
    double shape_factor;
};

// The disc's conductors in the DISC reference deck of test/data/esatan, which
// ESATAN-TMS wrote as GL(n1, n2) = k_Delrin * <shape factor>, nodes 1000 +
// face pair.
[[nodiscard]] std::vector<DeckConductor> disc_deck_conductors() {
    const std::filesystem::path deck = std::filesystem::path(__FILE__)
                                           .parent_path()
                                           .parent_path()
                                           .parent_path() /
                                       "data" / "esatan" / "DISCTR_STEADY.d";
    const std::string opening = "GL(";
    const std::string factor = "k_Delrin *";
    std::ifstream file(deck);
    std::vector<DeckConductor> conductors;
    std::string line;
    while (std::getline(file, line)) {
        const std::size_t open = line.find(opening);
        const std::size_t scale = line.find(factor);
        if (open == std::string::npos || scale == std::string::npos) {
            continue;
        }
        const std::size_t first = open + opening.size();
        const std::size_t comma = line.find(',', first);
        conductors.push_back(
            {.face_pair_a = static_cast<pycanha::MeshIndex>(
                 std::stoi(line.substr(first, comma - first)) - 1000),
             .face_pair_b = static_cast<pycanha::MeshIndex>(
                 std::stoi(line.substr(comma + 1U)) - 1000),
             .shape_factor = std::stod(line.substr(scale + factor.size()))});
    }
    return conductors;
}

}  // namespace

TEST_CASE("far-field links: the DISC reference deck",
          "[conduction][links][far-field]") {
    // Radius 0.1 m, ten angular by ten radial face pairs, thickness 0.01 m.
    // The deck prints three significant digits (0.35 % at most) and
    // ESATAN-TMS solves the far-field problem numerically, about 0.3 % off its
    // exact value at the centre: 0.75 % covers both. The midpoint form was
    // 120 % above the deck in the centre ring and 16 % below it between the
    // centre ring and the next.
    const std::vector<DeckConductor> deck = disc_deck_conductors();
    REQUIRE(deck.size() == 190U);
    const auto links = intra_primitive_links(
        disc(0.0, 0.1, 2.0 * pi),
        shell(even_cuts(10), even_cuts(10), 1.0, 0.01), TmmBuildOptions{});
    REQUIRE(links.size() == 190U);
    for (const auto& conductor : deck) {
        const double value =
            link_value(links, conductor.face_pair_a, conductor.face_pair_b);
        INFO("face pairs " << conductor.face_pair_a << " - "
                           << conductor.face_pair_b << ": " << value
                           << ", deck " << conductor.shape_factor);
        REQUIRE(std::abs((value / conductor.shape_factor) - 1.0) < 0.0075);
    }
}

TEST_CASE("far-field links: narrow sectors run the heat along the face pair",
          "[conduction][links][far-field]") {
    // Face pairs of 3.6 degrees between radii 0.5 and 1, ten times longer than
    // wide: the heat fed at the outer corner runs along the face pair before
    // it crosses it, so the conductor is far below the parallel-strip form
    // log(2) / (pi / 50) = 11.03. The reference solves the far-field problem
    // by finite volumes (100 x 20 to 800 x 160 cells, second order,
    // extrapolated).
    const auto links = intra_primitive_links(disc(0.5, 1.0, pi / 5.0),
                                             shell(even_cuts(10), even_cuts(1)),
                                             TmmBuildOptions{});
    REQUIRE(links.size() == 9U);
    REQUIRE(link_value(links, 0U, 1U) == Catch::Approx(6.45614).epsilon(1e-5));
    REQUIRE(link_value(links, 4U, 5U) == Catch::Approx(6.45614).epsilon(1e-5));
}

TEST_CASE(
    "far-field links: two face pairs of a full turn meet as one interface",
    "[conduction][links][far-field]") {
    // Each half-turn face pair touches the other along both seams. Fed along
    // its middle -- a disc's from the middle of its outer arc -- it splits into
    // two quarter-turn halves, so the pair carries what two seams of a ring of
    // four carry: twice the quarter-turn link, not twice a half-turn one.
    const TmmBuildOptions options{};
    const std::vector<Primitive> primitives{
        disc(0.0, 1.0, 2.0 * pi), disc(0.5, 1.0, 2.0 * pi),
        Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, {1.0, 0.0, 0.0}, 1.0, 0.0,
                 2.0 * pi),
        Sphere({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, 1.0, -0.5,
               0.5, 0.0, 2.0 * pi)};
    for (const Primitive& primitive : primitives) {
        const auto two = intra_primitive_links(
            primitive, shell(even_cuts(2), even_cuts(1)), options);
        const auto four = intra_primitive_links(
            primitive, shell(even_cuts(4), even_cuts(1)), options);
        REQUIRE(two.size() == 2U);  // both seams
        REQUIRE(link_value(two, 0U, 1U) ==
                Catch::Approx(2.0 * link_value(four, 0U, 1U)).epsilon(1e-12));
    }
}

TEST_CASE("far-field links: face pairs of different widths are in series",
          "[conduction][links][far-field]") {
    // Each face pair brings its own far-field resistance to the shared edge,
    // so the link between widths a and b is the mean of the resistances of
    // the a-a and b-b links.
    const TmmBuildOptions options{};
    const auto uneven = intra_primitive_links(
        disc(0.3, 1.0, pi), shell({0.0, 0.2, 1.0}, even_cuts(1)), options);
    const auto narrow = intra_primitive_links(
        disc(0.3, 1.0, 0.4 * pi), shell(even_cuts(2), even_cuts(1)), options);
    const auto wide = intra_primitive_links(
        disc(0.3, 1.0, 1.6 * pi), shell(even_cuts(2), even_cuts(1)), options);
    REQUIRE(uneven.size() == 1U);
    const double expected = 2.0 / ((1.0 / narrow.front().conductance) +
                                   (1.0 / wide.front().conductance));
    REQUIRE(uneven.front().conductance ==
            Catch::Approx(expected).epsilon(1e-12));
}

TEST_CASE("far-field links: a cone takes the form of its unrolled disc",
          "[conduction][links][far-field]") {
    // A cone of semi-vertex angle 30 degrees down to its apex unrolls to a
    // half disc whose radius is the cone's slant height; around the axis its
    // face pairs span half their angle once unrolled.
    const double height = 0.1;
    const double slant = height / std::cos(pi / 6.0);
    const Primitive cone =
        Cone({0.0, 0.0, 0.0}, {0.0, 0.0, height}, {1.0, 0.0, 0.0}, 0.0,
             height * std::tan(pi / 6.0), 0.0, 2.0 * pi);
    const Primitive unrolled = disc(0.0, slant, pi);
    const TmmBuildOptions options{};
    const auto cone_links = intra_primitive_links(
        cone, shell(even_cuts(10), even_cuts(5)), options);
    const auto disc_links = intra_primitive_links(
        unrolled, shell(even_cuts(10), even_cuts(5)), options);
    for (std::size_t band = 0; band < 5U; ++band) {
        const auto first = static_cast<pycanha::MeshIndex>(10U * band);
        INFO("band " << band);
        REQUIRE(link_value(cone_links, first, first + 1U) ==
                Catch::Approx(link_value(disc_links, first, first + 1U))
                    .epsilon(1e-12));
        if (band < 4U) {
            REQUIRE(link_value(cone_links, first, first + 10U) ==
                    Catch::Approx(link_value(disc_links, first, first + 10U))
                        .epsilon(1e-12));
        }
    }
}
