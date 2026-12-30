#include <catch2/catch_test_macros.hpp>

#if PYCANHA_USE_MKL

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "solvers/factor_reuse.hpp"

#ifndef _WIN32
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <string>
#endif

namespace {

using pycanha::solvers::detail::FactorReuse;

// The tridiagonal matrix 4, -1, and its diagonal standing in for the factors
// of an earlier matrix.
void multiply(const Eigen::Map<Eigen::VectorXd>& in,
              Eigen::Map<Eigen::VectorXd>& out) {
    out = 4.0 * in;
    const Eigen::Index coupled = in.size() - 1;
    out.head(coupled) -= in.tail(coupled);
    out.tail(coupled) -= in.head(coupled);
}

bool precondition(const Eigen::Map<Eigen::VectorXd>& in,
                  Eigen::Map<Eigen::VectorXd>& out) {
    out = in / 4.0;
    return true;
}

// Whether `reuse` solves the matrix above for a right-hand side of ones.
bool solves(FactorReuse& reuse, Eigen::Index size) {
    Eigen::VectorXd b = Eigen::VectorXd::Ones(size);
    Eigen::VectorXd x = Eigen::VectorXd::Zero(size);
    if (!reuse.solve(b, x, 1, multiply, precondition)) {
        return false;
    }
    Eigen::VectorXd product(size);
    const Eigen::Map<Eigen::VectorXd> solution(x.data(), size);
    Eigen::Map<Eigen::VectorXd> image(product.data(), size);
    multiply(solution, image);
    return (product.array() - 1.0).abs().maxCoeff() < 1e-8;
}

FactorReuse tight_reuse() {
    FactorReuse reuse;
    reuse.set_tolerance(1e-10);
    return reuse;
}

#ifndef _WIN32

// What `run` prints on standard output, a library's own printf included: the
// descriptor points at a pipe meanwhile, so the text must fit in its buffer.
template <typename Run>
std::string printed_by(const Run& run) {
    std::array<int, 2> ends{};
    REQUIRE(std::fflush(stdout) == 0);
    REQUIRE(pipe(ends.data()) == 0);
    const int saved = dup(STDOUT_FILENO);
    REQUIRE(dup2(ends[1], STDOUT_FILENO) == STDOUT_FILENO);
    run();
    const int flushed = std::fflush(stdout);
    const int restored = dup2(saved, STDOUT_FILENO);
    close(saved);
    close(ends[1]);
    std::string text;
    std::array<char, 4096> chunk{};
    auto got = read(ends[0], chunk.data(), chunk.size());
    while (got > 0) {
        text.append(chunk.data(), static_cast<std::size_t>(got));
        got = read(ends[0], chunk.data(), chunk.size());
    }
    close(ends[0]);
    REQUIRE(flushed == 0);
    REQUIRE(restored == STDOUT_FILENO);
    return text;
}

#endif

}  // namespace

// The restart FGMRES runs with here, 20, is longer than the smallest system
// and shorter than the default MKL sets itself up for, min(150, n).
TEST_CASE("FGMRES on earlier factors solves small and large systems",
          "[solver][reuse][fgmres]") {
    const Eigen::Index size = GENERATE(5, 20, 1000);
    FactorReuse reuse = tight_reuse();
    CAPTURE(size);
    REQUIRE(solves(reuse, size));
    REQUIRE(solves(reuse, size));
    REQUIRE(reuse.iterations() > 0);
}

// FGMRES first asks for the matrix times the x given. From an x of zeros that
// product is zero and is not computed; from another x it is.
TEST_CASE("FGMRES on earlier factors does not multiply zeros",
          "[solver][reuse][fgmres]") {
    constexpr Eigen::Index size = 1000;
    const double start = GENERATE(0.0, 1.0);
    CAPTURE(start);
    FactorReuse reuse = tight_reuse();
    Eigen::VectorXd b = Eigen::VectorXd::Ones(size);
    Eigen::VectorXd x = Eigen::VectorXd::Constant(size, start);
    int products = 0;
    int zeros = 0;
    const auto counted = [&products, &zeros](
                             const Eigen::Map<Eigen::VectorXd>& in,
                             Eigen::Map<Eigen::VectorXd>& out) {
        ++products;
        zeros += in.isZero(0.0) ? 1 : 0;
        multiply(in, out);
    };
    REQUIRE(reuse.solve(b, x, 1, counted, precondition));
    REQUIRE(zeros == 0);
    // One per iteration, and the first residual when x is not zero.
    REQUIRE(products == reuse.iterations() + (start == 0.0 ? 0 : 1));
}

#ifndef _WIN32

// MKL divides its work array for its default restart when it starts, and
// again, with a warning printed at every solve, for the one set afterwards.
// (On Windows MKL prints through a C runtime of its own, out of reach here.)
TEST_CASE("FGMRES on earlier factors prints no MKL warning",
          "[solver][reuse][fgmres]") {
    FactorReuse reuse = tight_reuse();
    bool solved = false;
    const std::string printed =
        printed_by([&reuse, &solved]() { solved = solves(reuse, 1000); });
    CAPTURE(printed);
    REQUIRE(solved);
    REQUIRE(printed.empty());
}

#endif

#else

TEST_CASE("FGMRES on earlier factors", "[solver][reuse][fgmres]") {
    SUCCEED("FGMRES reuse needs MKL");
}

#endif
