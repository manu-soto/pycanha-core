#pragma once

#include "pycanha-core/globals.hpp"

namespace pycanha::gmm {

class Cone {
  public:
    Cone(Point3D p1, Point3D p2, Point3D p3, double radius1, double radius2,
         double start_angle, double end_angle) noexcept;

    [[nodiscard]] const Point3D& p1() const noexcept;
    [[nodiscard]] const Point3D& p2() const noexcept;
    [[nodiscard]] const Point3D& p3() const noexcept;
    [[nodiscard]] double radius1() const noexcept;
    [[nodiscard]] double radius2() const noexcept;
    [[nodiscard]] double start_angle() const noexcept;
    [[nodiscard]] double end_angle() const noexcept;

    void set_p1(Point3D p1) noexcept;
    void set_p2(Point3D p2) noexcept;
    void set_p3(Point3D p3) noexcept;
    void set_radius1(double radius1) noexcept;
    void set_radius2(double radius2) noexcept;
    void set_start_angle(double start_angle) noexcept;
    void set_end_angle(double end_angle) noexcept;

    [[nodiscard]] bool is_valid() const noexcept;
    [[nodiscard]] Point2D to_uv(const Point3D& point) const;
    [[nodiscard]] Point3D to_cartesian(const Point2D& uv) const;
    [[nodiscard]] Vector3D normal_at_uv(const Point2D& uv) const noexcept;
    [[nodiscard]] double surface_area() const noexcept;

    bool operator==(const Cone&) const = default;

  private:
    Point3D _p1;
    Point3D _p2;
    Point3D _p3;
    double _radius1;
    double _radius2;
    double _start_angle;
    double _end_angle;
};

}  // namespace pycanha::gmm
