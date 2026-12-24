#include <CGAL/Intersections_3/Bbox_3_Triangle_3.h>
#include <CGAL/Polygon_mesh_processing/orient_polygon_soup.h>
#include <CGAL/Polygon_mesh_processing/polygon_soup_to_polygon_mesh.h>
#include <array>
#include <unordered_map>

std::array<Point_3, 3> face_coordinates(const Triangle_mesh& mesh, face_descriptor face) {
  const auto edge = mesh.halfedge(face);
  return {mesh.point(mesh.source(edge)), mesh.point(mesh.target(edge)),
          mesh.point(mesh.target(mesh.next(edge)))};
}

void* calculate_bounded_density(void* opaque) {
  auto** args = static_cast<void**>(opaque);
  const auto& mesh = *static_cast<const Triangle_mesh*>(args[0]);
  const auto& prediction_locations = *static_cast<const std::vector<Face_location>*>(args[1]);
  const auto& sample_locations = *static_cast<const std::vector<Face_location>*>(args[2]);
  const auto& samples = *static_cast<const std::vector<Point_3>*>(args[3]);
  const auto& predictions = *static_cast<const std::vector<Point_3>*>(args[4]);
  const auto& radii = *static_cast<const std::vector<float>*>(args[6]);
  const int lower = *static_cast<const int*>(args[7]);
  const int upper = *static_cast<const int*>(args[8]);
  auto& disks = *static_cast<std::vector<std::vector<unsigned int>>*>(args[9]);
  const auto& full_tree = *static_cast<const Tree*>(args[10]);
  const double limit = radii.back();
  const double extent = limit + 1e-8 * std::max(1.0, limit);

  for (int i = lower; i < upper; ++i) {
    const Point_3& center = samples[i];
    std::vector<unsigned int> candidates;
    for (unsigned int j = 0; j < predictions.size(); ++j) {
      if (CGAL::sqrt(CGAL::squared_distance(center, predictions[j])) <= limit)
        candidates.push_back(j);
    }
    if (candidates.empty()) continue;

    // A path no longer than limit cannot leave this cube. Include all triangles
    // intersecting it, with a small outward tolerance for floating-point bounds.
    const CGAL::Bbox_3 box(center.x() - extent, center.y() - extent, center.z() - extent,
                           center.x() + extent, center.y() + extent, center.z() + extent);
    std::vector<face_descriptor> faces;
    full_tree.all_intersected_primitives(box, std::back_inserter(faces));
    std::sort(faces.begin(), faces.end());
    std::vector<Point_3> vertices;
    std::vector<std::vector<std::size_t>> triangles;
    std::unordered_map<unsigned int, std::size_t> indices;
    triangles.reserve(faces.size());
    for (const auto face : faces) {
      std::vector<std::size_t> triangle;
      const auto h = mesh.halfedge(face);
      for (auto v : CGAL::vertices_around_face(h, mesh)) {
        const auto entry = indices.emplace(v.idx(), vertices.size());
        if (entry.second) vertices.push_back(mesh.point(v));
        triangle.push_back(entry.first->second);
      }
      triangles.push_back(std::move(triangle));
    }
    namespace PMP = CGAL::Polygon_mesh_processing;
    // Cropping can split a boundary vertex into disconnected fans. The cube
    // contains the complete fan at any vertex strictly inside it.
    PMP::orient_polygon_soup(vertices, triangles);
    if (!PMP::is_polygon_soup_a_polygon_mesh(triangles))
      throw std::runtime_error("Non-manifold geodesic search region");
    Triangle_mesh local;
    std::vector<std::pair<std::size_t, face_descriptor>> transferred_faces;
    PMP::polygon_soup_to_polygon_mesh(
        vertices, triangles, local,
        CGAL::parameters::polygon_to_face_output_iterator(std::back_inserter(transferred_faces)));
    std::vector<face_descriptor> local_faces(faces.size());
    for (const auto& entry : transferred_faces)
      local_faces.at(entry.first) = entry.second;
    const auto transfer = [&](const Face_location& location) -> Face_location {
      const auto item = std::lower_bound(faces.begin(), faces.end(), location.first);
      if (item == faces.end() || *item != location.first)
        throw std::runtime_error("Original face missing from geodesic search region");
      const auto face = local_faces.at(item - faces.begin());
      const auto before = face_coordinates(mesh, location.first);
      const auto after = face_coordinates(local, face);
      Barycentric_coordinate weights{};
      for (unsigned int k = 0; k < 3; ++k) {
        const auto point = std::find(before.begin(), before.end(), after[k]);
        if (point == before.end())
          throw std::runtime_error("Geodesic search region changed a face");
        weights[k] = location.second[point - before.begin()];
      }
      return {face, weights};
    };
    Surface_mesh_shortest_path paths(local);
    const auto source = transfer(sample_locations[i]);
    paths.add_source_point(source);
    for (auto j : candidates) {
      const auto target = transfer(prediction_locations[j]);
      const FT distance = paths.shortest_distance_to_source_points(target.first, target.second).first;
      if (!std::isfinite(CGAL::to_double(distance)))
        throw std::runtime_error("Non-finite local geodesic");
      for (unsigned int k = 0; k < radii.size(); ++k) {
        if (distance >= 0 && distance <= radii[k])
          disks[i * radii.size() + k].push_back(j);
      }
    }
    if ((i + 1) % 50 == 0)
      std::cout << "Geodesic center " << i + 1 << " processed" << std::endl;
  }
  return nullptr;
}
