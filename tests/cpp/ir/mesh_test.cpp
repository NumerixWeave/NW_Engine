#include "gtest/gtest.h"

#include "taichi/ir/mesh.h"

namespace taichi::lang {
namespace mesh {

TEST(Mesh, SimplexRelationSizeIsNotStored) {
  // The offline cache key holds the stored size only if it is not 0.
  const std::map<MeshRelationType, int> sizes = {
      {MeshRelationType::EV, 2}, {MeshRelationType::FV, 3},
      {MeshRelationType::FE, 3}, {MeshRelationType::CV, 4},
      {MeshRelationType::CE, 6}, {MeshRelationType::CF, 4}};
  for (auto [type, size] : sizes) {
    Mesh mesh;
    mesh.relations.insert(std::pair(type, MeshLocalRelation(nullptr)));
    EXPECT_EQ(mesh.fixed_relation_size(type), size);
    mesh.set_fixed_relation_size(type, size);
    EXPECT_EQ(mesh.relations.find(type)->second.size, 0);
    EXPECT_EQ(mesh.fixed_relation_size(type), size);
  }
}

TEST(Mesh, OtherRelationSizeIsStored) {
  Mesh mesh;
  mesh.relations.insert(
      std::pair(MeshRelationType::CV, MeshLocalRelation(nullptr)));
  for (int size : {8, 10, 20}) {
    mesh.set_fixed_relation_size(MeshRelationType::CV, size);
    EXPECT_EQ(mesh.relations.find(MeshRelationType::CV)->second.size, size);
    EXPECT_EQ(mesh.fixed_relation_size(MeshRelationType::CV), size);
  }
}

}  // namespace mesh
}  // namespace taichi::lang
