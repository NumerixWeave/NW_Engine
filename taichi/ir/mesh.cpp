// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#include "taichi/ir/mesh.h"

namespace taichi::lang {
namespace mesh {

std::string element_type_name(MeshElementType type) {
  if (type == MeshElementType::Vertex)
    return "verts";
  else if (type == MeshElementType::Edge)
    return "edges";
  else if (type == MeshElementType::Face)
    return "faces";
  else if (type == MeshElementType::Cell)
    return "cells";
  else {
    TI_NOT_IMPLEMENTED;
  }
}

std::string relation_type_name(MeshRelationType type) {
  return element_type_name(MeshElementType(from_end_element_order(type))) +
         "-" + element_type_name(MeshElementType(to_end_element_order(type)));
}

std::string conv_type_name(ConvType type) {
  if (type == mesh::ConvType::l2g)
    return "local to global";
  else if (type == mesh::ConvType::l2r)
    return "local to reordered";
  else if (type == mesh::ConvType::g2r) {
    return "global to reordered";
  } else {
    TI_NOT_IMPLEMENTED;
  }
}

int element_order(MeshElementType type) {
  return int(type);
}

int from_end_element_order(MeshRelationType rel) {
  return int(rel) >> 0x2;
}

int to_end_element_order(MeshRelationType rel) {
  return int(rel) & 0x3;
}

MeshRelationType relation_by_orders(int from_order, int to_order) {
  return MeshRelationType((from_order << 2) | to_order);
}

MeshRelationType inverse_relation(MeshRelationType rel) {
  return relation_by_orders(to_end_element_order(rel),
                            from_end_element_order(rel));
}

int simplex_relation_size(MeshRelationType rel) {
  return rel == MeshRelationType::CE ? 6 : from_end_element_order(rel) + 1;
}

int Mesh::fixed_relation_size(MeshRelationType type) const {
  auto rel = relations.find(type);
  TI_ASSERT(rel != relations.end() && rel->second.fixed);
  return rel->second.size > 0 ? rel->second.size : simplex_relation_size(type);
}

void Mesh::set_fixed_relation_size(MeshRelationType type, int size) {
  auto rel = relations.find(type);
  TI_ERROR_IF(rel == relations.end() || !rel->second.fixed,
              "The mesh has no fixed relation {}.", relation_type_name(type));
  TI_ERROR_IF(size <= 0, "Relation {} cannot have {} entries per element.",
              relation_type_name(type), size);
  // The simplex size stays 0, so that such a mesh keeps its offline cache key.
  rel->second.size = size == simplex_relation_size(type) ? 0 : size;
}

}  // namespace mesh
}  // namespace taichi::lang
