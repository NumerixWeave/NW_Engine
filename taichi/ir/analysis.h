// Modified for NW Engine by Shmuel Osovski, 2026. See CHANGELOG.md.

#pragma once

#include "taichi/ir/ir.h"
#include "taichi/ir/mesh.h"
#include "taichi/ir/pass.h"
#include "taichi/analysis/gather_uniquely_accessed_pointers.h"
#include "taichi/analysis/mesh_bls_analyzer.h"
#include <atomic>
#include <optional>
#include <unordered_set>
#include <unordered_map>

namespace taichi::lang {

class DiffRange {
 private:
  bool related_;

 public:
  int coeff;
  int low, high;

  DiffRange() : DiffRange(false, 0) {
  }

  DiffRange(bool related, int coeff) : DiffRange(related, 0, 0) {
    TI_ASSERT(related == false);
  }

  DiffRange(bool related, int coeff, int low)
      : DiffRange(related, coeff, low, low + 1) {
  }

  DiffRange(bool related, int coeff, int low, int high)
      : related_(related), coeff(coeff), low(low), high(high) {
    if (!related) {
      this->low = this->high = 0;
    }
  }

  bool related() const {
    return related_;
  }

  bool linear_related() const {
    return related_ && coeff == 1;
  }

  bool certain() {
    TI_ASSERT(related_);
    return high == low + 1;
  }
};

enum AliasResult { same, uncertain, different };

class ControlFlowGraph;

// IR Analysis
namespace irpass {
namespace analysis {

/**
 * Checks if the two input statements may be aliased to the same address.
 *
 * @param val1
 *   The first statement to check.
 *
 * @param val2
 *   The second statement to check.
 *
 * @return
 *   The analyzed result.
 */
AliasResult alias_analysis(Stmt *var1, Stmt *var2);

std::unique_ptr<ControlFlowGraph> build_cfg(IRNode *root);
void check_fields_registered(IRNode *root);
std::unique_ptr<IRNode> clone(IRNode *root);
std::unique_ptr<Stmt> clone(Stmt *root);
int count_statements(IRNode *root);

/**
 * Checks if the two input statements definitely point to the same address and
 * cover the same memory. A pointer to a whole matrix and a pointer to its
 * first component only may be aliased.
 *
 * @param val1
 *   The first statement to check.
 *
 * @param val2
 *   The second statement to check.
 *
 * @return
 *   Returns true iff. the two stmts definitely point to the same address, with
 *   the same tensor shape if either points to a tensor.
 */
bool definitely_same_address(Stmt *var1, Stmt *var2);

std::unordered_set<Stmt *> detect_fors_with_break(IRNode *root);
std::unordered_set<Stmt *> detect_loops_with_continue(IRNode *root);
std::unordered_map<Stmt *, std::vector<std::pair<Stmt *, int>>>
gather_statement_usages(IRNode *root);
std::unordered_set<Stmt *> gather_immutable_local_vars(IRNode *root);
std::unordered_set<SNode *> gather_deactivations(IRNode *root);
/**
 * The SNodes in which |root| deactivates cells, itself or in the real
 * functions it calls.
 */
std::unordered_set<SNode *> gather_deactivations_with_calls(IRNode *root);
/**
 * The pointer, hash and dynamic SNodes in which |root| may activate cells,
 * itself or in the real functions it calls: through an activating pointer or
 * lookup, or an activate, append or allocate operation. Activating a place
 * activates its cells in all these SNodes above it.
 */
std::unordered_set<SNode *> gather_activations(IRNode *root);
/**
 * Whether a lookup that does not activate gives the address of an ambient
 * element shared by all cells when the cell of |snode| is inactive, so that
 * the address is a different one once the cell is activated: true for
 * pointer, hash and dynamic SNodes. A bitmasked SNode keeps the memory of
 * its inactive cells.
 */
bool inactive_lookup_is_ambient(const SNode *snode);
/**
 * The places that an access through |ptr| may touch: all components for a
 * pointer to a whole matrix and for a component with a run-time index. Empty
 * if |ptr| is not a pointer into a field.
 */
std::vector<SNode *> get_reached_places(Stmt *ptr);
std::pair<std::unordered_set<SNode *>, std::unordered_set<SNode *>>
gather_snode_read_writes(IRNode *root);
std::vector<Stmt *> gather_statements(IRNode *root,
                                      const std::function<bool(Stmt *)> &test);
void gather_uniquely_accessed_bit_structs(IRNode *root, AnalysisManager *amgr);
std::tuple<std::unordered_map<const SNode *, GlobalPtrStmt *>,
           std::unordered_map<std::vector<int>,
                              ExternalPtrStmt *,
                              hashing::Hasher<std::vector<int>>>,
           std::unordered_set<MatrixPtrStmt *>>
gather_uniquely_accessed_pointers(IRNode *root);
std::unordered_set<Stmt *> gather_dynamically_indexed_pointers(IRNode *root);

std::unique_ptr<std::unordered_set<AtomicOpStmt *>> gather_used_atomics(
    IRNode *root);
stmt_refs get_load_pointers(Stmt *load_stmt, bool get_aliased = false);
stmt_refs include_aliased_stmts(stmt_refs dest);

Stmt *get_store_data(Stmt *store_stmt) noexcept;
stmt_refs get_store_destination(Stmt *store_stmt,
                                bool get_aliased = false) noexcept;
bool has_store_or_atomic(IRNode *root, const std::vector<Stmt *> &vars);
std::pair<bool, Stmt *> last_store_or_atomic(IRNode *root, Stmt *var);

/**
 * Checks if the two input statements may point to the same address.
 *
 * @param val1
 *   The first statement to check.
 *
 * @param val2
 *   The second statement to check.
 *
 * @return
 *   Returns false iff. the two stmts are definitely not aliased.
 */
bool maybe_same_address(Stmt *var1, Stmt *var2);

/**
 * Whether |ptr1| and |ptr2| are elements of one array argument, both of its
 * primal or both of its gradient. Different array arguments can be one array
 * passed twice or overlapping views of one buffer, so for them an element of
 * one can overlap any part of an element of the other.
 */
bool same_array_argument(Stmt *ptr1, Stmt *ptr2);

/**
 * Whether |stmt| deactivates a cell that may hold a place reached by |ptr|.
 * The places of a deactivated cell read as zero, so a deactivation acts as a
 * store of another value to them, at a cell that is not known. False if |ptr|
 * is not a pointer into a field.
 */
bool may_deactivate(Stmt *stmt, Stmt *ptr);

/**
 * Test if root1 and root2 are the same, i.e., have the same type,
 * the same operands, the same fields, and the same containing statements.
 *
 * @param root1
 *   The first root to check.
 *
 * @param root2
 *   The second root to check.
 *
 * @param id_map
 *   If id_map is std::nullopt by default, two operands are considered
 *   the same if they have the same id and do not belong to either root,
 *   or they belong to root1 and root2 at the same position in the roots.
 *   Otherwise, this function also recursively check the operands until
 *   ids in the id_map are reached.
 */
bool same_statements(
    IRNode *root1,
    IRNode *root2,
    const std::optional<std::unordered_map<int, int>> &id_map = std::nullopt);

/**
 * Test if stmt1 and stmt2 definitely have the same value.
 * Any global fields can be modified between stmt1 and stmt2.
 *
 * @param id_map
 *   Same as in same_statements(root1, root2, id_map).
 */
bool same_value(
    Stmt *stmt1,
    Stmt *stmt2,
    const std::optional<std::unordered_map<int, int>> &id_map = std::nullopt);

DiffRange value_diff_loop_index(Stmt *stmt, Stmt *loop, int index_id);

/**
 * Result of the value_diff_ptr_index pass.
 */
struct DiffPtrResult {
  // Whether the difference of the checked statements is certain.
  bool is_diff_certain{false};
  // The difference of the value of two statements (i.e. val1 - val2). This is
  // meaningful only when |is_diff_certain| is true.
  int diff_range{0};

  static DiffPtrResult make_certain(int diff) {
    return DiffPtrResult{/*is_diff_certain=*/true, /*diff_range=*/diff};
  }
  static DiffPtrResult make_uncertain() {
    return DiffPtrResult{/*is_diff_certain=*/false, /*diff_range=*/0};
  }
};

/**
 * Checks if the difference of the value of the two statements is certain.
 *
 * @param val1
 *   The first statement to check.
 *
 * @param val2
 *   The second statement to check.
 */
DiffPtrResult value_diff_ptr_index(Stmt *val1, Stmt *val2);

std::unordered_set<Stmt *> constexpr_prop(
    Block *block,
    std::function<bool(Stmt *)> is_const_seed);

void verify(IRNode *root);

// Mesh Related.
void gather_meshfor_relation_types(IRNode *node);
std::pair</* owned= */ std::unordered_set<mesh::MeshElementType>,
          /* total= */ std::unordered_set<mesh::MeshElementType>>
gather_mesh_thread_local(OffloadedStmt *offload, const CompileConfig &config);
std::unique_ptr<MeshBLSCaches> initialize_mesh_local_attribute(
    OffloadedStmt *offload,
    bool auto_mesh_local,
    const CompileConfig &config);
// Records in every function called from |ir| the field places it stores to and
// loads from, and the SNodes in which it activates and deactivates cells.
void gather_func_store_dests(IRNode *ir);
}  // namespace analysis
}  // namespace irpass
}  // namespace taichi::lang
