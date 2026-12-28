// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include "taichi/ir/nw_tensor_ops.h"

#include <mutex>
#include <utility>

#include "taichi/common/commit_hash.h"
#include "taichi/ir/type_factory.h"
#include "taichi/ir/type_utils.h"
// Generated at configure time from the native bodies in runtime_module/
// (nw_tensor_ops.h, runtime_nw.cpp, nw_generated/); defines
// TI_NW_NATIVE_BODY_SHA256.
#include "taichi/ir/nw_native_body_hash.h"

namespace taichi::lang::nw {

namespace {

const std::vector<std::string> &all_names() {
  static const std::vector<std::string> names = {
#define PER_NW_TENSOR_OP(name) #name,
#include "taichi/inc/nw_tensor_ops.inc.h"
#undef PER_NW_TENSOR_OP
  };
  return names;
}

bool is_float_element(DataType t) {
  return t->is_primitive(PrimitiveTypeID::f32) ||
         t->is_primitive(PrimitiveTypeID::f64);
}

DataType element_of(DataType t) {
  if (auto *tensor = t->cast<TensorType>()) {
    return tensor->get_element_type();
  }
  return t;
}

std::vector<int> shape_of(DataType t) {
  if (auto *tensor = t->cast<TensorType>()) {
    return tensor->get_shape();
  }
  return {};
}

std::string describe(DataType t) {
  return t->to_string();
}

DataType tensor(const std::vector<int> &shape, DataType element) {
  return TypeFactory::create_tensor_type(shape, element);
}

// Checks that the inputs at |indices| are float scalars/tensors of one element
// type and returns that type, or a diagnostic. The other inputs are not
// checked here (an operation with i32 operands checks those with
// expect_i32_shape). Every index must be below inputs.size(), so the arity is
// checked first.
std::string common_float_element_of(TensorOp op,
                                    const std::vector<DataType> &inputs,
                                    const std::vector<std::size_t> &indices,
                                    DataType *element) {
  bool first = true;
  for (std::size_t i : indices) {
    auto e = element_of(inputs.at(i));
    if (!is_float_element(e)) {
      return fmt::format(
          "ti.nw operation {}: operand {} has element type {}; only f32 and "
          "f64 are supported",
          op_name(op), i, describe(e));
    }
    if (first) {
      *element = e;
      first = false;
    } else if (e != *element) {
      return fmt::format(
          "ti.nw operation {}: operands mix element types {} and {}; cast "
          "them to one type first",
          op_name(op), describe(*element), describe(e));
    }
  }
  return "";
}

// Checks that every input is a float scalar/tensor of one element type and
// returns that type, or a diagnostic.
std::string common_float_element(TensorOp op,
                                 const std::vector<DataType> &inputs,
                                 DataType *element) {
  std::vector<std::size_t> all(inputs.size());
  for (std::size_t i = 0; i < all.size(); ++i) {
    all[i] = i;
  }
  return common_float_element_of(op, inputs, all, element);
}

std::string expect_shape(TensorOp op,
                         std::size_t index,
                         const char *role,
                         DataType t,
                         const std::vector<int> &shape) {
  if (shape_of(t) != shape) {
    std::string expected = "(";
    for (std::size_t k = 0; k < shape.size(); ++k) {
      expected += (k ? ", " : "") + std::to_string(shape[k]);
    }
    expected += ")";
    return fmt::format(
        "ti.nw operation {}: {} (operand {}) must be a {} "
        "tensor, got {}",
        op_name(op), role, index, expected, describe(t));
  }
  return "";
}

std::string expect_arity(TensorOp op,
                         const std::vector<DataType> &inputs,
                         std::size_t n) {
  if (inputs.size() != n) {
    return fmt::format("ti.nw operation {} takes {} operands, got {}",
                       op_name(op), n, inputs.size());
  }
  return "";
}

std::string expect_scalars(TensorOp op, const std::vector<DataType> &inputs) {
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (!shape_of(inputs[i]).empty()) {
      return fmt::format(
          "ti.nw operation {}: operand {} must be a scalar, got {}",
          op_name(op), i, describe(inputs[i]));
    }
  }
  return "";
}

std::string shape_text(const std::vector<int> &shape) {
  std::string text = "(";
  for (std::size_t k = 0; k < shape.size(); ++k) {
    text += (k ? ", " : "") + std::to_string(shape[k]);
  }
  return text + ")";
}

// Checks that operand |index| has element type i32 and the given shape; an
// empty shape asks for an i32 scalar.
[[maybe_unused]] std::string expect_i32_shape(TensorOp op,
                                              std::size_t index,
                                              const char *role,
                                              DataType t,
                                              const std::vector<int> &shape) {
  if (!element_of(t)->is_primitive(PrimitiveTypeID::i32) ||
      shape_of(t) != shape) {
    const std::string expected =
        shape.empty() ? std::string("an i32 scalar")
                      : "an i32 " + shape_text(shape) + " tensor";
    return fmt::format("ti.nw operation {}: {} (operand {}) must be {}, got {}",
                       op_name(op), role, index, expected, describe(t));
  }
  return "";
}

// Checks that operand |index| is a scalar; its element type is checked
// separately.
[[maybe_unused]] std::string expect_scalar(TensorOp op,
                                           std::size_t index,
                                           const char *role,
                                           DataType t) {
  if (!shape_of(t).empty()) {
    return fmt::format(
        "ti.nw operation {}: {} (operand {}) must be a scalar, got {}",
        op_name(op), role, index, describe(t));
  }
  return "";
}

// Checks that operand |index| is an n x n matrix with min_n <= n <= max_n and
// stores n in |n|.
[[maybe_unused]] std::string expect_square_matrix(TensorOp op,
                                                  std::size_t index,
                                                  const char *role,
                                                  DataType t,
                                                  int min_n,
                                                  int max_n,
                                                  int *n) {
  auto shape = shape_of(t);
  if (shape.size() != 2 || shape[0] != shape[1] || shape[0] < min_n ||
      shape[0] > max_n) {
    return fmt::format(
        "ti.nw operation {}: {} (operand {}) must be a square matrix of size "
        "{} to {}, got {}",
        op_name(op), role, index, min_n, max_n, describe(t));
  }
  *n = shape[0];
  return "";
}

// Operations whose body is generated (see "Generated bodies" in
// runtime_module/nw_tensor_ops.h), with the signatures of their operands and
// results: words separated by spaces, 'f' for the element type or 'i' for
// i32, followed by a shape ("f3x3"); no shape is a scalar.
struct GeneratedOp {
  TensorOp op;
  const char *inputs;
  const char *outputs;
  // Whether the body stays a call on the CPU backends by default.
  bool cpu_call;
};

const GeneratedOp *generated_op(TensorOp op) {
  static const std::vector<GeneratedOp> ops = {
#define PER_NW_GENERATED_OP(name, inputs, outputs, cpu_call) \
  {TensorOp::name, inputs, outputs, cpu_call},
#include "taichi/inc/nw_generated_ops.inc.h"
#undef PER_NW_GENERATED_OP
  };
  for (const auto &entry : ops) {
    if (entry.op == op) {
      return &entry;
    }
  }
  return nullptr;
}

// The words of a signature as (kind, shape) pairs: "f3x3 i" gives
// ('f', {3, 3}) and ('i', {}).
std::vector<std::pair<char, std::vector<int>>> parse_signature(
    const std::string &text) {
  std::vector<std::pair<char, std::vector<int>>> words;
  std::size_t at = 0;
  while (at < text.size()) {
    if (text[at] == ' ') {
      ++at;
      continue;
    }
    std::pair<char, std::vector<int>> word{text[at++], {}};
    while (at < text.size() && text[at] != ' ') {
      if (text[at] == 'x') {
        ++at;
        continue;
      }
      std::size_t used = 0;
      word.second.push_back(std::stoi(text.substr(at), &used));
      at += used;
    }
    words.push_back(word);
  }
  return words;
}

// Type check of a generated operation against its signatures: the float
// operands share one element type, every operand has its shape, and an 'i'
// operand is an i32 scalar.
std::string infer_generated_types(const GeneratedOp &entry,
                                  const std::vector<DataType> &inputs,
                                  std::vector<DataType> *outputs) {
  const TensorOp op = entry.op;
  const auto operands = parse_signature(entry.inputs);
  std::string error = expect_arity(op, inputs, operands.size());
  if (!error.empty()) {
    return error;
  }
  std::vector<std::size_t> floats;
  for (std::size_t i = 0; i < operands.size(); ++i) {
    if (operands[i].first == 'f') {
      floats.push_back(i);
    }
  }
  DataType element = PrimitiveType::unknown;
  if (!(error = common_float_element_of(op, inputs, floats, &element))
           .empty()) {
    return error;
  }
  for (std::size_t i = 0; i < operands.size(); ++i) {
    error = operands[i].first == 'f'
                ? expect_shape(op, i, "the operand", inputs[i],
                               operands[i].second)
                : expect_i32_shape(op, i, "the flags", inputs[i],
                                   operands[i].second);
    if (!error.empty()) {
      return error;
    }
  }
  for (const auto &result : parse_signature(entry.outputs)) {
    if (result.first == 'i') {
      outputs->push_back(PrimitiveType::i32);
    } else if (result.second.empty()) {
      outputs->push_back(element);
    } else {
      outputs->push_back(tensor(result.second, element));
    }
  }
  return "";
}

std::mutex identity_mutex;
std::string identity_override;

}  // namespace

const char *op_name(TensorOp op) {
  return all_names().at(static_cast<std::size_t>(op)).c_str();
}

std::optional<TensorOp> op_from_name(const std::string &name) {
  const auto &names = all_names();
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (names[i] == name) {
      return static_cast<TensorOp>(i);
    }
  }
  return std::nullopt;
}

std::vector<std::string> op_names() {
  return all_names();
}

std::string infer_output_types(TensorOp op,
                               const std::vector<DataType> &inputs,
                               std::vector<DataType> *outputs) {
  outputs->clear();
  if (const auto *entry = generated_op(op)) {
    return infer_generated_types(*entry, inputs, outputs);
  }
  DataType element = PrimitiveType::unknown;
  std::string error;
  switch (op) {
    case TensorOp::tensor4_transform_full:
    case TensorOp::tensor4_transform_mandel: {
      const int n = op == TensorOp::tensor4_transform_full ? 9 : 6;
      if (!(error = expect_arity(op, inputs, 2)).empty() ||
          !(error = common_float_element(op, inputs, &element)).empty() ||
          !(error = expect_shape(op, 0, "the tensor", inputs[0], {n, n}))
               .empty() ||
          !(error = expect_shape(op, 1, "the matrix A", inputs[1], {3, 3}))
               .empty()) {
        return error;
      }
      outputs->push_back(tensor({n, n}, element));
      return "";
    }
    case TensorOp::tensor4_mode2: {
      // Inputs: the full tensor C and the matrices A (leg 0) and B (leg 2).
      if (!(error = expect_arity(op, inputs, 3)).empty() ||
          !(error = common_float_element(op, inputs, &element)).empty() ||
          !(error = expect_shape(op, 0, "the tensor", inputs[0], {9, 9}))
               .empty() ||
          !(error = expect_shape(op, 1, "the matrix A", inputs[1], {3, 3}))
               .empty() ||
          !(error = expect_shape(op, 2, "the matrix B", inputs[2], {3, 3}))
               .empty()) {
        return error;
      }
      outputs->push_back(tensor({9, 9}, element));
      return "";
    }
    case TensorOp::tensor4_transform_mandel_acc: {
      // Inputs: accumulator, Mandel operator, matrix A. Output: the new
      // accumulator, a fresh variable like every output.
      if (!(error = expect_arity(op, inputs, 3)).empty() ||
          !(error = common_float_element(op, inputs, &element)).empty() ||
          !(error = expect_shape(op, 0, "the accumulator", inputs[0], {6, 6}))
               .empty() ||
          !(error = expect_shape(op, 1, "the tensor", inputs[1], {6, 6}))
               .empty() ||
          !(error = expect_shape(op, 2, "the matrix A", inputs[2], {3, 3}))
               .empty()) {
        return error;
      }
      outputs->push_back(tensor({6, 6}, element));
      return "";
    }
    case TensorOp::abi_probe_affine: {
      if (!(error = expect_arity(op, inputs, 1)).empty() ||
          !(error = common_float_element(op, inputs, &element)).empty()) {
        return error;
      }
      outputs->push_back(inputs[0]);
      return "";
    }
    case TensorOp::abi_probe_factor: {
      if (!(error = expect_arity(op, inputs, 1)).empty() ||
          !(error = common_float_element(op, inputs, &element)).empty()) {
        return error;
      }
      auto shape = shape_of(inputs[0]);
      if (shape.size() != 2 || shape[0] != shape[1]) {
        return fmt::format(
            "ti.nw operation {}: operand 0 must be a square matrix, got {}",
            op_name(op), describe(inputs[0]));
      }
      const int n = shape[0];
      outputs->push_back(tensor({n, n}, element));
      outputs->push_back(tensor({n}, PrimitiveType::i32));
      outputs->push_back(PrimitiveType::i32);
      return "";
    }
    case TensorOp::compensated_kahan_step:
    case TensorOp::compensated_neumaier_step: {
      // Inputs: running sum, compensation, next term. Outputs: the new sum
      // and the new compensation.
      if (!(error = expect_arity(op, inputs, 3)).empty() ||
          !(error = common_float_element(op, inputs, &element)).empty() ||
          !(error = expect_scalars(op, inputs)).empty()) {
        return error;
      }
      outputs->push_back(element);
      outputs->push_back(element);
      return "";
    }
    // Partial-pivot LU.
    case TensorOp::lu_factor_equilibrated:
    case TensorOp::lu_factor_unscaled:
    case TensorOp::lu_factor_rolled: {
      // Inputs: the square matrix and the pivot tolerance. Outputs, in the
      // member order of LUFactor: lu, perm, row_scale, col_scale, status,
      // min_scaled_pivot.
      int n = 0;
      if (!(error = expect_arity(op, inputs, 2)).empty() ||
          !(error = common_float_element(op, inputs, &element)).empty() ||
          !(error =
                expect_square_matrix(op, 0, "the matrix", inputs[0], 1, 9, &n))
               .empty() ||
          !(error = expect_scalar(op, 1, "the pivot tolerance", inputs[1]))
               .empty()) {
        return error;
      }
      outputs->push_back(tensor({n, n}, element));
      outputs->push_back(tensor({n}, PrimitiveType::i32));
      outputs->push_back(tensor({n}, element));
      outputs->push_back(tensor({n}, element));
      outputs->push_back(PrimitiveType::i32);
      outputs->push_back(element);
      return "";
    }
    case TensorOp::lu_solve_vec:
    case TensorOp::lu_solve_vec_rolled:
    case TensorOp::lu_solve_mat:
    case TensorOp::lu_solve_unscaled: {
      const bool scaled = op != TensorOp::lu_solve_unscaled;
      const std::size_t rhs = scaled ? 5 : 3;
      const auto floats = scaled ? std::vector<std::size_t>{0, 2, 3, rhs}
                                 : std::vector<std::size_t>{0, rhs};
      int n = 0;
      if (!(error = expect_arity(op, inputs, rhs + 1)).empty() ||
          !(error = common_float_element_of(op, inputs, floats, &element))
               .empty() ||
          !(error = expect_square_matrix(op, 0, "the factor lu", inputs[0], 1,
                                         9, &n))
               .empty() ||
          !(error = expect_i32_shape(op, 1, "the permutation", inputs[1], {n}))
               .empty() ||
          (scaled && !(error = expect_shape(op, 2, "the row scale", inputs[2],
                                            {n})).empty()) ||
          (scaled && !(error = expect_shape(op, 3, "the column scale",
                                            inputs[3], {n})).empty()) ||
          !(error = expect_i32_shape(op, rhs - 1, "the status",
                                     inputs[rhs - 1], {}))
               .empty()) {
        return error;
      }
      const auto shape = shape_of(inputs[rhs]);
      if (op == TensorOp::lu_solve_mat || (!scaled && shape.size() == 2)) {
        if (shape.size() != 2 || shape[0] != n || shape[1] < 1 || shape[1] > 9)
          return fmt::format(
              "{} needs a {}-row RHS with 1 to 9 columns, got {}", op_name(op),
              n, describe(inputs[rhs]));
      } else if (!(error = expect_shape(op, rhs, "the right-hand side",
                                        inputs[rhs], {n}))
                      .empty()) {
        return error;
      }
      outputs->push_back(inputs[rhs]);
      return "";
    }
    case TensorOp::lu_factor_solve_vec: {
      // Inputs: the square matrix of order 2 to 5, the pivot tolerance and
      // the right-hand side. Outputs: x and the status.
      int n = 0;
      if (!(error = expect_arity(op, inputs, 3)).empty() ||
          !(error = common_float_element(op, inputs, &element)).empty() ||
          !(error =
                expect_square_matrix(op, 0, "the matrix", inputs[0], 2, 5, &n))
               .empty() ||
          !(error = expect_scalar(op, 1, "the pivot tolerance", inputs[1]))
               .empty() ||
          !(error = expect_shape(op, 2, "the right-hand side", inputs[2], {n}))
               .empty()) {
        return error;
      }
      outputs->push_back(tensor({n}, element));
      outputs->push_back(PrimitiveType::i32);
      return "";
    }
    case TensorOp::lu_row_scaled_solve: {
      // Inputs: the square matrix, the pivot tolerance, the right-hand-side
      // matrix and the i32 flag for its columns after the first. Outputs: X
      // and the status.
      int n = 0;
      if (!(error = expect_arity(op, inputs, 4)).empty() ||
          !(error = common_float_element_of(op, inputs, {0, 1, 2}, &element))
               .empty() ||
          !(error =
                expect_square_matrix(op, 0, "the matrix", inputs[0], 1, 9, &n))
               .empty() ||
          !(error = expect_scalar(op, 1, "the pivot tolerance", inputs[1]))
               .empty() ||
          !(error = expect_i32_shape(op, 3, "the column flag", inputs[3], {}))
               .empty()) {
        return error;
      }
      const auto shape = shape_of(inputs[2]);
      if (shape.size() != 2 || shape[0] != n || shape[1] < 1 || shape[1] > 10)
        return fmt::format(
            "{} needs a {}-row RHS with 1 to 10 columns, got {}", op_name(op),
            n, describe(inputs[2]));
      outputs->push_back(inputs[2]);
      outputs->push_back(PrimitiveType::i32);
      return "";
    }
    // Triangular solve.
    case TensorOp::triangular_solve: {
      // Inputs: the matrix, the right-hand side, the diagonal tolerance and
      // the flags (lower | trans << 1 | unit_diagonal << 2). Outputs: x and
      // the status.
      int n = 0;
      if (!(error = expect_arity(op, inputs, 4)).empty() ||
          !(error = common_float_element_of(op, inputs, {0, 1, 2}, &element))
               .empty() ||
          !(error = expect_square_matrix(op, 0, "A", inputs[0], 1, 16, &n))
               .empty() ||
          !(error = expect_shape(op, 1, "b", inputs[1], {n})).empty() ||
          !(error = expect_scalar(op, 2, "diag_tol", inputs[2])).empty() ||
          !(error = expect_i32_shape(op, 3, "flags", inputs[3], {})).empty()) {
        return error;
      }
      outputs->push_back(tensor({n}, element));
      outputs->push_back(PrimitiveType::i32);
      return "";
    }
    // Cholesky.
    case TensorOp::cholesky_factor: {
      constexpr int kMaxCholeskyOrder = 32;
      int n = 0;
      if (!(error = expect_arity(op, inputs, 2)).empty() ||
          !(error = common_float_element(op, inputs, &element)).empty() ||
          !(error = expect_square_matrix(op, 0, "the matrix A", inputs[0], 1,
                                         kMaxCholeskyOrder, &n))
               .empty() ||
          !(error = expect_scalar(op, 1, "the diagonal tolerance", inputs[1]))
               .empty()) {
        return error;
      }
      outputs->push_back(tensor({n, n}, element));
      outputs->push_back(PrimitiveType::i32);
      return "";
    }
    case TensorOp::cholesky_solve_vec: {
      constexpr int kMaxCholeskyOrder = 32;
      int n = 0;
      if (!(error = expect_arity(op, inputs, 3)).empty() ||
          !(error = common_float_element_of(op, inputs, {0, 2}, &element))
               .empty() ||
          !(error = expect_square_matrix(op, 0, "the factor L", inputs[0], 1,
                                         kMaxCholeskyOrder, &n))
               .empty() ||
          !(error = expect_i32_shape(op, 1, "the status", inputs[1], {}))
               .empty() ||
          !(error = expect_shape(op, 2, "the right-hand side", inputs[2], {n}))
               .empty()) {
        return error;
      }
      outputs->push_back(tensor({n}, element));
      return "";
    }
    // Bounded symmetric eigenvalues and least squares. The matrix is an
    // n x n container with 1 <= n <= 9; the order of its active leading block
    // is an i32 operand read at run time.
    case TensorOp::sym_eigvals_bounded: {
      // Inputs: the matrix and the active order. Outputs: the eigenvalues
      // (n-vector) and the status.
      constexpr int kMaxSymBoundedOrder = 9;
      int n = 0;
      if (!(error = expect_arity(op, inputs, 2)).empty() ||
          !(error = common_float_element_of(op, inputs, {0}, &element))
               .empty() ||
          !(error = expect_square_matrix(op, 0, "the matrix A", inputs[0], 1,
                                         kMaxSymBoundedOrder, &n))
               .empty() ||
          !(error = expect_i32_shape(op, 1, "the active order", inputs[1], {}))
               .empty()) {
        return error;
      }
      outputs->push_back(tensor({n}, element));
      outputs->push_back(PrimitiveType::i32);
      return "";
    }
    case TensorOp::sym_lstsq_bounded: {
      // Inputs: the matrix, the right-hand side (n-vector), the relative
      // cutoff rcond (scalar of the element type) and the active order.
      // Outputs: the solution (n-vector), the rank and the status.
      constexpr int kMaxSymBoundedOrder = 9;
      int n = 0;
      if (!(error = expect_arity(op, inputs, 4)).empty() ||
          !(error = common_float_element_of(op, inputs, {0, 1, 2}, &element))
               .empty() ||
          !(error = expect_square_matrix(op, 0, "the matrix A", inputs[0], 1,
                                         kMaxSymBoundedOrder, &n))
               .empty() ||
          !(error = expect_shape(op, 1, "the right-hand side", inputs[1], {n}))
               .empty() ||
          !(error = expect_scalar(op, 2, "rcond", inputs[2])).empty() ||
          !(error = expect_i32_shape(op, 3, "the active order", inputs[3], {}))
               .empty()) {
        return error;
      }
      outputs->push_back(tensor({n}, element));
      outputs->push_back(PrimitiveType::i32);
      outputs->push_back(PrimitiveType::i32);
      return "";
    }
    // Generated operations are checked from their signatures above.
    default:
      break;
  }
  return fmt::format("ti.nw operation id {} is not known",
                     static_cast<int>(op));
}

DataType op_element_type(TensorOp op, const std::vector<DataType> &inputs) {
  TI_ASSERT(!inputs.empty());
  return element_of(inputs[0]);
}

std::vector<int> native_static_args(TensorOp op,
                                    const std::vector<DataType> &inputs) {
  switch (op) {
    case TensorOp::abi_probe_affine: {
      if (auto *t = inputs[0]->cast<TensorType>()) {
        return {t->get_num_elements()};
      }
      return {1};
    }
    case TensorOp::abi_probe_factor:
      return {shape_of(inputs[0])[0]};
    // LU order and matrix right-hand-side dimensions.
    case TensorOp::lu_factor_equilibrated:
    case TensorOp::lu_solve_vec:
    case TensorOp::lu_factor_unscaled:
    case TensorOp::lu_factor_solve_vec:
    case TensorOp::lu_factor_rolled:
    case TensorOp::lu_solve_vec_rolled:
      return {shape_of(inputs[0])[0]};
    case TensorOp::lu_solve_mat:
      return shape_of(inputs[5]);
    case TensorOp::lu_row_scaled_solve:
      return shape_of(inputs[2]);
    case TensorOp::lu_solve_unscaled: {
      const auto shape = shape_of(inputs[3]);
      return {shape[0], shape.size() == 1 ? 1 : shape[1]};
    }
    // Triangular solve.
    case TensorOp::triangular_solve:
      return {shape_of(inputs[0])[0]};
    // Cholesky: the order n.
    case TensorOp::cholesky_factor:
    case TensorOp::cholesky_solve_vec:
      return {shape_of(inputs[0])[0]};
    // Bounded symmetric eigenvalues and least squares: the order n of the
    // matrix container.
    case TensorOp::sym_eigvals_bounded:
    case TensorOp::sym_lstsq_bounded:
      return {shape_of(inputs[0])[0]};
    default:
      return {};
  }
}

std::string native_symbol(TensorOp op, DataType element_type) {
  return fmt::format("nw_{}_{}", op_name(op), data_type_name(element_type));
}

bool native_outline_by_default(TensorOp op, Arch arch) {
  // A generated body has no loops or arrays of its own, only scalars and
  // branches, so inlined its operands, intermediate values and results are
  // registers. On CUDA it is inlined: a call would pass every operand and
  // result through local memory. On the CPU its row says whether it is a
  // call: a small body is inlined, because the call and the frame traffic
  // cost more than its arithmetic (a 3x3 inverse ran 1.1 to 1.7 times slower
  // as a call), and a large one stays a call, which costs a few per cent and
  // keeps one copy of the body per kernel (see _native_table.py). Flags are
  // a constant of the caller, so an inlined body keeps one side of each
  // choice they make; a call tests the bits at run time.
  if (const auto *entry = generated_op(op)) {
    return arch != Arch::cuda && entry->cpu_call;
  }
  switch (op) {
    // The full body keeps its loops and two 81-element temporaries, so it
    // stays a call that LLVM optimizes once per module.
    case TensorOp::tensor4_transform_full:
      return true;
    // The mode-2 body has the same shape as the full body (rolled loops over
    // the 81 entries and an 81-element temporary), so it stays a call for the
    // same reason; inlined, it would add a copy of the body at every call
    // site.
    case TensorOp::tensor4_mode2:
      return true;
    // The Mandel body is straight-line code with no temporaries in memory
    // once its loops are unrolled. As a call, its operands and results pass
    // through a per-thread stack frame of the caller (81 elements per call
    // of the Mandel transform, 117 of its accumulating form: out, acc and C
    // with 36 each, A with 9).
    // On CUDA that frame is local memory, which is expensive, so the body is
    // inlined there and the operands stay in registers. On the CPU the frame
    // traffic is cheap, the outlined body is not slower than the inlined
    // one, and inlining adds a copy of the body (several hundred
    // instructions) at every call site, so it stays a call. A call and an
    // inlined body are compiled for the same target (on a CPU backend the
    // host, see TaichiLLVMContext::link_nw_native_bodies), so for operands not
    // known at compile time the choice does not change results. An inlined
    // body may see constant operands, whose multiply-adds LLVM folds as fused
    // operations; where the target does not fuse them at run time (CUDA
    // without fast math, an x86 host without FMA), results can then differ
    // in the last bits.
    // The accumulating form has the same body plus 36 operand loads, so it
    // follows the same rule.
    case TensorOp::tensor4_transform_mandel:
    case TensorOp::tensor4_transform_mandel_acc:
      return arch != Arch::cuda;
    // The compensated steps are small, but they stay calls so that the
    // caller's fast-math instructions (the final sum + compensation) only
    // see values loaded from the output variables, never the arithmetic of
    // the step. The step's own instructions carry no fast-math flags whether
    // or not it is inlined. Inlined on CUDA with fast math, an addition of
    // the step may be fused with a product that the caller computes for the
    // term (see runtime_module/nw_tensor_ops.h).
    case TensorOp::compensated_kahan_step:
    case TensorOp::compensated_neumaier_step:
      return true;
    // LU (factorization, scaled and unscaled, and every solve) is inlined on
    // every backend. Isolated factor and solve kernels of orders 6, 7 and 9
    // ran faster inlined than as calls on CUDA and on the CPU, with the same
    // first-launch time. A call passes the operands through a per-thread
    // frame of the caller, local memory on CUDA. Inlining adds a copy of the
    // body at every call site, so the compile time of a kernel grows with its
    // number of LU call sites; the "outline" policy keeps them calls.
    // At orders 2 to 5 the solves on every backend, and the factorizations
    // on CUDA except order 5 in f32, take bodies whose operands become
    // registers only once inlined (see the table above lu_factor in
    // runtime_module/nw_tensor_ops.h). The combined factor and solve
    // and the rolled reference bodies follow the same rule, so that a
    // comparison with them compares bodies, not calling forms.
    case TensorOp::lu_factor_equilibrated:
    case TensorOp::lu_solve_vec:
    case TensorOp::lu_factor_unscaled:
    case TensorOp::lu_solve_mat:
    case TensorOp::lu_solve_unscaled:
    case TensorOp::lu_factor_solve_vec:
    case TensorOp::lu_factor_rolled:
    case TensorOp::lu_solve_vec_rolled:
    case TensorOp::lu_row_scaled_solve:
      return false;
    // Triangular solve. Up to order 6 the body is fully unrolled and keeps
    // its operands in registers once inlined; larger orders keep the row loop
    // rolled. It is inlined on CUDA and stays a call on the CPU, for the
    // reasons given for the Mandel transform.
    case TensorOp::triangular_solve:
      return arch != Arch::cuda;
    // Cholesky. For n = 3 and n = 6 the bodies are fully unrolled and keep
    // their operands in registers once inlined, so they are inlined on CUDA,
    // where an outlined call passes the operands through local memory; on
    // the CPU they stay calls, for the reasons given for the Mandel
    // transform.
    case TensorOp::cholesky_factor:
    case TensorOp::cholesky_solve_vec:
      return arch != Arch::cuda;
    // Bounded symmetric eigenvalues and least squares. The bodies iterate a
    // number of sweeps that depends on the data, over a block whose order is
    // read at run time, so their loops have no fixed trip count to unroll and
    // their work matrices (81 elements each, two for the least-squares
    // solve) stay in memory on every backend. Held in registers instead, the
    // two f64 matrices would take 324 of the 255 registers a CUDA thread can
    // use. They stay calls so that a kernel holds one copy
    // of each body whatever its number of call sites, and so that the
    // caller's fast-math instructions never see the arithmetic of the
    // rotations.
    case TensorOp::sym_eigvals_bounded:
    case TensorOp::sym_lstsq_bounded:
      return true;
    default:
      return false;
  }
}

bool native_outlined(TensorOp op, InlinePolicy policy, Arch arch) {
  switch (policy) {
    case InlinePolicy::kOutline:
      return true;
    case InlinePolicy::kInline:
      return false;
    default:
      return native_outline_by_default(op, arch);
  }
}

std::string native_identity() {
  {
    std::lock_guard<std::mutex> lock(identity_mutex);
    if (!identity_override.empty()) {
      return identity_override;
    }
  }
  return fmt::format("abi={};body={};build={}", kNativeAbiVersion,
                     TI_NW_NATIVE_BODY_SHA256, TI_COMMIT_HASH);
}

const char *native_body_sha256() {
  return TI_NW_NATIVE_BODY_SHA256;
}

void set_native_identity_override(const std::string &identity) {
  std::lock_guard<std::mutex> lock(identity_mutex);
  identity_override = identity;
}

}  // namespace taichi::lang::nw
