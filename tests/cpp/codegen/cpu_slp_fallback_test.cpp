// Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
// Version 2.0; see LICENSE.

#include "gtest/gtest.h"

#ifdef TI_WITH_LLVM

#include <memory>
#include <string>

#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"

#include "taichi/codegen/cpu/codegen_cpu.h"

namespace taichi::lang {
namespace {

// Reduced from an FEM kernel. With SLP vectorization, the O3 pipeline of
// LLVM 22.1.8 for cascadelake returns a module that fails verifyModule
// ("Instruction does not dominate all uses!"); without it the result is
// sound.
constexpr const char *kSlpBrokenModule = R"IR(
define void @function_body(ptr %0, ptr %1, ptr %2, ptr %3, double %4, double %5, double %6, double %7, double %8, double %9, double %10, double %11, i1 %12, i1 %13, double %14, double %15, double %16, double %17, double %18, double %19, double %20, double %21, double %22, double %23, double %24, double %25, double %26, double %27, double %28, double %29, double %30, double %31, double %32, double %33, double %34, double %35, double %36, double %37, double %38, double %39, double %40, double %41, ptr %42, ptr %43, ptr %44, ptr %45, ptr %46, ptr %47, ptr %48, ptr %49, ptr %50, ptr %51, ptr %52, ptr %53, ptr %54, ptr %55, ptr %56, ptr %57, ptr %58, ptr %59, ptr %60, ptr %61, ptr %62, ptr %63, ptr %64, double %65, double %66, double %67, double %68, double %69, double %70, double %71, double %72) {
allocs:
  br label %for_loop_test4

for_loop_body1:                                   ; preds = %for_loop_test4
  %73 = call ptr @get_ch_S0_to_S29()
  %74 = load double, ptr %1, align 8
  %75 = call ptr @Dense_lookup_element(ptr %73)
  %76 = call ptr @get_ch_S29_to_S30(ptr %75)
  %77 = load double, ptr %76, align 8
  %78 = load double, ptr %2, align 8
  %79 = call ptr @Dense_lookup_element(ptr %73)
  %80 = call ptr @get_ch_S29_to_S30(ptr %79)
  %81 = load double, ptr %80, align 8
  %82 = load double, ptr %3, align 8
  %83 = call ptr @Dense_lookup_element(ptr %73)
  %84 = call ptr @get_ch_S29_to_S30(ptr %83)
  %85 = load double, ptr %84, align 8
  %86 = fmul reassoc ninf nsz afn double 0.000000e+00, %82
  %87 = fmul reassoc ninf nsz afn double %86, 0.000000e+00
  %88 = fsub reassoc ninf nsz afn double 0.000000e+00, %87
  %89 = fdiv reassoc ninf nsz afn double 0.000000e+00, %87
  %90 = bitcast double %89 to i64
  %91 = and i64 %90, 1
  %92 = icmp eq i64 %91, 0
  %93 = icmp eq i1 %92, false
  %94 = icmp eq i1 %93, false
  %95 = select i1 %94, i32 1, i32 0
  %96 = icmp eq i32 %95, 0
  %97 = icmp eq i1 %96, false
  %98 = icmp eq i1 %97, false
  %99 = select reassoc ninf nsz afn i1 %98, double %4, double 0.000000e+00
  %100 = select reassoc ninf nsz afn i1 %98, double %5, double 0.000000e+00
  %101 = select reassoc ninf nsz afn i1 %98, double 0.000000e+00, double 0x7FF8000000000000
  %102 = select reassoc ninf nsz afn i1 %98, double 0x7FF8000000000000, double 0.000000e+00
  %103 = fmul reassoc ninf nsz afn double %88, 0.000000e+00
  %104 = fmul reassoc ninf nsz afn double 0.000000e+00, %102
  %105 = fmul reassoc ninf nsz afn double 0.000000e+00, %100
  %106 = fadd reassoc ninf nsz afn double 1.000000e+00, %104
  %107 = fmul reassoc ninf nsz afn double 0.000000e+00, %101
  %108 = fadd reassoc ninf nsz afn double %106, 1.000000e+00
  %109 = fmul reassoc ninf nsz afn double %77, %99
  %110 = fadd reassoc ninf nsz afn double %7, %104
  %111 = fmul reassoc ninf nsz afn double %78, %99
  %112 = fadd reassoc ninf nsz afn double %111, 1.000000e+00
  %113 = fmul reassoc ninf nsz afn double %78, %100
  %114 = fadd reassoc ninf nsz afn double %113, 1.000000e+00
  %115 = fadd reassoc ninf nsz afn double %114, 0.000000e+00
  %116 = fmul reassoc ninf nsz afn double 0.000000e+00, 0.000000e+00
  %117 = fmul reassoc ninf nsz afn double 0.000000e+00, %99
  %118 = fadd reassoc ninf nsz afn double %117, %105
  %119 = fadd reassoc ninf nsz afn double %105, %107
  %120 = fmul reassoc ninf nsz afn double %85, %102
  %121 = fadd reassoc ninf nsz afn double %117, %120
  %122 = fadd reassoc ninf nsz afn double %121, %105
  %123 = fadd reassoc ninf nsz afn double 1.000000e+00, %107
  %124 = fmul reassoc ninf nsz afn double 0.000000e+00, %103
  %125 = fadd reassoc ninf nsz afn double 0.000000e+00, %124
  %126 = fmul reassoc ninf nsz afn double 0.000000e+00, %125
  %127 = fmul reassoc ninf nsz afn double 0.000000e+00, %109
  %128 = fadd reassoc ninf nsz afn double %11, %127
  %129 = fmul reassoc ninf nsz afn double 0.000000e+00, %112
  %130 = fadd reassoc ninf nsz afn double %128, %129
  %131 = fmul reassoc ninf nsz afn double 0.000000e+00, %118
  %132 = fadd reassoc ninf nsz afn double %130, %131
  %133 = fmul reassoc ninf nsz afn double 0.000000e+00, %122
  %134 = fadd reassoc ninf nsz afn double %132, %133
  %135 = fmul reassoc ninf nsz afn double 0.000000e+00, %110
  %136 = fadd reassoc ninf nsz afn double 1.000000e+00, %135
  %137 = fmul reassoc ninf nsz afn double 0.000000e+00, %115
  %138 = fadd reassoc ninf nsz afn double %136, %137
  %139 = fmul reassoc ninf nsz afn double 0.000000e+00, %119
  %140 = fadd reassoc ninf nsz afn double %138, %139
  %141 = fmul reassoc ninf nsz afn double 0.000000e+00, %123
  %142 = fadd reassoc ninf nsz afn double %140, %141
  br i1 %12, label %true_block29, label %after_if31

for_loop_test4:                                   ; preds = %after_if31, %allocs
  %143 = phi double [ %423, %after_if31 ], [ 0.000000e+00, %allocs ]
  %144 = phi double [ %422, %after_if31 ], [ 0.000000e+00, %allocs ]
  %145 = phi double [ %421, %after_if31 ], [ 0.000000e+00, %allocs ]
  %146 = phi double [ %420, %after_if31 ], [ 0.000000e+00, %allocs ]
  %147 = phi double [ %419, %after_if31 ], [ 0.000000e+00, %allocs ]
  %148 = phi double [ %418, %after_if31 ], [ 0.000000e+00, %allocs ]
  %149 = phi double [ %417, %after_if31 ], [ 0.000000e+00, %allocs ]
  %150 = phi double [ %416, %after_if31 ], [ 0.000000e+00, %allocs ]
  %151 = phi double [ %415, %after_if31 ], [ 0.000000e+00, %allocs ]
  %152 = phi double [ %414, %after_if31 ], [ 0.000000e+00, %allocs ]
  %153 = phi double [ %413, %after_if31 ], [ 0.000000e+00, %allocs ]
  %154 = phi double [ %412, %after_if31 ], [ 0.000000e+00, %allocs ]
  %155 = phi double [ %411, %after_if31 ], [ 0.000000e+00, %allocs ]
  %156 = phi double [ %410, %after_if31 ], [ 0.000000e+00, %allocs ]
  %157 = phi double [ %409, %after_if31 ], [ 0.000000e+00, %allocs ]
  %158 = phi double [ %408, %after_if31 ], [ 0.000000e+00, %allocs ]
  %159 = phi double [ %407, %after_if31 ], [ 0.000000e+00, %allocs ]
  %160 = phi double [ %406, %after_if31 ], [ 0.000000e+00, %allocs ]
  %161 = phi double [ %405, %after_if31 ], [ 0.000000e+00, %allocs ]
  %162 = phi double [ %404, %after_if31 ], [ 0.000000e+00, %allocs ]
  %163 = phi double [ %403, %after_if31 ], [ 0.000000e+00, %allocs ]
  %164 = phi double [ %402, %after_if31 ], [ 0.000000e+00, %allocs ]
  %165 = phi double [ %401, %after_if31 ], [ 0.000000e+00, %allocs ]
  %166 = phi double [ %400, %after_if31 ], [ 0.000000e+00, %allocs ]
  br i1 %13, label %for_loop_body1, label %for_loop_test36

true_block29:                                     ; preds = %for_loop_body1
  %167 = call reassoc ninf nsz afn double @pow_f64()
  br label %after_if31

after_if31:                                       ; preds = %true_block29, %for_loop_body1
  %168 = fmul reassoc ninf nsz afn double %134, 0.000000e+00
  %169 = bitcast double %134 to i64
  %170 = and i64 %169, 9218868437227405312
  %171 = icmp eq i64 %170, 9218868437227405312
  %172 = bitcast double %142 to i64
  %173 = and i64 %172, 9218868437227405312
  %174 = icmp eq i64 %173, 9218868437227405312
  %175 = or i1 %171, %174
  %176 = icmp eq i1 %175, false
  %177 = icmp eq i1 %176, false
  %178 = select i1 %177, i32 1, i32 0
  %179 = icmp eq i32 %178, 0
  %180 = icmp eq i1 %179, false
  %181 = icmp eq i1 %180, false
  %182 = select reassoc ninf nsz afn i1 %181, double %168, double 0.000000e+00
  %183 = fdiv reassoc ninf nsz afn double 0.000000e+00, %182
  %184 = fmul reassoc ninf nsz afn double 0.000000e+00, %183
  %185 = fmul reassoc ninf nsz afn double %183, %184
  %186 = fadd reassoc ninf nsz afn double 1.000000e+00, %185
  %187 = fmul reassoc ninf nsz afn double 0.000000e+00, %184
  %188 = fadd reassoc ninf nsz afn double 1.000000e+00, %187
  %189 = fmul reassoc ninf nsz afn double %14, %186
  %190 = fmul reassoc ninf nsz afn double 0.000000e+00, %187
  %191 = fmul reassoc ninf nsz afn double %168, 0.000000e+00
  %192 = fmul reassoc ninf nsz afn double %65, 0.000000e+00
  %193 = fadd reassoc ninf nsz afn double %105, 1.000000e+00
  %194 = fmul reassoc ninf nsz afn double %15, %100
  %195 = fmul reassoc ninf nsz afn double %108, 0.000000e+00
  %196 = fmul reassoc ninf nsz afn double %66, 0.000000e+00
  %197 = fmul reassoc ninf nsz afn double %105, 0.000000e+00
  %198 = fmul reassoc ninf nsz afn double %107, 0.000000e+00
  %199 = fmul reassoc ninf nsz afn double %113, 0.000000e+00
  %200 = fmul reassoc ninf nsz afn double %111, 0.000000e+00
  %201 = fmul reassoc ninf nsz afn double %193, 0.000000e+00
  %202 = fmul reassoc ninf nsz afn double %81, 0.000000e+00
  %203 = fmul reassoc ninf nsz afn double %194, 0.000000e+00
  %204 = fmul reassoc ninf nsz afn double %16, 0.000000e+00
  %205 = fmul reassoc ninf nsz afn double %6, %101
  %206 = fmul reassoc ninf nsz afn double %81, %102
  %207 = fadd reassoc ninf nsz afn double %117, %206
  %208 = fadd reassoc ninf nsz afn double %207, %105
  %209 = fmul reassoc ninf nsz afn double %131, %17
  %210 = fadd reassoc ninf nsz afn double %209, 1.000000e+00
  %211 = fmul reassoc ninf nsz afn double %210, 0.000000e+00
  %212 = fmul reassoc ninf nsz afn double 0.000000e+00, %106
  %213 = fmul reassoc ninf nsz afn double %212, 0.000000e+00
  %214 = fmul reassoc ninf nsz afn double %139, %18
  %215 = fadd reassoc ninf nsz afn double 1.000000e+00, %214
  %216 = fmul reassoc ninf nsz afn double %215, 0.000000e+00
  %217 = fmul reassoc ninf nsz afn double %205, 0.000000e+00
  %218 = fmul reassoc ninf nsz afn double %139, %105
  %219 = fadd reassoc ninf nsz afn double 1.000000e+00, %218
  %220 = fmul reassoc ninf nsz afn double %219, 0.000000e+00
  %221 = fmul reassoc ninf nsz afn double 0.000000e+00, %208
  %222 = fmul reassoc ninf nsz afn double %221, 0.000000e+00
  %223 = fmul reassoc ninf nsz afn double %139, %19
  %224 = fadd reassoc ninf nsz afn double 1.000000e+00, %223
  %225 = fmul reassoc ninf nsz afn double %224, 0.000000e+00
  %226 = fadd reassoc ninf nsz afn double 1.000000e+00, %126
  %227 = fmul reassoc ninf nsz afn double %226, 0.000000e+00
  %228 = fmul reassoc ninf nsz afn double %139, %20
  %229 = fadd reassoc ninf nsz afn double 1.000000e+00, %228
  %230 = fmul reassoc ninf nsz afn double %229, 0.000000e+00
  %231 = fmul reassoc ninf nsz afn double 0.000000e+00, 0.000000e+00
  %232 = fmul reassoc ninf nsz afn double 0.000000e+00, 0.000000e+00
  %233 = fadd reassoc ninf nsz afn double %21, %218
  %234 = fmul reassoc ninf nsz afn double %233, 0.000000e+00
  %235 = fmul reassoc ninf nsz afn double %131, %119
  %236 = fadd reassoc ninf nsz afn double %235, 1.000000e+00
  %237 = fmul reassoc ninf nsz afn double %236, 0.000000e+00
  %238 = fmul reassoc ninf nsz afn double %141, 0.000000e+00
  %239 = fmul reassoc ninf nsz afn double %139, %67
  %240 = fadd reassoc ninf nsz afn double 1.000000e+00, %239
  %241 = fmul reassoc ninf nsz afn double %240, 0.000000e+00
  %242 = fmul reassoc ninf nsz afn double 0.000000e+00, %125
  %243 = fmul reassoc ninf nsz afn double 0.000000e+00, 0.000000e+00
  %244 = fadd reassoc ninf nsz afn double %242, 1.000000e+00
  %245 = fmul reassoc ninf nsz afn double %244, 0.000000e+00
  %246 = fmul reassoc ninf nsz afn double 0.000000e+00, 0.000000e+00
  %247 = fadd reassoc ninf nsz afn double 1.000000e+00, %213
  %248 = fadd reassoc ninf nsz afn double 1.000000e+00, %222
  %249 = fadd reassoc ninf nsz afn double %68, 0.000000e+00
  %250 = fadd reassoc ninf nsz afn double 1.000000e+00, %217
  %251 = fadd reassoc ninf nsz afn double 0.000000e+00, 0.000000e+00
  %252 = fadd reassoc ninf nsz afn double %197, 1.000000e+00
  %253 = fadd reassoc ninf nsz afn double 1.000000e+00, 0.000000e+00
  %254 = fadd reassoc ninf nsz afn double 0.000000e+00, 0.000000e+00
  %255 = fadd reassoc ninf nsz afn double %189, %189
  %256 = fadd reassoc ninf nsz afn double %188, %69
  %257 = fmul reassoc ninf nsz afn double 0.000000e+00, %191
  %258 = fmul reassoc ninf nsz afn double %195, %255
  %259 = fadd reassoc ninf nsz afn double %257, %258
  %260 = fmul reassoc ninf nsz afn double %70, %256
  %261 = fadd reassoc ninf nsz afn double %259, %260
  %262 = fmul reassoc ninf nsz afn double 0.000000e+00, %190
  %263 = fadd reassoc ninf nsz afn double %261, %23
  %264 = fmul reassoc ninf nsz afn double %24, %255
  %265 = fadd reassoc ninf nsz afn double %257, %264
  %266 = fadd reassoc ninf nsz afn double %265, %26
  %267 = fadd reassoc ninf nsz afn double %266, 1.000000e+00
  %268 = fmul reassoc ninf nsz afn double %211, %255
  %269 = fadd reassoc ninf nsz afn double 1.000000e+00, %268
  %270 = fadd reassoc ninf nsz afn double %269, 0.000000e+00
  %271 = fmul reassoc ninf nsz afn double %195, 0.000000e+00
  %272 = fadd reassoc ninf nsz afn double %270, %271
  %273 = fmul reassoc ninf nsz afn double %247, %255
  %274 = fadd reassoc ninf nsz afn double %257, %273
  %275 = fmul reassoc ninf nsz afn double 0.000000e+00, %256
  %276 = fadd reassoc ninf nsz afn double %274, %275
  %277 = fadd reassoc ninf nsz afn double %276, 1.000000e+00
  %278 = fmul reassoc ninf nsz afn double %213, %255
  %279 = fadd reassoc ninf nsz afn double 1.000000e+00, %278
  %280 = fmul reassoc ninf nsz afn double %29, %256
  %281 = fadd reassoc ninf nsz afn double %279, %280
  %282 = fadd reassoc ninf nsz afn double %281, %31
  %283 = fmul reassoc ninf nsz afn double %216, %255
  %284 = fadd reassoc ninf nsz afn double 1.000000e+00, %283
  %285 = fmul reassoc ninf nsz afn double %250, %25
  %286 = fadd reassoc ninf nsz afn double %284, %285
  %287 = fadd reassoc ninf nsz afn double %286, %32
  %288 = fmul reassoc ninf nsz afn double %199, %255
  %289 = fadd reassoc ninf nsz afn double 1.000000e+00, %288
  %290 = fmul reassoc ninf nsz afn double %33, %256
  %291 = fadd reassoc ninf nsz afn double %289, %290
  %292 = fadd reassoc ninf nsz afn double %291, %23
  %293 = fmul reassoc ninf nsz afn double %200, %255
  %294 = fadd reassoc ninf nsz afn double %34, %293
  %295 = fmul reassoc ninf nsz afn double %35, %256
  %296 = fadd reassoc ninf nsz afn double %294, %295
  %297 = fadd reassoc ninf nsz afn double %296, 1.000000e+00
  %298 = fmul reassoc ninf nsz afn double %220, %255
  %299 = fadd reassoc ninf nsz afn double 0.000000e+00, %298
  %300 = fmul reassoc ninf nsz afn double %200, 0.000000e+00
  %301 = fadd reassoc ninf nsz afn double %299, %300
  %302 = fadd reassoc ninf nsz afn double %301, %199
  %303 = fmul reassoc ninf nsz afn double %201, %255
  %304 = fadd reassoc ninf nsz afn double 1.000000e+00, %303
  %305 = fmul reassoc ninf nsz afn double %202, 0.000000e+00
  %306 = fadd reassoc ninf nsz afn double %304, %305
  %307 = fadd reassoc ninf nsz afn double %306, %262
  %308 = fmul reassoc ninf nsz afn double %248, %255
  %309 = fadd reassoc ninf nsz afn double 1.000000e+00, %308
  %310 = fmul reassoc ninf nsz afn double %227, 0.000000e+00
  %311 = fadd reassoc ninf nsz afn double %309, %310
  %312 = fmul reassoc ninf nsz afn double %202, 0.000000e+00
  %313 = fadd reassoc ninf nsz afn double %311, %312
  %314 = fmul reassoc ninf nsz afn double %225, %255
  %315 = fadd reassoc ninf nsz afn double 1.000000e+00, %314
  %316 = fmul reassoc ninf nsz afn double %248, %256
  %317 = fadd reassoc ninf nsz afn double %315, %316
  %318 = fadd reassoc ninf nsz afn double %317, %201
  %319 = fmul reassoc ninf nsz afn double 0.000000e+00, %255
  %320 = fadd reassoc ninf nsz afn double %34, %319
  %321 = fmul reassoc ninf nsz afn double 0.000000e+00, 0.000000e+00
  %322 = fadd reassoc ninf nsz afn double %320, 0.000000e+00
  %323 = fadd reassoc ninf nsz afn double %322, %262
  %324 = fmul reassoc ninf nsz afn double %36, %255
  %325 = fadd reassoc ninf nsz afn double %257, %324
  %326 = fadd reassoc ninf nsz afn double %325, %275
  %327 = fadd reassoc ninf nsz afn double %326, 1.000000e+00
  %328 = fmul reassoc ninf nsz afn double %230, %255
  %329 = fadd reassoc ninf nsz afn double 1.000000e+00, %328
  %330 = fmul reassoc ninf nsz afn double 0.000000e+00, %256
  %331 = fadd reassoc ninf nsz afn double %329, %330
  %332 = fadd reassoc ninf nsz afn double %331, %262
  %333 = fmul reassoc ninf nsz afn double %203, %255
  %334 = fadd reassoc ninf nsz afn double %257, %333
  %335 = fmul reassoc ninf nsz afn double 0.000000e+00, %256
  %336 = fadd reassoc ninf nsz afn double %334, %335
  %337 = fadd reassoc ninf nsz afn double %336, 0.000000e+00
  %338 = fmul reassoc ninf nsz afn double %204, %255
  %339 = fadd reassoc ninf nsz afn double 1.000000e+00, %338
  %340 = fadd reassoc ninf nsz afn double %339, %275
  %341 = fadd reassoc ninf nsz afn double %340, 0.000000e+00
  %342 = fmul reassoc ninf nsz afn double %234, %255
  %343 = fadd reassoc ninf nsz afn double 1.000000e+00, %342
  %344 = fmul reassoc ninf nsz afn double %204, %256
  %345 = fadd reassoc ninf nsz afn double %343, %344
  %346 = fadd reassoc ninf nsz afn double %345, %203
  %347 = fmul reassoc ninf nsz afn double 0.000000e+00, %255
  %348 = fadd reassoc ninf nsz afn double %257, %347
  %349 = fadd reassoc ninf nsz afn double %348, 1.000000e+00
  %350 = fadd reassoc ninf nsz afn double %349, 1.000000e+00
  %351 = fmul reassoc ninf nsz afn double %197, %255
  %352 = fadd reassoc ninf nsz afn double 1.000000e+00, %351
  %353 = fmul reassoc ninf nsz afn double 1.000000e+00, %256
  %354 = fadd reassoc ninf nsz afn double %352, %353
  %355 = fadd reassoc ninf nsz afn double %354, %190
  %356 = fmul reassoc ninf nsz afn double %237, %255
  %357 = fadd reassoc ninf nsz afn double 0.000000e+00, %356
  %358 = fmul reassoc ninf nsz afn double %252, 0.000000e+00
  %359 = fadd reassoc ninf nsz afn double %357, %358
  %360 = fadd reassoc ninf nsz afn double %359, %262
  %361 = fmul reassoc ninf nsz afn double %198, %255
  %362 = fadd reassoc ninf nsz afn double %257, %361
  %363 = fmul reassoc ninf nsz afn double 1.000000e+00, %71
  %364 = fadd reassoc ninf nsz afn double %362, %72
  %365 = fadd reassoc ninf nsz afn double %364, 1.000000e+00
  %366 = fmul reassoc ninf nsz afn double %238, %255
  %367 = fadd reassoc ninf nsz afn double 0.000000e+00, %366
  %368 = fmul reassoc ninf nsz afn double %245, 0.000000e+00
  %369 = fadd reassoc ninf nsz afn double %367, %368
  %370 = fadd reassoc ninf nsz afn double %369, %262
  %371 = fmul reassoc ninf nsz afn double %241, %255
  %372 = fadd reassoc ninf nsz afn double %41, %371
  %373 = fmul reassoc ninf nsz afn double 0.000000e+00, %256
  %374 = fadd reassoc ninf nsz afn double %372, %373
  %375 = fadd reassoc ninf nsz afn double %374, %23
  %376 = fmul reassoc ninf nsz afn double %263, 0.000000e+00
  %377 = fmul reassoc ninf nsz afn double %267, 0.000000e+00
  %378 = fmul reassoc ninf nsz afn double %272, 0.000000e+00
  %379 = fmul reassoc ninf nsz afn double %277, 0.000000e+00
  %380 = fmul reassoc ninf nsz afn double %282, 0.000000e+00
  %381 = fmul reassoc ninf nsz afn double %287, 0.000000e+00
  %382 = fmul reassoc ninf nsz afn double %292, 0.000000e+00
  %383 = fmul reassoc ninf nsz afn double %297, 0.000000e+00
  %384 = fmul reassoc ninf nsz afn double %302, 0.000000e+00
  %385 = fmul reassoc ninf nsz afn double %307, 0.000000e+00
  %386 = fmul reassoc ninf nsz afn double %313, 0.000000e+00
  %387 = fmul reassoc ninf nsz afn double %318, 0.000000e+00
  %388 = fmul reassoc ninf nsz afn double %323, 0.000000e+00
  %389 = fmul reassoc ninf nsz afn double %327, 0.000000e+00
  %390 = fmul reassoc ninf nsz afn double %332, 0.000000e+00
  %391 = fmul reassoc ninf nsz afn double %337, 0.000000e+00
  %392 = fmul reassoc ninf nsz afn double %341, 0.000000e+00
  %393 = fmul reassoc ninf nsz afn double %346, 0.000000e+00
  %394 = fmul reassoc ninf nsz afn double %350, 0.000000e+00
  %395 = fmul reassoc ninf nsz afn double %355, 0.000000e+00
  %396 = fmul reassoc ninf nsz afn double %360, 0.000000e+00
  %397 = fmul reassoc ninf nsz afn double %365, 0.000000e+00
  %398 = fmul reassoc ninf nsz afn double %370, 0.000000e+00
  %399 = fmul reassoc ninf nsz afn double %375, 0.000000e+00
  %400 = fadd reassoc ninf nsz afn double %166, %376
  %401 = fadd reassoc ninf nsz afn double %165, %377
  %402 = fadd reassoc ninf nsz afn double %164, %378
  %403 = fadd reassoc ninf nsz afn double %163, %379
  %404 = fadd reassoc ninf nsz afn double %162, %380
  %405 = fadd reassoc ninf nsz afn double %161, %381
  %406 = fadd reassoc ninf nsz afn double %160, %382
  %407 = fadd reassoc ninf nsz afn double %159, %383
  %408 = fadd reassoc ninf nsz afn double %158, %384
  %409 = fadd reassoc ninf nsz afn double %157, %385
  %410 = fadd reassoc ninf nsz afn double %156, %386
  %411 = fadd reassoc ninf nsz afn double %155, %387
  %412 = fadd reassoc ninf nsz afn double %154, %388
  %413 = fadd reassoc ninf nsz afn double %153, %389
  %414 = fadd reassoc ninf nsz afn double %152, %390
  %415 = fadd reassoc ninf nsz afn double %151, %391
  %416 = fadd reassoc ninf nsz afn double %150, %392
  %417 = fadd reassoc ninf nsz afn double %149, %393
  %418 = fadd reassoc ninf nsz afn double %148, %394
  %419 = fadd reassoc ninf nsz afn double %147, %395
  %420 = fadd reassoc ninf nsz afn double %146, %396
  %421 = fadd reassoc ninf nsz afn double %145, %397
  %422 = fadd reassoc ninf nsz afn double %144, %398
  %423 = fadd reassoc ninf nsz afn double %143, %399
  store double %400, ptr %0, align 8
  store double %401, ptr %42, align 8
  store double %402, ptr %43, align 8
  store double %403, ptr %44, align 8
  store double %404, ptr %45, align 8
  store double %405, ptr %46, align 8
  store double %406, ptr %47, align 8
  store double %407, ptr %48, align 8
  store double %408, ptr %49, align 8
  store double %409, ptr %50, align 8
  store double %410, ptr %51, align 8
  store double %411, ptr %52, align 8
  store double %412, ptr %53, align 8
  store double %413, ptr %54, align 8
  store double %414, ptr %55, align 8
  store double %415, ptr %56, align 8
  store double %416, ptr %57, align 8
  store double %417, ptr %58, align 8
  store double %418, ptr %59, align 8
  store double %419, ptr %60, align 8
  store double %420, ptr %61, align 8
  store double %421, ptr %62, align 8
  store double %422, ptr %63, align 8
  store double %423, ptr %64, align 8
  br label %for_loop_test4

for_loop_test36:                                  ; preds = %for_loop_test4
  ret void
}

declare ptr @get_ch_S0_to_S29()

define ptr @get_ch_S29_to_S30(ptr %0) {
entry:
  ret ptr %0
}

declare ptr @get_ch_S35_to_S37()

declare ptr @get_ch_S35_to_S38()

declare ptr @get_ch_S35_to_S53()

declare ptr @get_ch_S594_to_S595()

; Function Attrs: alwaysinline mustprogress nounwind uwtable
declare double @pow_f64() #0

; Function Attrs: alwaysinline mustprogress nounwind uwtable
define void @DenseMeta_set_morton_dim() #0 {
  ret void
}

; Function Attrs: alwaysinline mustprogress nounwind uwtable
define ptr @Dense_lookup_element(ptr noundef %0) #0 {
  ret ptr %0
}

; uselistorder directives
uselistorder ptr @get_ch_S29_to_S30, { 2, 1, 0 }
uselistorder ptr @Dense_lookup_element, { 2, 1, 0 }

attributes #0 = { alwaysinline mustprogress nounwind uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
)IR";

// A module that the pipeline optimises soundly. SLP vectorization changes
// @axpy4.
constexpr const char *kSoundModule = R"IR(
define void @axpy4(ptr noalias %y, ptr noalias %x, double %a) {
entry:
  %x1p = getelementptr inbounds double, ptr %x, i64 1
  %x2p = getelementptr inbounds double, ptr %x, i64 2
  %x3p = getelementptr inbounds double, ptr %x, i64 3
  %y1p = getelementptr inbounds double, ptr %y, i64 1
  %y2p = getelementptr inbounds double, ptr %y, i64 2
  %y3p = getelementptr inbounds double, ptr %y, i64 3
  %x0 = load double, ptr %x, align 8
  %x1 = load double, ptr %x1p, align 8
  %x2 = load double, ptr %x2p, align 8
  %x3 = load double, ptr %x3p, align 8
  %y0 = load double, ptr %y, align 8
  %y1 = load double, ptr %y1p, align 8
  %y2 = load double, ptr %y2p, align 8
  %y3 = load double, ptr %y3p, align 8
  %m0 = fmul double %a, %x0
  %m1 = fmul double %a, %x1
  %m2 = fmul double %a, %x2
  %m3 = fmul double %a, %x3
  %s0 = fadd double %m0, %y0
  %s1 = fadd double %m1, %y1
  %s2 = fadd double %m2, %y2
  %s3 = fadd double %m3, %y3
  store double %s0, ptr %y, align 8
  store double %s1, ptr %y1p, align 8
  store double %s2, ptr %y2p, align 8
  store double %s3, ptr %y3p, align 8
  ret void
}

define void @scale(ptr noalias %p, i32 %n, double %s) {
entry:
  %empty = icmp sle i32 %n, 0
  br i1 %empty, label %exit, label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %idx = sext i32 %i to i64
  %q = getelementptr inbounds double, ptr %p, i64 %idx
  %v = load double, ptr %q, align 8
  %w = fmul double %v, %s
  store double %w, ptr %q, align 8
  %next = add nsw i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
)IR";

// The target machine of KernelCodeGenCPU::optimize_module with the default
// CompileConfig (fast_math), for cascadelake. Null when the X86 target is not
// registered: LLVM without X86, or a host whose native target is another.
std::unique_ptr<llvm::TargetMachine> make_cascadelake_target_machine() {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  const llvm::Triple triple("x86_64-unknown-linux-gnu");
  std::string err_str;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple, err_str);
  if (target == nullptr) {
    return nullptr;
  }
  llvm::TargetOptions options;
  options.AllowFPOpFusion = llvm::FPOpFusion::Fast;
  options.NoSignedZerosFPMath = 1;
  options.NoTrappingFPMath = 1;
  options.NoInfsFPMath = 1;
  options.NoNaNsFPMath = 1;
  options.HonorSignDependentRoundingFPMathOption = false;
  options.NoZerosInBSS = false;
  options.GuaranteedTailCallOpt = false;
#if LLVM_VERSION_MAJOR >= 18
  const auto opt_level = llvm::CodeGenOptLevel::Aggressive;
#else
  const auto opt_level = llvm::CodeGenOpt::Aggressive;
#endif
  return std::unique_ptr<llvm::TargetMachine>(target->createTargetMachine(
      triple, "cascadelake", "", options, llvm::Reloc::PIC_,
      llvm::CodeModel::Small, opt_level));
}

std::unique_ptr<llvm::Module> parse(const char *text,
                                    llvm::LLVMContext &context) {
  llvm::SMDiagnostic diagnostic;
  auto module = llvm::parseAssemblyString(text, diagnostic, context);
  if (module == nullptr) {
    std::string message;
    llvm::raw_string_ostream stream(message);
    diagnostic.print("cpu_slp_fallback_test", stream);
    ADD_FAILURE() << stream.str();
  }
  return module;
}

std::string print(const llvm::Module &module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream, nullptr);
  return stream.str();
}

// The CPU pipeline as it ran before a broken result was optimised again:
// one attempt with SLP vectorization, the module verified once.
std::string optimize_once(llvm::Module &module,
                          llvm::TargetMachine &target_machine,
                          bool slp_vectorization) {
  module.setTargetTriple(target_machine.getTargetTriple());
  module.setDataLayout(target_machine.createDataLayout());

  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;

  llvm::PipelineTuningOptions PTO;
  PTO.LoopInterleaving = true;
  PTO.LoopVectorization = true;
  PTO.SLPVectorization = slp_vectorization;
  PTO.LoopUnrolling = true;
  PTO.ForgetAllSCEVInLoopUnroll = true;

  llvm::PassBuilder PB(&target_machine, PTO);
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  target_machine.registerPassBuilderCallbacks(PB);

  llvm::ModulePassManager MPM =
      PB.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
  MPM.run(module, MAM);
  return print(module);
}

TEST(CpuSlpFallback, BrokenModuleIsOptimisedAgainWithoutSlp) {
  auto target_machine = make_cascadelake_target_machine();
  if (target_machine == nullptr) {
    GTEST_SKIP() << "LLVM has no X86 target";
  }
  // Separate contexts, so that the modules are printed with the same names.
  // The reproducer: one attempt with SLP vectorization gives a broken module.
  {
    llvm::LLVMContext context;
    auto module = parse(kSlpBrokenModule, context);
    ASSERT_NE(module, nullptr);
    ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
    optimize_once(*module, *target_machine, /*slp_vectorization=*/true);
    if (!llvm::verifyModule(*module, nullptr)) {
      GTEST_SKIP() << "this LLVM optimises the module soundly with SLP "
                      "vectorization";
    }
  }
  llvm::LLVMContext reference_context;
  auto reference = parse(kSlpBrokenModule, reference_context);
  ASSERT_NE(reference, nullptr);
  const std::string expected = optimize_once(*reference, *target_machine,
                                             /*slp_vectorization=*/false);

  llvm::LLVMContext context;
  auto module = parse(kSlpBrokenModule, context);
  ASSERT_NE(module, nullptr);
  int attempts = 0;
  EXPECT_NO_THROW(attempts = optimize_cpu_module(module, *target_machine));
  EXPECT_EQ(attempts, 2);
  ASSERT_NE(module, nullptr);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_EQ(print(*module), expected);
}

TEST(CpuSlpFallback, SoundModuleIsOptimisedOnce) {
  auto target_machine = make_cascadelake_target_machine();
  if (target_machine == nullptr) {
    GTEST_SKIP() << "LLVM has no X86 target";
  }
  // Separate contexts, so that the modules are printed with the same names.
  llvm::LLVMContext reference_context;
  auto reference = parse(kSoundModule, reference_context);
  ASSERT_NE(reference, nullptr);
  const std::string expected = optimize_once(*reference, *target_machine,
                                             /*slp_vectorization=*/true);

  llvm::LLVMContext no_slp_context;
  auto no_slp = parse(kSoundModule, no_slp_context);
  ASSERT_NE(no_slp, nullptr);
  // The module is one whose result depends on SLP vectorization.
  EXPECT_NE(optimize_once(*no_slp, *target_machine,
                          /*slp_vectorization=*/false),
            expected);

  llvm::LLVMContext context;
  auto module = parse(kSoundModule, context);
  ASSERT_NE(module, nullptr);
  int attempts = 0;
  EXPECT_NO_THROW(attempts = optimize_cpu_module(module, *target_machine));
  EXPECT_EQ(attempts, 1);
  ASSERT_NE(module, nullptr);
  EXPECT_EQ(print(*module), expected);
}

}  // namespace
}  // namespace taichi::lang

#endif  // TI_WITH_LLVM
