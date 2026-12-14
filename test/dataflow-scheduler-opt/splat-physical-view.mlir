// SPDX-License-Identifier: Apache-2.0
// RUN: dataflow-scheduler-opt %s --split-input-file --ktir-map-and-tile --ktir-bufferize --ktir-pipeline | FileCheck %s --check-prefix=PIPELINE
// RUN: dataflow-scheduler-opt %s --split-input-file -kEmitDFIR --split-dfir-output-dir=%t | FileCheck %s --check-prefix=DFIR

// A splat reads one lane of a stick, but the hardware reads a wider granule of
// it. Bufferization shapes the source like the one-lane access tile, so the
// source of the splat transfer must be given back the rest of the stick it was
// cut from.

// One core: the scalar at lane 0 of rows 4..7. The ct_local source is assumed
// to hold eight initialized FP32 sticks.
// PIPELINE-LABEL: func.func @one_core
// PIPELINE: memref.reinterpret_cast {{.*}} offset: [128], sizes: [4, 32], strides: [32, 1]
// PIPELINE: ktdf.data_transfer from {{.*}} size [1, 1] to {{.*}} {transfer_mode = #ktdf.transfer_mode<splat>} : memref<4x32xf32, strided<[32, 1], offset: ?>, "L1">
// DFIR-LABEL: func.func @local_schedule_0_body
// DFIR: agen.vector_load {{.*}} : memref<8x32xf32>, vector<2xf32>
// DFIR: vectorchain.shuffle

#memory = affine_set<(r, l) : (r >= 0, 7 - r >= 0, l >= 0, 31 - l >= 0)>
#scalar = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l == 0)>
#scalar5 = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l - 5 == 0)>
#stick = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l >= 0, 31 - l >= 0)>
#identity = affine_map<(r, l) -> (r, l)>
#broadcast = affine_map<(r, l) -> (r, 0)>

module {
  ktdf_arch.device @sample_device attributes {
    mem_space_mapping = #ktdf_arch.map<
        #ktdp.memory_space<global> = "DDR",
        #ktdp.memory_space<ct_local> = "L1">
  } import("../Dialect/KTDFArch/sample_device.mlir")

  func.func @one_core(%out_addr: index) attributes {grid = [1]} {
    %zero = arith.constant 0 : index
    %four = arith.constant 4 : index
    %lane = arith.constant 0 : index
    %row = arith.constant 4 : index
    %src = ktdp.construct_memory_view %zero,
        sizes: [8, 32], strides: [32, 1] {
      coordinate_set = #memory, memory_space = #ktdp.memory_space<ct_local>
    } : memref<8x32xf32>
    %src_tile = ktdp.construct_access_tile %src[%row, %lane] {
      access_tile_set = #scalar, access_tile_order = #identity
    } : memref<8x32xf32> -> !ktdp.access_tile<4x1xindex>
    %value = ktdp.load %src_tile : <4x1xindex> -> tensor<4x1xf32>
    %init = tensor.empty() : tensor<4x32xf32>
    %result = linalg.generic {
      indexing_maps = [#broadcast, #identity],
      iterator_types = ["parallel", "parallel"]
    } ins(%value : tensor<4x1xf32>) outs(%init : tensor<4x32xf32>) {
    ^bb0(%x: f32, %unused: f32):
      %y = arith.addf %x, %x : f32
      linalg.yield %y : f32
    } -> tensor<4x32xf32>
    %dst = ktdp.construct_memory_view %out_addr,
        sizes: [8, 32], strides: [32, 1] {
      coordinate_set = #memory, memory_space = #ktdp.memory_space<global>
    } : memref<8x32xf32>
    %dst_tile = ktdp.construct_access_tile %dst[%row, %zero] {
      access_tile_set = #stick, access_tile_order = #identity
    } : memref<8x32xf32> -> !ktdp.access_tile<4x32xindex>
    ktdp.store %result, %dst_tile : tensor<4x32xf32>, <4x32xindex>
    return
  }
}

// -----

// Two cores: core 0 reads rows 0..3 and core 1 rows 4..7, so the offset of the
// view depends on the core.
// PIPELINE-LABEL: func.func @two_cores
// PIPELINE: %[[CORE:.*]] = ktdp.get_compute_tile_id
// PIPELINE: %[[ROW:.*]] = arith.muli %[[CORE]]
// PIPELINE: %[[OFFSET:.*]] = arith.muli %[[ROW]]
// PIPELINE: memref.reinterpret_cast {{.*}} to offset: [%[[OFFSET]]], sizes: [4, 32], strides: [32, 1]
// PIPELINE: ktdf.data_transfer from {{.*}} {transfer_mode = #ktdf.transfer_mode<splat>} : memref<4x32xf32, strided<[32, 1], offset: ?>, "L1">
// DFIR-LABEL: func.func @local_schedule_0_body
// DFIR: agen.vector_load {{.*}} : memref<8x32xf32>, vector<2xf32>
// DFIR: vectorchain.shuffle

#memory = affine_set<(r, l) : (r >= 0, 7 - r >= 0, l >= 0, 31 - l >= 0)>
#scalar = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l == 0)>
#scalar5 = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l - 5 == 0)>
#stick = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l >= 0, 31 - l >= 0)>
#identity = affine_map<(r, l) -> (r, l)>
#broadcast = affine_map<(r, l) -> (r, 0)>

module {
  ktdf_arch.device @sample_device attributes {
    mem_space_mapping = #ktdf_arch.map<
        #ktdp.memory_space<global> = "DDR",
        #ktdp.memory_space<ct_local> = "L1">
  } import("../Dialect/KTDFArch/sample_device.mlir")

  func.func @two_cores(%out_addr: index) attributes {grid = [2]} {
    %zero = arith.constant 0 : index
    %four = arith.constant 4 : index
    %lane = arith.constant 0 : index
    %core = ktdp.get_compute_tile_id : index
    %row = arith.muli %core, %four : index
    %src = ktdp.construct_memory_view %zero,
        sizes: [8, 32], strides: [32, 1] {
      coordinate_set = #memory, memory_space = #ktdp.memory_space<ct_local>
    } : memref<8x32xf32>
    %src_tile = ktdp.construct_access_tile %src[%row, %lane] {
      access_tile_set = #scalar, access_tile_order = #identity
    } : memref<8x32xf32> -> !ktdp.access_tile<4x1xindex>
    %value = ktdp.load %src_tile : <4x1xindex> -> tensor<4x1xf32>
    %init = tensor.empty() : tensor<4x32xf32>
    %result = linalg.generic {
      indexing_maps = [#broadcast, #identity],
      iterator_types = ["parallel", "parallel"]
    } ins(%value : tensor<4x1xf32>) outs(%init : tensor<4x32xf32>) {
    ^bb0(%x: f32, %unused: f32):
      %y = arith.addf %x, %x : f32
      linalg.yield %y : f32
    } -> tensor<4x32xf32>
    %dst = ktdp.construct_memory_view %out_addr,
        sizes: [8, 32], strides: [32, 1] {
      coordinate_set = #memory, memory_space = #ktdp.memory_space<global>
    } : memref<8x32xf32>
    %dst_tile = ktdp.construct_access_tile %dst[%row, %zero] {
      access_tile_set = #stick, access_tile_order = #identity
    } : memref<8x32xf32> -> !ktdp.access_tile<4x32xindex>
    ktdp.store %result, %dst_tile : tensor<4x32xf32>, <4x32xindex>
    return
  }
}

// -----

// The scalar is at lane 5: only the 27 lanes from there to the end of the stick
// can be read.
// PIPELINE-LABEL: func.func @lane_five
// PIPELINE: memref.reinterpret_cast {{.*}} offset: [133], sizes: [4, 27], strides: [32, 1]
// PIPELINE: ktdf.data_transfer from {{.*}} {transfer_mode = #ktdf.transfer_mode<splat>} : memref<4x27xf32, strided<[32, 1], offset: ?>, "L1">

#memory = affine_set<(r, l) : (r >= 0, 7 - r >= 0, l >= 0, 31 - l >= 0)>
#scalar = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l == 0)>
#scalar5 = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l - 5 == 0)>
#stick = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l >= 0, 31 - l >= 0)>
#identity = affine_map<(r, l) -> (r, l)>
#broadcast = affine_map<(r, l) -> (r, 0)>

module {
  ktdf_arch.device @sample_device attributes {
    mem_space_mapping = #ktdf_arch.map<
        #ktdp.memory_space<global> = "DDR",
        #ktdp.memory_space<ct_local> = "L1">
  } import("../Dialect/KTDFArch/sample_device.mlir")

  func.func @lane_five(%out_addr: index) attributes {grid = [1]} {
    %zero = arith.constant 0 : index
    %four = arith.constant 4 : index
    %lane = arith.constant 5 : index
    %row = arith.constant 4 : index
    %src = ktdp.construct_memory_view %zero,
        sizes: [8, 32], strides: [32, 1] {
      coordinate_set = #memory, memory_space = #ktdp.memory_space<ct_local>
    } : memref<8x32xf32>
    %src_tile = ktdp.construct_access_tile %src[%row, %lane] {
      access_tile_set = #scalar5, access_tile_order = #identity
    } : memref<8x32xf32> -> !ktdp.access_tile<4x1xindex>
    %value = ktdp.load %src_tile : <4x1xindex> -> tensor<4x1xf32>
    %init = tensor.empty() : tensor<4x32xf32>
    %result = linalg.generic {
      indexing_maps = [#broadcast, #identity],
      iterator_types = ["parallel", "parallel"]
    } ins(%value : tensor<4x1xf32>) outs(%init : tensor<4x32xf32>) {
    ^bb0(%x: f32, %unused: f32):
      %y = arith.addf %x, %x : f32
      linalg.yield %y : f32
    } -> tensor<4x32xf32>
    %dst = ktdp.construct_memory_view %out_addr,
        sizes: [8, 32], strides: [32, 1] {
      coordinate_set = #memory, memory_space = #ktdp.memory_space<global>
    } : memref<8x32xf32>
    %dst_tile = ktdp.construct_access_tile %dst[%row, %zero] {
      access_tile_set = #stick, access_tile_order = #identity
    } : memref<8x32xf32> -> !ktdp.access_tile<4x32xindex>
    ktdp.store %result, %dst_tile : tensor<4x32xf32>, <4x32xindex>
    return
  }
}
