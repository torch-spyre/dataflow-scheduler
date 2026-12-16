// The address buffer of a kernel that runs on several tiles: one region per
// tile, so that each tile resolves and reads back the addresses of its own
// index slice.
//
// The input is gather_basic.mlir on a 2x3 grid.  Each tile's index slice is
// 2x32 = 64 entries, so the pass must
//   - base the address buffer view of @<name>_idx_to_addr (the store) and of
//     @<name> (the load back into the IAB) at
//         buffer + (tile_id#0 * 3 + tile_id#1) * 64
//     entries, the same expression in both, so each tile reads what it wrote.
// A kernel on a single tile keeps the constant base (see gather_basic.mlir).
//
// The index view here is the same on every tile.  The form the emitter
// produces, with a view displaced by the tile id on a 1-D grid, is in
// multi_tile_sharded_index.mlir; this test is the one with a grid of two
// dimensions.
//
// RUN: dataflow-scheduler-opt --indirect-compute-group-split %s | FileCheck %s

// ============================================================================
// @local_schedule_0_idx_to_addr: the store goes to this tile's region
// ============================================================================

// CHECK-LABEL: module @local_schedule_0_idx_to_addr
// CHECK:         func.func @local_schedule_0_idx_to_addr() attributes {grid = [2, 3]}
// -- the index view is read as before
// CHECK:           ktdp.construct_memory_view {{.*}}memref<2x32xsi32>
// -- this tile's offset into the address buffer: row-major tile id over the
//    grid, times the entries one tile resolves
// CHECK:           %[[BASE:.*]] = arith.constant 0 : index
// CHECK:           %[[TID:.*]]:2 = ktdp.get_compute_tile_id : index, index
// CHECK:           %[[EXT:.*]] = arith.constant 3 : index
// CHECK:           %[[ROW:.*]] = arith.muli %[[TID]]#0, %[[EXT]] : index
// CHECK:           %[[LIN:.*]] = arith.addi %[[ROW]], %[[TID]]#1 : index
// CHECK:           %[[PER_TILE:.*]] = arith.constant 64 : index
// CHECK:           %[[OFF:.*]] = arith.muli %[[LIN]], %[[PER_TILE]] : index
// CHECK:           %[[REGION:.*]] = arith.addi %[[BASE]], %[[OFF]] : index
// CHECK:           ktdp.construct_memory_view %[[REGION]], sizes: [2, 32]
// CHECK-SAME:        memref<2x32xi32, #ktdp.memory_space<global>>
// CHECK:           ktdp.store

// ============================================================================
// @local_schedule_0: the load back reads the same region
// ============================================================================

// CHECK-LABEL: module @local_schedule_0
// CHECK:         func.func @local_schedule_0() attributes {grid = [2, 3]}
// -- after the original views, this tile's offset into the address buffer
// CHECK:           ktdp.construct_memory_view {{.*}}sizes: [2, 32, 2, 64]
// CHECK:           %[[LBASE:.*]] = arith.constant 0 : index
// CHECK:           %[[LTID:.*]]:2 = ktdp.get_compute_tile_id : index, index
// CHECK:           %[[LEXT:.*]] = arith.constant 3 : index
// CHECK:           %[[LROW:.*]] = arith.muli %[[LTID]]#0, %[[LEXT]] : index
// CHECK:           %[[LLIN:.*]] = arith.addi %[[LROW]], %[[LTID]]#1 : index
// CHECK:           %[[LPER_TILE:.*]] = arith.constant 64 : index
// CHECK:           %[[LOFF:.*]] = arith.muli %[[LLIN]], %[[LPER_TILE]] : index
// CHECK:           %[[LREGION:.*]] = arith.addi %[[LBASE]], %[[LOFF]] : index
// CHECK:           ktdp_lowering.construct_memory_view {{.*}}"IAB"
// CHECK:           ktdp.construct_memory_view %[[LREGION]], sizes: [2, 32]
// CHECK-SAME:        memref<2x32xi32, #ktdp.memory_space<global>>
// CHECK:           ktdp_lowering.construct_indirect_access_tile

// ============================================================================
// Input IR (output of ComputeGroupExtraction), on a 2x3 grid
// ============================================================================

#map  = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#set  = affine_set<(d0, d1) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 31 >= 0)>
#set1 = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 63 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 + 63 >= 0)>
#set2 = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 31 >= 0, d2 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 + 63 >= 0)>

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  module {
    func.func @orchestrator() attributes {grid = [2, 3]} {
      call @local_schedule_0() : () -> ()
      return
    }
    func.func private @local_schedule_0()
  }

  module @local_schedule_0 {
    func.func @local_schedule_0() attributes {grid = [2, 3]} {
      %c0    = arith.constant 0     : index
      %c100  = arith.constant 100   : index
      %c1024 = arith.constant 1024  : index
      %c10000 = arith.constant 10000 : index

      // Index memref: 2x32 si32, one slice of 64 entries per tile.
      %desc_0 = ktdp.construct_memory_view %c100, sizes: [2, 32], strides: [32, 1] {
        coordinate_set = #set,
        memory_space = #ktdp.memory_space<global>
      } : memref<2x32xsi32>

      // Data memref: 64x2x64 f16, indirect on dimension 0.
      %desc_1 = ktdp.construct_memory_view %c1024, sizes: [64, 2, 64], strides: [64, 4096, 1] {
        coordinate_set = #set1,
        memory_space = #ktdp.memory_space<global>
      } : memref<64x2x64xf16>

      // Output memref: 2x32x2x64 f16.
      %desc_2 = ktdp.construct_memory_view %c10000, sizes: [2, 32, 2, 64], strides: [4096, 128, 64, 1] {
        coordinate_set = #set2,
        memory_space = #ktdp.memory_space<global>
      } : memref<2x32x2x64xf16>

      %tmp1 = ktdp.construct_indirect_access_tile intermediate_variables(%arg5, %arg6, %arg7, %arg8)
          %desc_1[ind(%desc_0[%c0 + %arg5, %c0 + %arg6]), (%c0 + %arg7), (%arg8)]
          {variables_space_order = #map, variables_space_set = #set2}
          : memref<64x2x64xf16>, memref<2x32xsi32> -> !ktdp.access_tile<2x32x2x64xindex>

      %tmp1_0 = ktdp.load %tmp1 : !ktdp.access_tile<2x32x2x64xindex> -> tensor<2x32x2x64xf16>

      %12 = tensor.empty() : tensor<2x32x2x64xf16>
      %13 = linalg.generic {
          indexing_maps = [#map, #map],
          iterator_types = ["parallel", "parallel", "parallel", "parallel"]
        } ins(%tmp1_0 : tensor<2x32x2x64xf16>) outs(%12 : tensor<2x32x2x64xf16>) {
        ^bb0(%in: f16, %out: f16):
          %cf10 = arith.constant 10.000000e+00 : f16
          %14 = arith.addf %in, %cf10 : f16
          linalg.yield %14 : f16
      } -> tensor<2x32x2x64xf16>

      %at_out = ktdp.construct_access_tile %desc_2[%c0, %c0, %c0, %c0] {
        access_tile_order = #map,
        access_tile_set = #set2
      } : memref<2x32x2x64xf16> -> !ktdp.access_tile<2x32x2x64xindex>
      ktdp.store %13, %at_out : tensor<2x32x2x64xf16>, !ktdp.access_tile<2x32x2x64xindex>
      return
    }
  }

}
