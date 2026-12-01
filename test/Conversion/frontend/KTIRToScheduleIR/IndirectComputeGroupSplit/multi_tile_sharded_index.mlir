// A gather whose index is sharded over a 1-D grid of four tiles, in the form
// the torch-spyre emitter produces for a gather on several cores: each tile's
// index view and output view start at a base displaced by the tile id, and the
// table view is whole.
//
// Each tile resolves and reads back its own slice of 32 indices, so the
// address buffer needs a region of 32 entries for each of the four tiles.  On
// a grid of one dimension the tile id is the linear id, so the offset of a
// tile's region must be
//         buffer + tile_id * 32
// entries, the same expression in @<name>_idx_to_addr (the store) and in
// @<name> (the load back into the IAB).  The tile id of the displaced index
// base is a different use of the same op; it must stay as it is.
//
// RUN: dataflow-scheduler-opt --indirect-compute-group-split %s | FileCheck %s

// ============================================================================
// @local_schedule_0_idx_to_addr: the store goes to this tile's region
// ============================================================================

// CHECK-LABEL: module @local_schedule_0_idx_to_addr
// CHECK:         func.func @local_schedule_0_idx_to_addr() attributes {grid = [4 : index]}
// -- the index view keeps its tile-dependent base
// CHECK:           %[[ITID:.*]] = ktdp.get_compute_tile_id : index
// CHECK:           %[[IOFF:.*]] = arith.muli %[[ITID]], {{.*}} : index
// CHECK:           %[[IBASE:.*]] = arith.addi {{.*}}, %[[IOFF]] : index
// CHECK:           ktdp.construct_memory_view %[[IBASE]], sizes: [32]
// CHECK-SAME:        memref<32xsi32>
// -- this tile's region of the address buffer: one id, no linearization
// CHECK:           %[[BASE:.*]] = arith.constant 0 : index
// CHECK:           %[[TID:.*]] = ktdp.get_compute_tile_id : index
// CHECK:           %[[PER_TILE:.*]] = arith.constant 32 : index
// CHECK:           %[[OFF:.*]] = arith.muli %[[TID]], %[[PER_TILE]] : index
// CHECK:           %[[REGION:.*]] = arith.addi %[[BASE]], %[[OFF]] : index
// CHECK:           ktdp.construct_memory_view %[[REGION]], sizes: [32]
// CHECK-SAME:        memref<32xi32, #ktdp.memory_space<global>>
// CHECK:           ktdp.store

// ============================================================================
// @local_schedule_0: the load back reads the same region
// ============================================================================

// CHECK-LABEL: module @local_schedule_0
// CHECK:         func.func @local_schedule_0() attributes {grid = [4 : index]}
// -- the output view keeps its tile-dependent base; the region offset comes
//    after it, with a tile id of its own
// CHECK:           ktdp.construct_memory_view {{.*}}sizes: [32, 4, 64]
// CHECK:           %[[LBASE:.*]] = arith.constant 0 : index
// CHECK:           %[[LTID:.*]] = ktdp.get_compute_tile_id : index
// CHECK:           %[[LPER_TILE:.*]] = arith.constant 32 : index
// CHECK:           %[[LOFF:.*]] = arith.muli %[[LTID]], %[[LPER_TILE]] : index
// CHECK:           %[[LREGION:.*]] = arith.addi %[[LBASE]], %[[LOFF]] : index
// CHECK:           ktdp.construct_memory_view %[[LREGION]], sizes: [32]
// CHECK-SAME:        memref<32xi32, #ktdp.memory_space<global>>
// CHECK:           ktdp_lowering.construct_indirect_access_tile

// ============================================================================
// Input IR (output of ComputeGroupExtraction), on a grid of four tiles
// ============================================================================

#map  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#set  = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 63 >= 0, d1 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 + 63 >= 0)>
#set1 = affine_set<(d0) : (d0 >= 0, -d0 + 31 >= 0)>
#set2 = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 + 63 >= 0)>

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  module {
    func.func @orchestrator() attributes {grid = [4 : index]} {
      call @local_schedule_0() : () -> ()
      return
    }
    func.func private @local_schedule_0()
  }

  module @local_schedule_0 {
    func.func @local_schedule_0() attributes {grid = [4 : index]} {
      %c0     = arith.constant 0     : index
      %c100   = arith.constant 100   : index
      %c1024  = arith.constant 1024  : index
      %c10000 = arith.constant 10000 : index

      // Each tile's slice of the index starts 32 entries after the previous
      // one; each tile's slice of the output starts 8192 elements after it.
      %tid   = ktdp.get_compute_tile_id : index
      %c32   = arith.constant 32   : index
      %c8192 = arith.constant 8192 : index
      %ioff  = arith.muli %tid, %c32 : index
      %ooff  = arith.muli %tid, %c8192 : index
      %ibase = arith.addi %c100, %ioff : index
      %obase = arith.addi %c10000, %ooff : index

      // Index memref: this tile's 32 indices.
      %desc_0 = ktdp.construct_memory_view %ibase, sizes: [32], strides: [1] {
        coordinate_set = #set1,
        memory_space = #ktdp.memory_space<global>
      } : memref<32xsi32>

      // Data memref: 64x4x64 f16, whole, indirect on dimension 0.
      %desc_1 = ktdp.construct_memory_view %c1024, sizes: [64, 4, 64], strides: [256, 64, 1] {
        coordinate_set = #set,
        memory_space = #ktdp.memory_space<global>
      } : memref<64x4x64xf16>

      // Output memref: this tile's 32x4x64 f16.
      %desc_2 = ktdp.construct_memory_view %obase, sizes: [32, 4, 64], strides: [256, 64, 1] {
        coordinate_set = #set2,
        memory_space = #ktdp.memory_space<global>
      } : memref<32x4x64xf16>

      %tmp1 = ktdp.construct_indirect_access_tile intermediate_variables(%arg5, %arg6, %arg7)
          %desc_1[ind(%desc_0[%c0 + %arg5]), (%c0 + %arg6), (%c0 + %arg7)]
          {variables_space_order = #map, variables_space_set = #set2}
          : memref<64x4x64xf16>, memref<32xsi32> -> !ktdp.access_tile<32x4x64xindex>

      %tmp1_0 = ktdp.load %tmp1 : !ktdp.access_tile<32x4x64xindex> -> tensor<32x4x64xf16>

      %at_out = ktdp.construct_access_tile %desc_2[%c0, %c0, %c0] {
        access_tile_order = #map,
        access_tile_set = #set2
      } : memref<32x4x64xf16> -> !ktdp.access_tile<32x4x64xindex>
      ktdp.store %tmp1_0, %at_out : tensor<32x4x64xf16>, !ktdp.access_tile<32x4x64xindex>
      return
    }
  }
}
