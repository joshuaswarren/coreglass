; Synthetic Metal AIR text. Two matrix paths share an epilogue.
target triple = "air64_v28-apple-macosx26.0.0"

define void @tile(ptr addrspace(1) %p) {
  %a = load <2 x float>, ptr addrspace(1) %p
  %b = fmul fast <2 x float> %a, %a
  %c = tail call <2 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v2f32(<2 x float> %a, <2 x float> %b, <2 x float> %a)
  store <2 x float> %c, ptr addrspace(1) %p
  call void @epilogue()
  call void @epilogue()
  ret void
}

define void @tensor() {
  call void @__tensorops_impl_matmul2d_op_run_cooperative_f16_f16_f32()
  call void @epilogue()
  ret void
}

define internal void @epilogue() {
  %x = call float @llvm.fma.f32(float 1.0, float 2.0, float 3.0)
  ret void
}

define internal void @unused() {
  call void @__tensorops_impl_matmul2d_op_run_cooperative_f16_f16_f32()
  ret void
}

declare float @llvm.fma.f32(float, float, float)
declare <2 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v2f32(<2 x float>, <2 x float>, <2 x float>)
declare void @__tensorops_impl_matmul2d_op_run_cooperative_f16_f16_f32()

!air.kernel = !{!0, !1}
!0 = !{ptr @tile}
!1 = !{ptr @tensor}
