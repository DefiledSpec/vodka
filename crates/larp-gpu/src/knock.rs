//! `VODKA_KNOCK=mesh_null` (diagnostic, `crate::perf_flags::knock`): each
//! mesh pipeline gets a twin with a mesh shader that emits nothing and no
//! pixel shader, made with the same root signature and states. The title's
//! indirect mesh executions run on the twin (`crate::draw`), with the
//! title's arguments: what is left is the cost of the executions and their
//! groups without the mesh shaders' work.

use std::collections::HashMap;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// `knock_null_ms.hlsl` compiled and signed by the Windows SDK's dxc
/// (`-T ms_6_5`): numthreads 1, `SetMeshOutputCounts(0, 0)`, no resources.
static NULL_MS: &[u8] = include_bytes!("knock_null_ms.dxil");

/// The twins by the host pipeline's pointer, each pipeline held with its
/// twin so the pointer is never reused while kept.
static TWINS: Mutex<Option<HashMap<usize, (ID3D12PipelineState, ID3D12PipelineState)>>> = Mutex::new(None);

pub(crate) fn null_ms() -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: NULL_MS.as_ptr().cast(), BytecodeLength: NULL_MS.len() }
}

/// Keeps `twin` for `pso`.
pub(crate) fn keep(pso: &ID3D12PipelineState, twin: ID3D12PipelineState) {
    let mut twins = TWINS.lock().unwrap_or_else(|e| e.into_inner());
    twins.get_or_insert_with(HashMap::new).insert(pso.as_raw() as usize, (pso.clone(), twin));
}

/// The pipeline at `pso` and its twin, if one was made.
pub(crate) fn twin(pso: usize) -> Option<(ID3D12PipelineState, ID3D12PipelineState)> {
    let twins = TWINS.lock().unwrap_or_else(|e| e.into_inner());
    twins.as_ref()?.get(&pso).cloned()
}
