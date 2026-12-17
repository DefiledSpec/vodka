// VODKA_KNOCK=mesh_null: a mesh shader that emits nothing.
struct V { float4 pos : SV_Position; };
[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void main(uint tid : SV_GroupIndex, out indices uint3 tris[1], out vertices V verts[1]) {
    SetMeshOutputCounts(0, 0);
    if (tid > 0) {
        verts[0].pos = float4(0, 0, 0, 0);
        tris[0] = uint3(0, 0, 0);
    }
}
