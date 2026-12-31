#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable

#define BM   256 // rows of a in a workgroup
#define BK   32  // block of a
#define ROWS 4   // rows of a in a lane
#define COLS 16  // columns of b in a wave

// 4 blocks of mxfp4 or 2 blocks of q8_0
struct chunk { uint v[17]; };
#if defined(DATA_A_MXFP4)
#define CHUNK_K 128
#else
#define CHUNK_K 64
#endif
