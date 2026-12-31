// Thin board-only adapter forwarding OpenMaix-V's MAIX_* C API to the device's built-in runtime library.
// Compiled only for MaixStation board binaries (`make SDK=...`); not used by `make pc`.
#include <cstddef>
#include "pc/include/maix_engine_api.h"
#include <ax_engine_api.h>
#include <ax_sys_api.h>

#define MAIX_CHECK_S(T) static_assert(sizeof(MAIX_ENGINE_##T) == sizeof(AX_ENGINE_##T) && alignof(MAIX_ENGINE_##T) == alignof(AX_ENGINE_##T), #T " size/align mismatch")
#define MAIX_CHECK_O(T, f) static_assert(offsetof(MAIX_ENGINE_##T, f) == offsetof(AX_ENGINE_##T, f) && sizeof(((MAIX_ENGINE_##T *)0)->f) == sizeof(((AX_ENGINE_##T *)0)->f), #T "." #f " layout mismatch")
#define MAIX_CHECK_E(n) static_assert((int)MAIX_ENGINE_##n == (int)AX_ENGINE_##n, #n " enum mismatch")

static_assert(sizeof(MAIX_U64) == sizeof(AX_U64) && sizeof(MAIX_S8) == sizeof(AX_S8) && sizeof(MAIX_ENGINE_HANDLE) == sizeof(AX_ENGINE_HANDLE) && sizeof(MAIX_ENGINE_DATA_TYPE_T) == sizeof(AX_ENGINE_DATA_TYPE_T), "base type mismatch");
MAIX_CHECK_S(NPU_ATTR_T); MAIX_CHECK_O(NPU_ATTR_T, eHardMode); MAIX_CHECK_O(NPU_ATTR_T, reserve);
MAIX_CHECK_S(IOMETA_T); MAIX_CHECK_O(IOMETA_T, pName); MAIX_CHECK_O(IOMETA_T, pShape); MAIX_CHECK_O(IOMETA_T, nShapeSize); MAIX_CHECK_O(IOMETA_T, eLayout); MAIX_CHECK_O(IOMETA_T, eMemoryType); MAIX_CHECK_O(IOMETA_T, eDataType); MAIX_CHECK_O(IOMETA_T, pExtraMeta); MAIX_CHECK_O(IOMETA_T, nSize); MAIX_CHECK_O(IOMETA_T, nQuantizationValue); MAIX_CHECK_O(IOMETA_T, pStride); MAIX_CHECK_O(IOMETA_T, u64Reserved);
MAIX_CHECK_S(IO_INFO_T); MAIX_CHECK_O(IO_INFO_T, pInputs); MAIX_CHECK_O(IO_INFO_T, nInputSize); MAIX_CHECK_O(IO_INFO_T, pOutputs); MAIX_CHECK_O(IO_INFO_T, nOutputSize); MAIX_CHECK_O(IO_INFO_T, nMaxBatchSize); MAIX_CHECK_O(IO_INFO_T, bDynamicBatchSize); MAIX_CHECK_O(IO_INFO_T, u64Reserved);
MAIX_CHECK_S(IO_BUFFER_T); MAIX_CHECK_O(IO_BUFFER_T, phyAddr); MAIX_CHECK_O(IO_BUFFER_T, pVirAddr); MAIX_CHECK_O(IO_BUFFER_T, nSize); MAIX_CHECK_O(IO_BUFFER_T, pStride); MAIX_CHECK_O(IO_BUFFER_T, nStrideSize); MAIX_CHECK_O(IO_BUFFER_T, u64Reserved);
MAIX_CHECK_S(IO_T); MAIX_CHECK_O(IO_T, pInputs); MAIX_CHECK_O(IO_T, nInputSize); MAIX_CHECK_O(IO_T, pOutputs); MAIX_CHECK_O(IO_T, nOutputSize); MAIX_CHECK_O(IO_T, nBatchSize); MAIX_CHECK_O(IO_T, pIoSetting); MAIX_CHECK_O(IO_T, u64Reserved);
MAIX_CHECK_E(DT_UNKNOWN); MAIX_CHECK_E(DT_UINT8); MAIX_CHECK_E(DT_UINT16); MAIX_CHECK_E(DT_FLOAT32); MAIX_CHECK_E(DT_SINT16); MAIX_CHECK_E(DT_SINT8); MAIX_CHECK_E(DT_SINT32); MAIX_CHECK_E(DT_UINT32); MAIX_CHECK_E(DT_FLOAT64); MAIX_CHECK_E(DT_BFLOAT16);
MAIX_CHECK_E(VIRTUAL_NPU_DISABLE);

extern "C" {
MAIX_S32 MAIX_SYS_Init() { return AX_SYS_Init(); }
MAIX_S32 MAIX_SYS_Deinit() { return AX_SYS_Deinit(); }
MAIX_S32 MAIX_SYS_MemAlloc(MAIX_U64 *phy, void **vir, MAIX_U64 size, MAIX_U32 align, const MAIX_S8 *token) {
    return AX_SYS_MemAlloc(reinterpret_cast<AX_U64 *>(phy), vir, size, align, reinterpret_cast<const AX_S8 *>(token));
}
MAIX_S32 MAIX_SYS_MemAllocCached(MAIX_U64 *phy, void **vir, MAIX_U64 size, MAIX_U32 align, const MAIX_S8 *token) {
    return AX_SYS_MemAllocCached(reinterpret_cast<AX_U64 *>(phy), vir, size, align, reinterpret_cast<const AX_S8 *>(token));
}
MAIX_S32 MAIX_SYS_MemFree(MAIX_U64 phy, void *vir) { return AX_SYS_MemFree(phy, vir); }
MAIX_S32 MAIX_SYS_MflushCache(MAIX_U64 phy, void *vir, MAIX_U64 size) { return AX_SYS_MflushCache(phy, vir, size); }
MAIX_S32 MAIX_SYS_MinvalidateCache(MAIX_U64 phy, void *vir, MAIX_U64 size) { return AX_SYS_MinvalidateCache(phy, vir, size); }
const MAIX_CHAR *MAIX_ENGINE_GetVersion() { return AX_ENGINE_GetVersion(); }
MAIX_S32 MAIX_ENGINE_Init(MAIX_ENGINE_NPU_ATTR_T *attr) {
    return AX_ENGINE_Init(reinterpret_cast<AX_ENGINE_NPU_ATTR_T *>(attr));
}
MAIX_S32 MAIX_ENGINE_Deinit() { return AX_ENGINE_Deinit(); }
MAIX_S32 MAIX_ENGINE_CreateHandle(MAIX_ENGINE_HANDLE *h, const void *data, MAIX_U32 size) {
    return AX_ENGINE_CreateHandle(reinterpret_cast<AX_ENGINE_HANDLE *>(h), data, size);
}
MAIX_S32 MAIX_ENGINE_DestroyHandle(MAIX_ENGINE_HANDLE h) { return AX_ENGINE_DestroyHandle(reinterpret_cast<AX_ENGINE_HANDLE>(h)); }
MAIX_S32 MAIX_ENGINE_CreateContext(MAIX_ENGINE_HANDLE h) { return AX_ENGINE_CreateContext(reinterpret_cast<AX_ENGINE_HANDLE>(h)); }
MAIX_S32 MAIX_ENGINE_GetIOInfo(MAIX_ENGINE_HANDLE h, MAIX_ENGINE_IO_INFO_T **io) {
    return AX_ENGINE_GetIOInfo(reinterpret_cast<AX_ENGINE_HANDLE>(h), reinterpret_cast<AX_ENGINE_IO_INFO_T **>(io));
}
MAIX_S32 MAIX_ENGINE_RunSync(MAIX_ENGINE_HANDLE h, MAIX_ENGINE_IO_T *io) {
    return AX_ENGINE_RunSync(reinterpret_cast<AX_ENGINE_HANDLE>(h), reinterpret_cast<AX_ENGINE_IO_T *>(io));
}
}
