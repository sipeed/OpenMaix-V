// Minimal OpenMaix-V system interface declarations for PC builds and the thin board adapter.
#pragma once
#include <stdint.h>
typedef uint64_t MAIX_U64;
typedef uint32_t MAIX_U32;
typedef uint8_t MAIX_U8;
typedef int32_t MAIX_S32;
typedef int8_t MAIX_S8;
typedef char MAIX_CHAR;
typedef void MAIX_VOID;
extern "C" {
MAIX_S32 MAIX_SYS_Init();
MAIX_S32 MAIX_SYS_Deinit();
MAIX_S32 MAIX_SYS_MemAlloc(MAIX_U64 *phy, void **vir, MAIX_U64 size, MAIX_U32 align, const MAIX_S8 *token);
MAIX_S32 MAIX_SYS_MemAllocCached(MAIX_U64 *phy, void **vir, MAIX_U64 size, MAIX_U32 align, const MAIX_S8 *token);
MAIX_S32 MAIX_SYS_MemFree(MAIX_U64 phy, void *vir);
MAIX_S32 MAIX_SYS_MflushCache(MAIX_U64 phy, void *vir, MAIX_U64 size);
MAIX_S32 MAIX_SYS_MinvalidateCache(MAIX_U64 phy, void *vir, MAIX_U64 size);
}
