// Minimal clean-room stub declarations of the device runtime C API used by client/ for PC builds without the board runtime. See maix_sys_api.h.
#pragma once
#include "maix_sys_api.h"
typedef void *MAIX_ENGINE_HANDLE;
typedef enum {
    MAIX_ENGINE_DT_UNKNOWN, MAIX_ENGINE_DT_UINT8, MAIX_ENGINE_DT_UINT16, MAIX_ENGINE_DT_FLOAT32, MAIX_ENGINE_DT_SINT16,
    MAIX_ENGINE_DT_SINT8, MAIX_ENGINE_DT_SINT32, MAIX_ENGINE_DT_UINT32, MAIX_ENGINE_DT_FLOAT64, MAIX_ENGINE_DT_BFLOAT16
} MAIX_ENGINE_DATA_TYPE_T;
typedef enum { MAIX_ENGINE_VIRTUAL_NPU_DISABLE, MAIX_ENGINE_VIRTUAL_NPU_ENABLE } MAIX_ENGINE_NPU_MODE_T;
typedef struct {
    MAIX_ENGINE_NPU_MODE_T eHardMode;
    MAIX_U32 reserve[8];
} MAIX_ENGINE_NPU_ATTR_T;
typedef struct {
    MAIX_CHAR *pName;
    MAIX_S32 *pShape;
    MAIX_U8 nShapeSize;
    MAIX_S32 eLayout, eMemoryType;
    MAIX_ENGINE_DATA_TYPE_T eDataType;
    void *pExtraMeta;
    MAIX_U64 nSize;
    MAIX_U32 nQuantizationValue;
    MAIX_S32 *pStride;
    MAIX_U64 u64Reserved[8];
} MAIX_ENGINE_IOMETA_T;
typedef struct {
    MAIX_ENGINE_IOMETA_T *pInputs;
    MAIX_U32 nInputSize;
    MAIX_ENGINE_IOMETA_T *pOutputs;
    MAIX_U32 nOutputSize, nMaxBatchSize, bDynamicBatchSize;
    MAIX_U64 u64Reserved[11];
} MAIX_ENGINE_IO_INFO_T;
typedef struct {
    MAIX_U64 phyAddr;
    void *pVirAddr;
    MAIX_U64 nSize;
    MAIX_S32 *pStride;
    MAIX_U8 nStrideSize;
    MAIX_U64 u64Reserved[11];
} MAIX_ENGINE_IO_BUFFER_T;
typedef struct {
    MAIX_ENGINE_IO_BUFFER_T *pInputs;
    MAIX_U32 nInputSize;
    MAIX_ENGINE_IO_BUFFER_T *pOutputs;
    MAIX_U32 nOutputSize, nBatchSize;
    void *pIoSetting;
    MAIX_U64 u64Reserved[11];
} MAIX_ENGINE_IO_T;
extern "C" {
const MAIX_CHAR *MAIX_ENGINE_GetVersion();
MAIX_S32 MAIX_ENGINE_Init(MAIX_ENGINE_NPU_ATTR_T *attr);
MAIX_S32 MAIX_ENGINE_Deinit();
MAIX_S32 MAIX_ENGINE_CreateHandle(MAIX_ENGINE_HANDLE *handle, const void *data, MAIX_U32 size);
MAIX_S32 MAIX_ENGINE_DestroyHandle(MAIX_ENGINE_HANDLE handle);
MAIX_S32 MAIX_ENGINE_CreateContext(MAIX_ENGINE_HANDLE handle);
MAIX_S32 MAIX_ENGINE_GetIOInfo(MAIX_ENGINE_HANDLE handle, MAIX_ENGINE_IO_INFO_T **io);
MAIX_S32 MAIX_ENGINE_RunSync(MAIX_ENGINE_HANDLE handle, MAIX_ENGINE_IO_T *io);
}
