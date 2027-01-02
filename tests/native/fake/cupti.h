// The part of CUPTI and CUDA that native/inject.cpp uses, for a test without either. Values follow the CUPTI 12.8 headers;
// the record has the fields the collector reads, not the real layout.
#pragma once
#include <cstddef>
#include <cstdint>
#define CUPTI_API_VERSION 26
#define CUPTIAPI
enum CUptiResult { CUPTI_SUCCESS = 0, CUPTI_ERROR_MAX_LIMIT_REACHED = 12, CUPTI_ERROR_INVALID_KIND = 21, CUPTI_ERROR_UNKNOWN = 999 };
enum CUpti_ActivityKind : uint32_t { CUPTI_ACTIVITY_KIND_KERNEL = 3, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL = 10 };
enum { CUPTI_ACTIVITY_FLAG_FLUSH_FORCED = 1 };
struct CUpti_Activity { CUpti_ActivityKind kind; };
struct CUpti_ActivityKernel9 {
  CUpti_ActivityKind kind; uint32_t deviceId, contextId, streamId, correlationId; int32_t gridX, gridY, gridZ, blockX, blockY, blockZ;
  uint64_t start, end, graphNodeId; const char* name;
};
typedef struct FakeContext* CUcontext; typedef struct FakeGraph* CUgraph; typedef struct FakeNode* CUgraphNode;
enum CUresult { CUDA_SUCCESS = 0 }; enum CUgraphNodeType : int {}; struct CUgraphEdgeData { unsigned char type; };
CUresult cuGraphGetNodes(CUgraph, CUgraphNode*, size_t*); CUresult cuGraphNodeGetType(CUgraphNode, CUgraphNodeType*);
enum CUpti_CallbackDomain { CUPTI_CB_DOMAIN_DRIVER_API = 1, CUPTI_CB_DOMAIN_RUNTIME_API = 2, CUPTI_CB_DOMAIN_RESOURCE = 3 }; typedef uint32_t CUpti_CallbackId; typedef void* CUpti_SubscriberHandle;
enum { CUPTI_CBID_RESOURCE_GRAPH_CLONED = 11, CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED = 18 };
enum CUpti_ApiCallbackSite { CUPTI_API_ENTER = 0, CUPTI_API_EXIT = 1 };
struct CUpti_CallbackData { CUpti_ApiCallbackSite callbackSite; const void* functionParams; CUcontext context; uint32_t correlationId; };
CUptiResult cuptiGetDeviceId(CUcontext, uint32_t*);
struct CUpti_ResourceData { void* resourceDescriptor; }; struct CUpti_GraphData { CUgraph graph, originalGraph; };
CUptiResult cuptiGetGraphNodeId(CUgraphNode, uint64_t*); CUptiResult cuptiGetVersion(uint32_t*);
CUptiResult cuptiGetResultString(CUptiResult, const char**); CUptiResult cuptiGetTimestamp(uint64_t*);
CUptiResult cuptiActivityEnable(CUpti_ActivityKind); CUptiResult cuptiActivityDisable(CUpti_ActivityKind);
CUptiResult cuptiActivityFlushAll(uint32_t); CUptiResult cuptiActivityFlushPeriod(uint32_t);
CUptiResult cuptiActivityGetNextRecord(uint8_t*, size_t, CUpti_Activity**);
CUptiResult cuptiActivityGetNumDroppedRecords(CUcontext, uint32_t, size_t*);
CUptiResult cuptiActivityRegisterCallbacks(void (*)(uint8_t**, size_t*, size_t*), void (*)(CUcontext, uint32_t, uint8_t*, size_t, size_t));
CUptiResult cuptiSubscribe(CUpti_SubscriberHandle*, void (*)(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void*), void*);
CUptiResult cuptiEnableCallback(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId);
CUptiResult cuptiEnableDomain(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain);
