#pragma once
// CUDA Runtime resource ownership only. Instantiated against the unchanged K1
// CompressedSource in huffman_dynamic.cu. No device-wide sync on healthy paths.
#include <cuda_runtime_api.h>
#include <cstring>
#include <cstdint>
#include <string>
#include <memory>
#include <stdexcept>
#include <vector>

inline void paper_check(cudaError_t r,const char* where) {
 if(r!=cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(r));
}
template<class Source> struct PaperResources {
 Source* source;cudaStream_t stream;cudaEvent_t ready=nullptr;std::vector<void*> pinned;
 PaperResources(Source* s,cudaStream_t st):source(s),stream(st){}
 template<class T> void allocate(T*& dst,size_t count) {
  if(count>SIZE_MAX/sizeof(T))throw std::overflow_error("async source allocation size");
  paper_check(cudaMallocAsync(reinterpret_cast<void**>(&dst),count*sizeof(T),stream),"allocate source async");source->bytes+=count*sizeof(T);
 }
 void copy(void* dst,const void* src,size_t bytes) {
  void* host=nullptr;paper_check(cudaHostAlloc(&host,bytes,cudaHostAllocPortable),"pin upload staging");
  try {pinned.push_back(host);}catch(...){cudaFreeHost(host);throw;}
  std::memcpy(host,src,bytes);paper_check(cudaMemcpyAsync(dst,host,bytes,cudaMemcpyHostToDevice,stream),"upload source async");
 }
 template<class T> void upload(T*& dst,const T* src,size_t count){allocate(dst,count);copy(dst,src,count*sizeof(T));}
 void finish(){paper_check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming),"create source readiness");paper_check(cudaEventRecord(ready,stream),"record source readiness");}
 bool poll(){if(!ready)return false;auto r=cudaEventQuery(ready);if(r==cudaErrorNotReady)return false;paper_check(r,"query upload ready");return true;}
 void wait(cudaStream_t consumer){paper_check(cudaStreamWaitEvent(consumer,ready,0),"wait uploaded source");}
 void abort()noexcept {cudaStreamSynchronize(stream);} // Explicit failure/close boundary only.
 ~PaperResources(){
  if(ready){auto r=cudaEventQuery(ready);if(r!=cudaSuccess)cudaEventSynchronize(ready);cudaEventDestroy(ready);}
  else if(!pinned.empty())cudaStreamSynchronize(stream);
  for(void* p:pinned)cudaFreeHost(p);
 }
};
template<class Source> struct PaperRetirement {
 Source* source;cudaStream_t stream;cudaEvent_t done=nullptr;int* error_flag=nullptr;bool owns=false;
 PaperRetirement(Source* s,cudaStream_t st):source(s),stream(st){}
 template<class T> void release(T*& p){if(p){paper_check(cudaFreeAsync(p,stream),"retire source async");p=nullptr;}}
 void begin(){
  try {
   paper_check(cudaHostAlloc(reinterpret_cast<void**>(&error_flag),sizeof(int),cudaHostAllocPortable),"pin sticky error output");
   paper_check(cudaMemcpyAsync(error_flag,source->failed,sizeof(int),cudaMemcpyDeviceToHost,stream),"read final sticky error");
   release(source->sm);release(source->stream);release(source->offsets);release(source->left);release(source->right);release(source->symbols);release(source->lookup);release(source->bulk_lookup);release(source->failed);
   release(source->d11_luts);release(source->d11_gaps);release(source->d11_positions);
   paper_check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming),"create retirement completion");paper_check(cudaEventRecord(done,stream),"record retirement completion");owns=true;
  }catch(...){source->poisoned=true;cudaStreamSynchronize(stream);throw;}
 }
 bool poll(){auto r=cudaEventQuery(done);if(r==cudaErrorNotReady)return false;paper_check(r,"query retirement");return true;}
 int failure()const{return *error_flag;}
 ~PaperRetirement(){
  if(done){if(cudaEventQuery(done)!=cudaSuccess)cudaEventSynchronize(done);cudaEventDestroy(done);}else cudaStreamSynchronize(stream);
  if(error_flag)cudaFreeHost(error_flag);
  if(owns)delete source;
 }
};
