// K1 CUDA kernels are included unchanged; this is a NEW extended library.
// Never mix a handle from the old frozen decoder library with this one.
#include "huffman_decode.cu"
#include "dynamic_resources.hpp"
#include <map>
namespace {
using PaperSourceResources=PaperResources<CompressedSource>;
std::map<CompressedSource*,std::unique_ptr<PaperSourceResources>> paper_uploads;
std::mutex paper_resources_mutex;
}
// 引擎只用 dfloat11 路径：只上传符号尾数、码流、查找表、每段 gap、每 block 起点与错误标志，
// 不上传 packed 用的 chunk 偏移、解码树与前缀表。查找表在主机上由解码树生成，按最大张数分配，
// 使显存字节只取决于元素数与码流长度。gaps 与 positions 由 CPU 解码时生成（fast_codec.prepare）。
extern "C" int fluxmoe_dynamic_source_create(
 int device,const uint8_t* host_sm,const uint8_t* host_stream,uint64_t count,uint64_t bit_count,
 const uint32_t* host_gaps,const uint32_t* host_positions,uint32_t largest,
 const int32_t* host_left,const int32_t* host_right,const int32_t* host_symbols,uint32_t nodes,
 size_t stream_pointer,void** output,size_t* device_bytes,char* error,size_t error_size) {
 if(output)*output=nullptr;
 return guarded_source(error,error_size,[&]{
  if(!output||!device_bytes||!count||count>=UINT32_MAX||!nodes||nodes>512||!host_sm||!host_stream||!host_gaps||!host_positions||
     !host_left||!host_right||!host_symbols||bit_count>UINT64_MAX-7||host_symbols[0]>=0)
   throw std::invalid_argument("invalid async compressed source");
  for(uint32_t n=0;n<nodes;++n) if(host_symbols[n]<-1||host_symbols[n]>255||host_left[n]<-1||host_right[n]<-1||host_left[n]>=static_cast<int32_t>(nodes)||host_right[n]>=static_cast<int32_t>(nodes))
   throw std::invalid_argument("invalid async prefix tree");
  const size_t payload_bytes=(bit_count+7)/8;
  const uint64_t blocks=((payload_bytes+7)/8+D11_THREADS-1)/D11_THREADS;
  // kernel 按 positions 定位每个 block 的输出并写 shared memory，先核对它与 largest 一致
  uint32_t widest=0;
  for(uint64_t b=0;b<blocks;++b){
   if(host_positions[b+1]<host_positions[b])throw std::invalid_argument("DFloat11 positions are not monotonic");
   widest=std::max(widest,host_positions[b+1]-host_positions[b]);
  }
  if(host_positions[0]!=0||host_positions[blocks]!=count||widest!=largest)throw std::invalid_argument("invalid DFloat11 block positions");
  uint32_t bad=0;
  const std::vector<uint8_t> luts=dfloat11_tables(std::vector<int32_t>(host_left,host_left+nodes),
   std::vector<int32_t>(host_right,host_right+nodes),std::vector<int32_t>(host_symbols,host_symbols+nodes),bad);
  DeviceScope scope(device);auto source=std::make_unique<CompressedSource>(device,count,bit_count,0,0,nodes);
  set_dfloat11_shared(*source,largest);
  auto resource=std::make_unique<PaperSourceResources>(source.get(),reinterpret_cast<cudaStream_t>(stream_pointer));
  auto upload=[&](auto*& destination,const auto* host,size_t length){resource->upload(destination,host,length);};
  try {
   upload(source->sm,host_sm,count);
   resource->allocate(source->stream,payload_bytes+8);
   resource->copy(source->stream,host_stream,payload_bytes);
   require_cuda(cudaMemsetAsync(source->stream+payload_bytes,0,8,resource->stream),"pad async bitstream");
   resource->allocate(source->d11_luts,D11_MAX_TABLES*256);
   resource->copy(source->d11_luts,luts.data(),luts.size());
   upload(source->d11_gaps,host_gaps,80*blocks+1);
   upload(source->d11_positions,host_positions,blocks+1);
   const int zero=0;
   upload(source->failed,&zero,1);
   source->d11_tables=static_cast<uint32_t>(luts.size()/256);source->d11_blocks=static_cast<uint32_t>(blocks);source->d11_bad=bad;source->decoder=7;
   resource->finish();*device_bytes=source->bytes;
   std::lock_guard<std::mutex> lock(paper_resources_mutex);
   paper_uploads.emplace(source.get(),std::move(resource));*output=source.release();
  } catch(...) { if(resource)resource->abort(); throw; }
 });
}
extern "C" int fluxmoe_dynamic_source_wait(void* handle,size_t stream,char* error,size_t cap) {
 return guarded_source(error,cap,[&]{auto& s=source_from(handle);DeviceScope scope(s.device);std::lock_guard<std::mutex> lock(paper_resources_mutex);
 auto it=paper_uploads.find(&s);if(it!=paper_uploads.end())it->second->wait(reinterpret_cast<cudaStream_t>(stream));});
}
extern "C" int fluxmoe_dynamic_source_poll(void* handle,int* ready,char* error,size_t cap) {
 return guarded_source(error,cap,[&]{if(!ready)throw std::invalid_argument("null ready");auto& s=source_from(handle);DeviceScope scope(s.device);std::lock_guard<std::mutex> lock(paper_resources_mutex);
 auto it=paper_uploads.find(&s);*ready=it==paper_uploads.end()||it->second->poll();if(*ready&&it!=paper_uploads.end())paper_uploads.erase(it);});
}
extern "C" int fluxmoe_dynamic_source_retire(void* handle,size_t stream,void** ticket,int* submitted,char* error,size_t cap) {
 if(ticket)*ticket=nullptr;
 return guarded_source(error,cap,[&]{if(!ticket||!submitted)throw std::invalid_argument("null retirement outputs");auto& s=source_from(handle);DeviceScope scope(s.device);
 std::lock_guard<std::mutex> lock(paper_resources_mutex);std::lock_guard<std::mutex> source_lock(s.mutex);auto it=paper_uploads.find(&s);*submitted=0;
 if(it!=paper_uploads.end()){if(!it->second->poll())return;paper_uploads.erase(it);}
 for(auto& item:s.last_reads){auto r=cudaEventQuery(item.second);if(r==cudaErrorNotReady)return;require_cuda(r,"query final source reader");}
 for(auto& item:s.last_reads)require_cuda(cudaEventDestroy(item.second),"release completed reader event");
 s.last_reads.clear();
 auto result=std::make_unique<PaperRetirement<CompressedSource>>(&s,reinterpret_cast<cudaStream_t>(stream));
 result->begin();*ticket=result.release();*submitted=1;});
}
extern "C" int fluxmoe_dynamic_retirement_poll(void* ticket,int* ready,int* failure,char* error,size_t cap) {
 return guarded_source(error,cap,[&]{if(!ticket||!ready||!failure)throw std::invalid_argument("null retire poll");auto* t=static_cast<PaperRetirement<CompressedSource>*>(ticket);DeviceScope scope(t->source->device);
 *ready=t->poll();*failure=*ready?t->failure():0;if(*ready)delete t;});
}
extern "C" int fluxmoe_dynamic_source_destroy(void* handle,char* error,size_t cap) {
 return guarded_source(error,cap,[&]{if(!handle)return;auto& s=source_from(handle);DeviceScope scope(s.device);{
 std::lock_guard<std::mutex> lock(paper_resources_mutex);auto it=paper_uploads.find(&s);if(it!=paper_uploads.end()){it->second->abort();paper_uploads.erase(it);}}
 delete &s;});
}

extern "C" int fluxmoe_dynamic_retirement_destroy(void* ticket,char* error,size_t cap) {
 return guarded_source(error,cap,[&]{if(!ticket)return;auto* t=static_cast<PaperRetirement<CompressedSource>*>(ticket);DeviceScope scope(t->source->device);delete t;});
}
