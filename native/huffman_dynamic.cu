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
extern "C" int fluxmoe_dynamic_source_create(
 int device,const uint8_t* host_sm,const uint8_t* host_stream,
 uint64_t count,uint64_t bit_count,const uint64_t* host_offsets,uint64_t chunks,uint32_t chunk_size,
 const int32_t* host_left,const int32_t* host_right,const int32_t* host_symbols,uint32_t nodes,
 size_t stream_pointer,void** output,size_t* device_bytes,char* error,size_t error_size) {
 if(output)*output=nullptr;
 return guarded_source(error,error_size,[&]{
  if(!output||!device_bytes||!count||!nodes||nodes>512||!chunk_size||!host_sm||!host_stream||!host_offsets||!host_left||!host_right||!host_symbols||
     count>SIZE_MAX/2||bit_count>UINT64_MAX-7||chunks!=count/chunk_size+(count%chunk_size!=0)||host_symbols[0]>=0)
   throw std::invalid_argument("invalid async compressed source");
  for(uint32_t n=0;n<nodes;++n) if(host_symbols[n]<-1||host_symbols[n]>255||host_left[n]<-1||host_right[n]<-1||host_left[n]>=static_cast<int32_t>(nodes)||host_right[n]>=static_cast<int32_t>(nodes))
   throw std::invalid_argument("invalid async prefix tree");
  DeviceScope scope(device);auto source=std::make_unique<CompressedSource>(device,count,bit_count,chunks,chunk_size,nodes);
  auto resource=std::make_unique<PaperSourceResources>(source.get(),reinterpret_cast<cudaStream_t>(stream_pointer));
  auto upload=[&](auto*& destination,const auto* host,size_t length){resource->upload(destination,host,length);};
  try {
   upload(source->sm,host_sm,count);size_t payload_bytes=(bit_count+7)/8;
   resource->allocate(source->stream,payload_bytes+8);
   resource->copy(source->stream,host_stream,payload_bytes);
   require_cuda(cudaMemsetAsync(source->stream+payload_bytes,0,8,resource->stream),"pad async bitstream");
   upload(source->offsets,host_offsets,chunks+1);upload(source->left,host_left,nodes);upload(source->right,host_right,nodes);upload(source->symbols,host_symbols,nodes);
        std::vector<uint32_t> table(LOOK_SIZE, UINT32_MAX);
        for (unsigned prefix = 0; prefix < LOOK_SIZE; ++prefix) {
            int node = 0; unsigned depth = 0;
            while (node >= 0 && static_cast<unsigned>(node) < nodes && host_symbols[node] < 0 && depth < LOOK_BITS) {
                node = ((prefix >> (LOOK_BITS - 1 - depth)) & 1) ? host_right[node] : host_left[node];
                ++depth;
            }
            if (node >= 0 && static_cast<unsigned>(node) < nodes)
                table[prefix] = host_symbols[node] >= 0 ? (host_symbols[node] << 8) | depth : node << 8;
        }
        upload(source->lookup, table.data(), table.size());
        std::vector<uint64_t> bulk(LOOK_SIZE,0);
        for (unsigned prefix = 0; prefix < LOOK_SIZE; ++prefix) {
            unsigned position = 0;
            for (unsigned item = 0; item < 4; ++item) {
                int node = 0; unsigned depth = 0;
                while (node >= 0 && static_cast<unsigned>(node) < nodes && host_symbols[node] < 0 && position + depth < LOOK_BITS) {
                    node = ((prefix >> (LOOK_BITS - 1 - position - depth)) & 1) ? host_right[node] : host_left[node];
                    ++depth;
                }
                if (node < 0 || static_cast<unsigned>(node) >= nodes || host_symbols[node] < 0) break;
                bulk[prefix] |= static_cast<uint64_t>(host_symbols[node]) << (8 * item);
                bulk[prefix] |= static_cast<uint64_t>(depth) << (32 + 8 * item);
                position += depth;
            }
        }
        upload(source->bulk_lookup, bulk.data(), bulk.size());
        const int zero = 0;
        upload(source->failed, &zero, 1);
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
