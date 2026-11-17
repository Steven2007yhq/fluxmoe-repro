#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
struct MixedGeometry {std::vector<size_t> blocks;size_t physical_blocks=2;};
inline MixedGeometry mixed_geometry(size_t layers,const uint8_t* resident) {
 if(!layers||!resident)throw std::invalid_argument("nonempty resident mask required");
 MixedGeometry g;g.blocks.reserve(layers);
 for(size_t i=0;i<layers;++i){
  if(resident[i]>1)throw std::invalid_argument("resident mask must contain0/1");
  g.blocks.push_back(resident[i]?g.physical_blocks++:i%2);
 }
 return g;
}
