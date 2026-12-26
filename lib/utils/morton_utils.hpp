/*

Copyright 2016 Emanuele Vespa, Imperial College London 

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
may be used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE. 

*/

#ifndef MORTON_UTILS_HPP
#define MORTON_UTILS_HPP
#include <math_utils.h>
#include <cstdint>
#include <octree_defines.h>

#if defined(__BMI2__) && !defined(__CUDA_ARCH__) && \
    !defined(__znver1__) && !defined(__znver2__) && !defined(__bdver4__)
#include <immintrin.h>
#define MORTON_USE_BMI2 1
#else
#define MORTON_USE_BMI2 0
#endif

inline uint64_t expand(unsigned long long value) {
#if MORTON_USE_BMI2
  return _pdep_u64(static_cast<uint64_t>(value), 0x1249249249249249ULL);
#else
  uint64_t x = value & 0x1fffffULL;
  x = (x | x << 32) & 0x1f00000000ffffULL;
  x = (x | x << 16) & 0x1f0000ff0000ffULL;
  x = (x | x << 8)  & 0x100f00f00f00f00fULL;
  x = (x | x << 4)  & 0x10c30c30c30c30c3ULL;
  x = (x | x << 2)  & 0x1249249249249249ULL;
  return x;
#endif
}

inline uint64_t compact(uint64_t value) {
#if MORTON_USE_BMI2
  return _pext_u64(value, 0x1249249249249249ULL);
#else
  uint64_t x = value & 0x1249249249249249ULL;
  x = (x | x >> 2)   & 0x10c30c30c30c30c3ULL;
  x = (x | x >> 4)   & 0x100f00f00f00f00fULL;
  x = (x | x >> 8)   & 0x1f0000ff0000ffULL;
  x = (x | x >> 16)  & 0x1f00000000ffffULL;
  x = (x | x >> 32)  & 0x1fffffULL;
  return x;
#endif
}

inline uint3 unpack_morton(uint64_t code){
#if MORTON_USE_BMI2
  return make_uint3(
      static_cast<unsigned int>(_pext_u64(code, 0x1249249249249249ULL)),
      static_cast<unsigned int>(_pext_u64(code, 0x2492492492492492ULL)),
      static_cast<unsigned int>(_pext_u64(code, 0x4924924924924924ULL)));
#else
  return make_uint3(compact(code >> 0ull), compact(code >> 1ull), 
                    compact(code >> 2ull));
#endif
}

inline uint64_t compute_morton(uint64_t x, 
    uint64_t y, uint64_t z){
#if MORTON_USE_BMI2
  return _pdep_u64(x, 0x1249249249249249ULL) |
         _pdep_u64(y, 0x2492492492492492ULL) |
         _pdep_u64(z, 0x4924924924924924ULL);
#else
  uint64_t code = 0;

  x = expand(x);
  y = expand(y) << 1;
  z = expand(z) << 2;

  code = x | y | z;
  return code;
#endif
}

static inline void compute_prefix(const octlib::key_t * in, octlib::key_t * out,
    unsigned int num_keys, const octlib::key_t mask){

#pragma omp parallel for
  for (unsigned int i = 0; i < num_keys; i++){
    out[i] = in[i] & mask;
  }
}
#endif
