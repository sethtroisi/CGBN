/***

Copyright (c) 2018-2019, NVIDIA CORPORATION.  All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.

***/

namespace cgbn {

template<class core>
class dispatch_resolver_t<core, 1, 0> {
  public:
  static const uint32_t LIMBS=core::LIMBS;

  /****************************************************************
   * returns 0 if all bits are zero
   * returns -1 otherwise
   ****************************************************************/
  __device__ __forceinline__ static int32_t fast_negate(uint32_t &x) {
    x=sub_cc(0, x);
    return subc(0, 0);
  }

  __device__ __forceinline__ static int32_t fast_negate(uint32_t x[LIMBS]) {
    chain_t<LIMBS+1> chain;
    #pragma unroll
    for(int32_t index=0;index<LIMBS;index++)
      x[index]=chain.sub(0, x[index]);
    return chain.sub(0, 0);
  }

  /****************************************************************
   * returns 1 if carries out
   * returns 0 otherwise
   ****************************************************************/
  __device__ __forceinline__ static int32_t fast_propagate_add(const uint32_t carry, uint32_t &x) {
    return carry;
  }

  __device__ __forceinline__ static int32_t fast_propagate_add(const uint32_t carry, uint32_t x[LIMBS]) {
    return carry;
  }

  /****************************************************************
   * returns 1 if borrows out
   * returns 0 otherwise
   ****************************************************************/
  __device__ __forceinline__ static int32_t fast_propagate_sub(const uint32_t carry, uint32_t &x) {
    return carry & 1;
  }

  __device__ __forceinline__ static int32_t fast_propagate_sub(const uint32_t carry, uint32_t x[LIMBS]) {
    return carry & 1;
  }

  /****************************************************************
   * returns the high word
   ****************************************************************/
  __device__ __forceinline__ static int32_t resolve_add(const int32_t carry, uint32_t &x) {
    return carry;
  }

  __device__ __forceinline__ static int32_t resolve_add(const int32_t carry, uint32_t x[LIMBS]) {
    return carry;
  }

  /****************************************************************
   * returns the high word
   ****************************************************************/
  __device__ __forceinline__ static int32_t resolve_sub(const int32_t carry, uint32_t &x) {
    return carry;
  }

  __device__ __forceinline__ static int32_t resolve_sub(const int32_t carry, uint32_t x[LIMBS]) {
    return carry;
  }
};

} /* namespace cgbn */
