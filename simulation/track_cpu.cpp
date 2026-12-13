#include <cmath>
#include "magnetic.h"
#include "pilot_core.h"

extern "C"
void track_cpu(const float *b, int n, double invspacing, const double *inputs,
               double *out, long long total, double step, double k, double radius,
               double cap, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (long long i=0; i<total; ++i)
        track_one(b,n,invspacing,inputs+4*i,out+8*i,step,k,radius,cap);
}
