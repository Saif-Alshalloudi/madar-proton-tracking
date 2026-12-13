extern "C" __global__
void track_gpu(const float *b, int n, double invspacing, const double *inputs,
               double *out, long long total, double step, double k, double radius,
               double cap) {
    const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i<total)
        track_one(b,n,invspacing,inputs+4*i,out+8*i,step,k,radius,cap);
}
