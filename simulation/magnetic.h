// Shared fixed-step magnetic pusher. Units: Mpc, nG, EeV.
// Algorithm reference: CRPropa PropagationBP (fixed-step, z=0); no CRPropa library code.
#ifndef STEP_CORE_H
#define STEP_CORE_H
#ifndef HD
#define HD inline
#endif

struct Vec3 { double x,y,z; };
HD Vec3 add(Vec3 a, Vec3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
HD Vec3 scale(Vec3 a,double s) { return {a.x*s,a.y*s,a.z*s}; }
HD double dot(Vec3 a,Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
HD Vec3 cross(Vec3 a,Vec3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
HD Vec3 mix(Vec3 a,Vec3 b,double f) { return {a.x+f*(b.x-a.x),a.y+f*(b.y-a.y),a.z+f*(b.z-a.z)}; }

HD void axis(double g,int n,int &lo,int &hi,double &fraction) {
    // Position is unwrapped; only the field lookup is periodic.
    double w=g-floor(g/(double)n)*(double)n;
    if (w>=n || w<0.) w=0.; // rare rounding at the edge
    lo=(int)w; hi=lo+1==n ? 0 : lo+1; fraction=w-lo;
}
HD Vec3 cell(const float *field, int n, int x,int y,int z) {
    long long off=3LL*(((long long)x*n+y)*n+z);
    return {(double)field[off],(double)field[off+1],(double)field[off+2]};
}
HD Vec3 interpolate(const float *field,int n,double invspacing,Vec3 p) {
    int i,j,k,ii,jj,kk;
    double a,b,c;
    // Like CRPropa Grid3f: coordinates are relative to the volume corner;
    // stored samples are at (index + 1/2)*spacing.
    axis(p.x*invspacing-.5,n,i,ii,a);
    axis(p.y*invspacing-.5,n,j,jj,b);
    axis(p.z*invspacing-.5,n,k,kk,c);
    const Vec3 l0=mix(cell(field,n,i,j,k),cell(field,n,i,j,kk),c);
    const Vec3 l1=mix(cell(field,n,i,jj,k),cell(field,n,i,jj,kk),c);
    const Vec3 r0=mix(cell(field,n,ii,j,k),cell(field,n,ii,j,kk),c);
    const Vec3 r1=mix(cell(field,n,ii,jj,k),cell(field,n,ii,jj,kk),c);
    return mix(mix(l0,l1,b),mix(r0,r1,b),a);
}

#endif
