// Hybrid first-event pilot. Geometry and magnetic integration shared by CPU/CUDA.
#ifndef PILOT_CORE_H
#define PILOT_CORE_H

// First positive intersection along an outward-going or initially interior ray.
// This form avoids cancellation close to the sphere.
HD double sphere_distance(Vec3 x,Vec3 u,double radius) {
    const double c=dot(x,x)-radius*radius;
    const double b=dot(x,u);
    const double disc=b*b-c;
    if(disc < 0.) return -1.;
    const double root=sqrt(disc);
    if(b>=0. && root+b>0.) return -c/(root+b);
    return root-b;
}

HD void save(double *out,Vec3 x,Vec3 u,double length,int status) {
    out[0]=x.x; out[1]=x.y; out[2]=x.z;
    out[3]=u.x; out[4]=u.y; out[5]=u.z;
    out[6]=length; out[7]=(double)status;
}

HD void track_one(const float *field,int n,double invspacing,const double *in,double *out,
                  double step,double k,double radius,double path_cap) {
    Vec3 x={0.,0.,0.};
    Vec3 u={in[0],in[1],in[2]};
    const double event_path=in[3];
    const bool event_before_cap=event_path<path_cap;
    const double end=event_before_cap ? event_path : path_cap;

    // Zero field: avoid unnecessary steps, and use the exact same event race.
    if(n==0) {
        if(radius<=end) save(out,scale(u,radius),u,radius,0);
        else save(out,scale(u,end),u,end,event_before_cap ? 1 : 2);
        return;
    }
    // Clip each Boris segment to the event/cap, and test the two drift legs
    // against the sphere. An observer wins a tie with an event.
    const double r2=radius*radius;
    for(double traversed=0.; traversed<end;) {
        const double next=traversed+step<end ? traversed+step : end;
        const double half=.5*(next-traversed);
        const Vec3 before=add(x,scale(u,half));
        if(dot(before,before)>=r2) {
            const double d=sphere_distance(x,u,radius);
            save(out,add(x,scale(u,d)),u,traversed+d,0);
            return;
        }
        const Vec3 t=scale(interpolate(field,n,invspacing,before),half*k);
        const Vec3 s=scale(t,2./(1.+dot(t,t)));
        u=add(u,cross(add(u,cross(u,t)),s));
        u=scale(u,1./sqrt(dot(u,u)));
        x=add(before,scale(u,half));
        if(dot(x,x)>=r2) {
            const double d=sphere_distance(before,u,radius);
            save(out,add(before,scale(u,d)),u,traversed+half+d,0);
            return;
        }
        traversed=next;
    }
    save(out,x,u,end,event_before_cap ? 1 : 2);
}
#endif
