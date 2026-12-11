// Nearest positive OBB entry at pixel centres, matching ca1m_build.render_proxy.
// Each pixel ray has camera Z component one. Bound work by projecting box corners.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void cast(int w, int h, const double* cam, const double* k, int n,
                     const double* objects, float* z, uint16_t* owner, int8_t* normal) {
    const double fx=k[0],fy=k[4],cx=k[2],cy=k[5];
    const double eye[]={cam[3],cam[7],cam[11]};
    std::vector<double> nearest(w*h,std::numeric_limits<double>::infinity());
    for(int i=0;i<w*h;++i) { z[i]=0;owner[i]=0;normal[i]=0; }
    for(int j=0;j<n;++j) {
        const double* o=objects+j*16;
        const double* rot=o+6;
        double local[3]={}, ray[3][3]={};
        bool inside=true;
        for(int a=0;a<3;++a) {
            for(int b=0;b<3;++b) {
                local[a]+=(eye[b]-o[b])*rot[b*3+a];
                for(int c=0;c<3;++c) ray[a][c]+=cam[b*4+c]*rot[b*3+a];
            }
            inside=inside && std::abs(local[a])<o[a+3]*0.5;
        }
        if (inside) continue;
        double xlo=w,ylo=h,xhi=0,yhi=0;
        int front=0;
        for(int s=0;s<8;++s) {
            double world[3]={};
            for(int b=0;b<3;++b) {
                world[b]=o[b]-eye[b];
                for(int a=0;a<3;++a) world[b]+=rot[3*b+a]*o[a+3]*((s&(1<<a))?0.5:-0.5);
            }
            double p[3]={};
            for(int c=0;c<3;++c) for(int b=0;b<3;++b) p[c]+=world[b]*cam[4*b+c];
            if(p[2]<=0.05) continue;
            ++front;
            double x=fx*p[0]/p[2]+cx,y=fy*p[1]/p[2]+cy;
            xlo=std::min(xlo,x);xhi=std::max(xhi,x);ylo=std::min(ylo,y);yhi=std::max(yhi,y);
        }
        if (!front) continue;
        int x0=0,x1=w,y0=0,y1=h;
        if(front==8) {
            x0=std::max(0,(int)std::floor(xlo));x1=std::min(w,(int)std::ceil(xhi));
            y0=std::max(0,(int)std::floor(ylo));y1=std::min(h,(int)std::ceil(yhi));
        }
        for(int y=y0;y<y1;++y) {
            double v=(y+0.5-cy)/fy;
            double row[3];
            for(int a=0;a<3;++a) row[a]=v*ray[a][1]+ray[a][2];
            for(int x=x0;x<x1;++x) {
                double u=(x+0.5-cx)/fx, near=-1e100,far=1e100;
                int face=0;
                for(int a=0;a<3;++a) {
                    double d=u*ray[a][0]+row[a], half=o[3+a]*.5;
                    if(std::abs(d)<1e-12) {
                        if(std::abs(local[a])>half) {far=-1e100;break;}
                        continue;
                    }
                    double t0=(-half-local[a])/d,t1=(half-local[a])/d;
                    if (d<0) std::swap(t0,t1);
                    if(t0>near) {near=t0;face=(a+1)*(d>0?-1:1);}
                    far=std::min(far,t1);
                    if(far<near) break;
                }
                int i=y*w+x;
                if(far>=near && near>.02 && near<nearest[i]) {
                    nearest[i]=near;z[i]=static_cast<float>(near);
                    owner[i]=static_cast<uint16_t>(o[15]);
                    normal[i]=static_cast<int8_t>(face);
                }
            }
        }
    }
}
