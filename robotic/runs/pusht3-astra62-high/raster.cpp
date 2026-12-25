#include <algorithm>
#include <cmath>

// The optional texture is the measured material detail from the current input's
// first photograph. Source coordinates follow the surface of each moving link.
static void raster(int w,int h,unsigned char* rgb,float* depth,int n,const double* vertices,
                   const double* color,const int* triangles,const double* reference,const float* texture){
 for(int i=0;i<n;++i){
  int a=triangles[3*i],b=triangles[3*i+1],c=triangles[3*i+2];
  const double *A=vertices+3*a,*B=vertices+3*b,*C=vertices+3*c;
  if(std::min({A[2],B[2],C[2]})<=.03)continue;
  double x1=B[0]-A[0],y1=B[1]-A[1],x2=C[0]-A[0],y2=C[1]-A[1];
  double det=x1*y2-x2*y1;if(std::abs(det)<1.e-9)continue;
  int xmin=std::max(0,(int)ceil(std::min({A[0],B[0],C[0]}))),xmax=std::min(w-1,(int)floor(std::max({A[0],B[0],C[0]})));
  int ymin=std::max(0,(int)ceil(std::min({A[1],B[1],C[1]}))),ymax=std::min(h-1,(int)floor(std::max({A[1],B[1],C[1]})));
  double za=1/A[2],zb=1/B[2],zc=1/C[2];
  for(int y=ymin;y<=ymax;++y)for(int x=xmin;x<=xmax;++x){
   double u=((x-A[0])*y2-(y-A[1])*x2)/det,v=((y-A[1])*x1-(x-A[0])*y1)/det;
   if(u<0||v<0||u+v>1)continue;
   double t=1-u-v,z=t*za+u*zb+v*zc;int j=y*w+x;if(z<=depth[j])continue;depth[j]=z;
   double change[3]={};
   if(reference){
    const double *p=reference+4*a,*q=reference+4*b,*r=reference+4*c;
    double s0=t*za,s1=u*zb,s2=v*zc,sz=p[2]*s0+q[2]*s1+r[2]*s2;
    if(sz>.02*z){
     double xx=(p[0]*s0+q[0]*s1+r[0]*s2)/sz,yy=(p[1]*s0+q[1]*s1+r[1]*s2)/sz;
     if(xx>=0 && yy>=0 && xx<319 && yy<239){
      int px=(int)xx,py=(int)yy;double fx=xx-px,fy=yy-py,weight=(s0*p[3]+s1*q[3]+s2*r[3])/z;
      for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){
       const float* sample=texture+5*((py+dy)*320+px+dx);
       if(std::abs(sample[3]-z/sz)>.025)continue;
       double gain=weight*(dx?fx:1-fx)*(dy?fy:1-fy)*sample[4];
       for(int k=0;k<3;++k)change[k]+=gain*sample[k];
      }
     }
    }
   }
   for(int k=0;k<3;k++)rgb[3*j+k]=(unsigned char)std::clamp(t*color[3*a+k]+u*color[3*b+k]+v*color[3*c+k]+change[k],0.,255.);
  }
 }
}
extern "C" void draw(int w,int h,unsigned char* rgb,float* depth,int n,const double* vertices,const double* color,const int* faces){
 raster(w,h,rgb,depth,n,vertices,color,faces,nullptr,nullptr);
}
extern "C" void textured(int w,int h,unsigned char* rgb,float* depth,int n,const double* vertices,const double* color,const int* faces,const double* reference,const float* texture){
 raster(w,h,rgb,depth,n,vertices,color,faces,reference,texture);
}
