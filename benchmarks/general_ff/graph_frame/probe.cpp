// Independent of the engine. Exercise the same frame and torque kernel.
#include "mnx_frame.h"
#include <cstddef>

extern "C" int frame_and_forces(int mode,const double *p,const double *trq,
                               double *matrix,double *force) {
  using namespace mnx_frame;
  Frame frame;
  V center=vector(p);
  if (!frame.set(mode,vector(p+3)-center,vector(p+6)-center,vector(p+9)-center)) return 0;
  auto f=frame.forces(vector(trq));
  for (int i=0;i<3;++i) {
    matrix[i]=frame.x[i];
    matrix[3+i]=frame.y[i];
    matrix[6+i]=frame.z[i];
    force[i]=0.;
    for (int j=0;j<3;++j) {
      force[3*j+3+i]=f[j][i];
      force[i]-=f[j][i];
    }
  }
  return 1;
}
