// Local dipole increments for symmetric neutral four-atom stars, in real units.
// Coefficients are static. The nine Cartesian derivatives use the three bond
// vectors as independent variables, then contraction with the electric field.
#ifndef MNX_UMBRELLA_H
#define MNX_UMBRELLA_H

#include "mnx_deformation.h"
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace mnx_umbrella {
constexpr int Mode = 3;
constexpr int Groups = 13;
constexpr int Width = 8;
using mnx_frame::V;

struct Jet {
  double v;
  std::array<double,9> d{};
  Jet(double value = 0.0) : v(value) {}
};

inline Jet operator+(const Jet &a, const Jet &b) {
  Jet t(a.v+b.v);
  for (int k=0;k<9;++k) t.d[k]=a.d[k]+b.d[k];
  return t;
}
inline Jet operator-(const Jet &a, const Jet &b) {
  Jet t(a.v-b.v);
  for (int k=0;k<9;++k) t.d[k]=a.d[k]-b.d[k];
  return t;
}
inline Jet operator*(const Jet &a, const Jet &b) {
  Jet t(a.v*b.v);
  for (int k=0;k<9;++k) t.d[k]=a.d[k]*b.v+a.v*b.d[k];
  return t;
}
inline Jet power(const Jet &a, double p) {
  // All calls have a strictly positive value.
  Jet t(std::pow(a.v,p));
  const double grad=p*t.v/a.v;
  for (int k=0;k<9;++k) t.d[k]=grad*a.d[k];
  return t;
}
inline Jet soft(const Jet &t) { return t*power(1.0+0.25*t*t,-0.5); }
inline Jet factor(const Jet &t) {
  if (t.v>=1.0) return 1.0;
  if (t.v<=-1.0) return -1.0;
  return 0.125*t*(15.0+t*t*(3.0*t*t-10.0));
}

using Vector = std::array<Jet,3>;
inline Vector operator+(const Vector &a, const Vector &b) {
  return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};
}
inline Vector operator-(const Vector &a, const Vector &b) {
  return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
}
inline Vector operator*(const Vector &a, const Jet &b) {
  return {a[0]*b,a[1]*b,a[2]*b};
}
inline Jet dot(const Vector &a, const Vector &b) {
  return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
inline Vector cross(const Vector &a, const Vector &b) {
  return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
inline Vector cap(const Vector &v, double limit) {
  Jet a=dot(v,v)*(1.0/(limit*limit));
  a=a*a;
  return v*power(1.0+a*a,-0.125);
}

struct Star {
  std::array<int,4> atom{};
  std::array<Vector,4> increment{};
  std::array<V,3> edge{};

  bool evaluate(double radius, const double *coef) {
    const double third=1.0/3.0;
    std::array<Vector,3> u,p;
    std::array<Jet,3> l,c;
    Jet m,mean_angle;
    for (int i=0;i<3;++i) {
      Vector d;
      for (int k=0;k<3;++k) {
        d[k]=edge[i][k];
        d[k].d[3*i+k]=1.0;
      }
      Jet q=dot(d,d);
      if (!(q.v>1e-12) || !std::isfinite(q.v)) return false;
      u[i]=d*power(q,-0.5);
      l[i]=soft((power(q,0.5)*(1.0/radius)-1.0)*(1.0/0.06));
      m=m+l[i]*third;
    }
    Vector n=cross(u[0]-u[1],u[2]-u[1]);
    Jet norm=dot(n,n);
    if (!(norm.v>1e-12)) return false;
    n=n*power(norm,-0.5);
    Jet h=dot(n,(u[0]+u[1]+u[2])*third);
    Vector normal=n*h;
    Jet x=soft(4.0*h*h);
    for (int i=0;i<3;++i) {
      l[i]=l[i]-m;
      p[i]=u[i]-normal;
      Jet a=dot(u[(i+1)%3],u[(i+2)%3]);
      c[i]=soft(4.0*(a+0.5-1.5*h*h));
      mean_angle=mean_angle+c[i]*third;
    }
    std::array<Jet,3> quadratic{};
    std::array<Jet,4> cubic{};
    for (int i=0;i<3;++i) {
      c[i]=c[i]-mean_angle;
      Jet a=l[i],b=c[i];
      quadratic[0]=quadratic[0]+a*a*third;
      quadratic[1]=quadratic[1]+a*b*third;
      quadratic[2]=quadratic[2]+b*b*third;
      cubic[0]=cubic[0]+a*a*a*third;
      cubic[1]=cubic[1]+a*a*b*third;
      cubic[2]=cubic[2]+a*b*b*third;
      cubic[3]=cubic[3]+b*b*b*third;
    }

    // The signed projection and the normal change sign together.
    int index=0;
    Jet axial,mb=1.0;
    for (int b=0;b<4;++b) {
      Jet xi=1.0;
      for (int j=0;j<7-b;++j) {
        axial=axial+coef[index++]*h*mb*xi;
        xi=xi*x;
      }
      mb=mb*m;
    }
    for (auto t:quadratic) for (Jet g:{Jet(1.0),m,x}) axial=axial+coef[index++]*h*t*g;
    for (auto t:cubic) axial=axial+coef[index++]*h*t;
    axial=axial+coef[index++]*factor(3.0*h);
    for (double scale:{0.08,0.20}) {
      Jet a=h*power(1.0+h*h*(1.0/(scale*scale)),-1.0);
      for (Jet g:{Jet(1.0),m,m*m}) axial=axial+coef[index++]*a*g;
    }
    if (index!=42) return false;

    Vector total=n*axial;
    for (int i=0;i<3;++i) {
      index=42;
      Jet a=l[i],b=c[i],lateral;
      for (Jet t:{Jet(1.0),a,b,a*a,a*b,b*b})
        for (Jet g:{Jet(1.0),x,x*x,m,x*m,m*m}) lateral=lateral+coef[index++]*t*g;
      for (Jet t:{a*a*a,a*a*b,a*b*b,b*b*b}) lateral=lateral+coef[index++]*t;
      total=total+p[i]*lateral;
      if (index!=82) return false;
    }
    increment[0]=cap(total,0.45);
    for (int i=0;i<3;++i) {
      index=82;
      Jet a=l[i],b=c[i],radial,parallel;
      for (Jet g:{Jet(1.0),m,x,x*x,a,b,m*a,m*b,x*a,x*b,a*a,a*b,b*b})
        radial=radial+coef[index++]*g;
      for (Jet g:{Jet(1.0),m,x,x*x}) parallel=parallel+coef[index++]*g;
      Vector other=(p[0]+p[1]+p[2])*(third*coef[index++]);
      if (index!=100) return false;
      increment[i+1]=cap(u[i]*radial+normal*parallel+other,0.18);
      increment[0]=increment[0]-increment[i+1];
    }
    for (const auto &v:increment) for (const Jet &j:v) {
      if (!std::isfinite(j.v)) return false;
      for (double t:j.d) if (!std::isfinite(t)) return false;
    }
    return true;
  }

  void work(const V *fields, double **force, double *virial) const {
    for (int i=0;i<3;++i) {
      V f{};
      for (int a=0;a<4;++a) for (int b=0;b<3;++b) for (int k=0;k<3;++k)
        f[k]+=fields[atom[a]][b]*increment[a][b].d[3*i+k];
      mnx_deform::Response::pair_work(atom[i+1],atom[0],edge[i],f,force,virial);
    }
  }
};

struct Response {
  std::vector<Star> stars;

  template<class Atoms>
  bool read(Atoms *atom, const int *axes, double **x, mnx_deform::Response &base) {
    std::array<double **,Groups> columns{};
    for (int k=0;k<Groups;++k) {
      int type=0,width=0;
      std::string name="mnx_star"+std::to_string(k);
      int pos=atom->find_custom(name.c_str(),type,width);
      if (pos<0 || type!=1 || width!=Width) return false;
      columns[k]=atom->darray[pos];
    }
    for (int i=0;i<atom->nlocal;++i) {
      std::array<double,Groups*Width> row;
      for (int k=0;k<Groups;++k) std::copy_n(columns[k][i],Width,row.data()+k*Width);
      if (row[0]!=153 || row[1]!=atom->tag[i] || row[2]!=atom->molecule[i]) return false;
      const double radius=row[3];
      for (int j=4;j<Groups*Width;++j)
        if (!std::isfinite(row[j]) || std::abs(row[j])>50 || (radius==0 && row[j]!=0)) return false;
      if (radius==0) continue;
      const auto &s=base.sites[i];
      if (s.n!=3 || axes[i]!=mnx_frame::THREE_C2 || !(radius>1.2 && radius<2.5)) return false;
      Star item;
      item.atom[0]=i;
      for (int k=0;k<3;++k) {
        int j=item.atom[k+1]=s.ref[k];
        const auto &outer=base.sites[j];
        if (s.row[mnx_deform::Length+k]!=radius || outer.n!=1 || outer.ref[0]!=i ||
            std::abs(s.row[mnx_deform::Q]+3.0*outer.row[mnx_deform::Q])>1e-8)
          return false;
        for (int a=0;a<3;++a) item.edge[k][a]=x[j][a]-x[i][a];
      }
      if (!item.evaluate(radius,row.data()+4)) return false;
      for (int a=0;a<4;++a) for (int k=0;k<3;++k)
        base.sites[item.atom[a]].delta[k]+=item.increment[a][k].v;
      stars.push_back(item);
    }
    return true;
  }

  void apply(const V *e, double **f, double *v) const {
    for (const auto &star:stars) star.work(e,f,v);
  }
};
} // namespace mnx_umbrella
#endif
