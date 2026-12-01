#include <cmath>
#include <limits>
// Scalar, symmetric-covariance transcription of upstream EKFOT and SIM_EKFOT.
// State order: current sample, lagged sample, angular frequency, damping.
extern "C" double track(const double* y,int n,double fs,const double* pars,
                       int ignore,double* freq,double* amp) {
  double dt=1/fs, R=pars[0]*dt,Q=pars[1]*dt;
  double x=0,lag=0,w=pars[2],d=pars[3];
  double a=pars[4],b=0,c=0,e=0,f=a,g=0,h=0,i=a,j=0,k=a;
  double err=0,power=0;
  if(freq){freq[0]=freq[1]=amp[0]=amp[1]=0;}
  for(int t=2;t<n;t++) {
    double rad=std::exp(-d*dt), phase=w*dt;
    double A=2*rad*std::cos(phase),B=-rad*rad;
    double C=-2*dt*rad*std::sin(phase)*x,D=-dt*(A*x+2*B*lag);
    double u=A*a+B*b+C*c+D*e, v=A*b+B*f+C*g+D*h;
    double s=A*c+B*g+C*i+D*j, z=A*e+B*h+C*j+D*k;
    double p=A*u+B*v+C*s+D*z+Q, inv=1/(p+R);
    if(!(p>=0 && std::isfinite(p))) return std::numeric_limits<double>::infinity();
    double residual=y[t]-(A*x+B*lag);
    lag=x+u*inv*residual; x=y[t]-R*inv*residual;
    w+=s*inv*residual; d+=z*inv*residual;
    if(std::abs(w*dt)>M_PI) w=std::remainder(w*dt,2*M_PI)*fs;
    f=a+Q-u*u*inv; g=c-u*s*inv; h=e-u*z*inv;
    i+=Q-s*s*inv; j-=s*z*inv; k+=Q-z*z*inv;
    a=p*R*inv;b=u*R*inv;c=s*R*inv;e=z*R*inv;
    if(t>=ignore-1){err+=residual*residual;power+=y[t]*y[t];}
    if(freq){freq[t]=std::abs(w)/(2*M_PI);amp[t]=std::sqrt(x*x+lag*lag);}
  }
  return std::sqrt(err/power);
}
extern "C" void resonate(const double* a,const double* b,const double* drive,int n,double* out){
  double x=0,prev=0;
  for(int t=0;t<n;t++){double cur=a[t]*x+b[t]*prev+drive[t];prev=x;x=cur;out[t]=cur;}
}
