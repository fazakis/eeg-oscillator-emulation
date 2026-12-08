#include <Eigen/Dense>
#include <cmath>
using namespace Eigen;
using M4=Matrix4d; using M2=Matrix2d; using V4=Vector4d; using V2=Vector2d; using Row4=RowVector4d;
double wrapToPiLocal(double a){double u=a+M_PI;return (u-2*M_PI*std::floor(u/(2*M_PI)))-M_PI;}
extern "C" void trace(const double* X,const double* Y,int N,double* freq,double* amp,double* gap){ double Fs=120.;
double Ts = 1/Fs;
double R2_ct = X[0];
double Q_ct  = X[1];
double R2    = R2_ct * Ts;
M4 R1    = Q_ct  * Ts * M4::Identity();
double omega = X[2];
double alpha = X[3];
double pin   = X[4];
V4 z = V4(0,0,omega,alpha);
M4 P = pin * M4::Identity();
Row4 H = Row4(1,0,0,0);
freq[0]=freq[1]=amp[0]=amp[1]=0;
gap[0]=gap[1]=0; for(int k=2;k<N;++k){
double a11    =  2*exp(-z[3]*Ts)*cos(z[2]*Ts);
double a12    = -exp(-2*z[3]*Ts);
M2 A2     = (M2() << a11,a12,1,0).finished();
V2 x_pred = A2 * z.head<2>();
V4 z_pred = V4(x_pred[0],x_pred[1],z[2],z[3]);
M4 F          = M4::Identity();
F.topLeftCorner<2,2>() = A2;
F(0,2) = -2*exp(-z[3]*Ts)*sin(z[2]*Ts)*Ts * z[0];
F(0,3) = -2*Ts*exp(-z[3]*Ts)*cos(z[2]*Ts)*z[0] + 2*Ts*exp(-2*z[3]*Ts)*z[1];
M4 P_pred = F*P*F.transpose() + R1;
double y_pred = H * z_pred;
double inov   = Y[k] - y_pred;
double S = (H*P_pred*H.transpose()).value() + R2;
gap[k]=R2/S; V4 K = (P_pred*H.transpose()) / S;
z = z_pred + K*inov;
P = (M4::Identity()-K*H)*P_pred;
z[2] = wrapToPiLocal(z[2]*Ts)/Ts;
freq[k]=std::abs(z[2])/(2*M_PI); amp[k]=std::sqrt(z[0]*z[0]+z[1]*z[1]);
}
}
