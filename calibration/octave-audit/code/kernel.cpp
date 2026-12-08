#include <Eigen/Dense>
#include <cmath>
using namespace Eigen;
using M4=Matrix4d; using M2=Matrix2d; using V4=Vector4d; using V2=Vector2d; using Row4=RowVector4d;
struct mxArray;
extern "C" {double* mxGetPr(const mxArray*); size_t mxGetNumberOfElements(const mxArray*); mxArray* mxCreateDoubleScalar(double); void mexErrMsgTxt(const char*);}
double wrapToPiLocal(double a){double u=a+M_PI;return (u-2*M_PI*std::floor(u/(2*M_PI)))-M_PI;}
extern "C" void mexFunction(int nl,mxArray** out,int nr,const mxArray** in){
if(nr!=4 || nl>1) mexErrMsgTxt("Expected cost-only EKFOT(X,Y,ignore,Fs)");
const double *X=mxGetPr(in[0]); int N=mxGetNumberOfElements(in[1]);Map<const VectorXd> Y(mxGetPr(in[1]),N);
int ignore=mxGetPr(in[2])[0];double Fs=mxGetPr(in[3])[0];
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
VectorXd e = VectorXd::Zero(N);
for(int k=2;k<N;++k){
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
V4 K = (P_pred*H.transpose()) / S;
z = z_pred + K*inov;
P = (M4::Identity()-K*H)*P_pred;
z[2] = wrapToPiLocal(z[2]*Ts)/Ts;
e[k] = inov;
}
VectorXd Up = e.tail(N-ignore+1);
double J  = Up.norm() / Y.tail(N-ignore+1).norm();
out[0]=mxCreateDoubleScalar(J);
}
